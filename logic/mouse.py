"""Mouse aim adapter.

All aim math lives in :mod:`logic.aim_engine` (pure, unit-tested).  This
module connects the controller to the config, the input backends and the
optional debug visuals.
"""

from __future__ import annotations

import os
import time

from logic.config_watcher import cfg
from logic.logger import logger
from logic.platform import input_backend
from logic.aim_engine import AimController, AimParameters
from logic.aim_profile import build_parameters, effective_values
from logic.game_profiles import detect_foreground_game
from logic.shooting import shooting
from logic.visual import visuals


class MouseThread:
    def __init__(self):
        self.ghub = None
        self.rzr = None
        self.makcu = None
        self._warned_input_unavailable = False
        self._warned_ghub_fallback = False
        self._warned_makcu_unavailable = False
        self._monitor_size = (0, 0)
        self._capture_size = (0, 0)
        self._detected_game = detect_foreground_game()
        self._last_game_poll = 0.0
        self._game_poll_interval = 0.35
        self._lag_by_profile: dict[str, float] = {}
        self._last_target_seen_at: float | None = None
        self.bScope = False
        self.controller = AimController(self._parameters())
        self._log_effective_parameters()
        self.setup_hardware()

    @property
    def detected_game(self):
        return self._detected_game

    def _active_profile_key(self) -> str:
        from logic.game_profiles import resolve_profile

        return resolve_profile(cfg, self._detected_game)

    # ------------------------------------------------------------------ setup
    def _monitor_size_from(self, width, height):
        if width and height and int(width) > 0 and int(height) > 0:
            self._monitor_size = (int(width), int(height))
        return self._monitor_size

    def refresh_monitor_size(self):
        try:
            from logic.capture import capture

            width, height = capture.get_primary_display_resolution()
            self._monitor_size_from(width, height)
            cw, ch = capture.frame_size()
            if cw > 0 and ch > 0:
                self._capture_size = (int(cw), int(ch))
        except Exception:
            pass
        return self._monitor_size

    def _parameters(self) -> AimParameters:
        mw, mh = self._monitor_size
        cw, ch = self._capture_size
        return build_parameters(
            cfg,
            mw,
            mh,
            detected_game=self._detected_game,
            capture_width=cw,
            capture_height=ch,
        )

    def poll_game_profile(self, force=False):
        """When profile is 'auto', follow the foreground CS2/OW2 window."""
        if str(getattr(cfg, "aim_game_profile", "auto")).strip().lower() != "auto":
            return
        now = time.perf_counter()
        if not force and now - self._last_game_poll < self._game_poll_interval:
            return
        self._last_game_poll = now
        detected = detect_foreground_game()
        if detected != self._detected_game:
            old_key = self._active_profile_key()
            self._lag_by_profile[old_key] = self.controller.est_lag_s
            self._detected_game = detected
            self.controller.update_parameters(self._parameters())
            new_key = self._active_profile_key()
            if new_key in self._lag_by_profile:
                self.controller.est_lag_s = self._lag_by_profile[new_key]
            else:
                self.controller.est_lag_s = self.controller.params.input_lag_ms / 1000.0
            self._last_target_seen_at = None
            self._log_effective_parameters()

    def _log_effective_parameters(self):
        values = effective_values(self.controller.params)
        logger.info(
            "[Aim] profile=%s mode=%s counts/deg=(%.3f, %.3f) hfov=%.2f monitor=%s smoothing=%.2f",
            self._detected_game or getattr(cfg, "aim_game_profile", "custom"),
            values["mode"], values["counts_per_deg_x"], values["counts_per_deg_y"],
            values["horizontal_fov_deg"], values["monitor"], self.controller.params.smoothing,
        )

    def setup_hardware(self):
        if cfg.mouse_ghub and self.ghub is None:
            from logic.ghub import gHub
            self.ghub = gHub
            if not getattr(self.ghub, "gmok", False) and not self._warned_ghub_fallback:
                if getattr(self.ghub, "ioctl_dropped", False):
                    logger.warning(
                        "[Mouse] mouse_ghub=True, LGHUB (2022+/2026.x) dropped ghub_mouse.dll IOCTL; "
                        "using Win32 SendInput fallback so mouse moves still work while waiting for MAKCU."
                    )
                else:
                    logger.warning(
                        "[Mouse] mouse_ghub=True but ghub_mouse.dll failed to open LGHUB device; "
                        "falling back to Win32 SendInput (higher anti-cheat risk)."
                    )
                self._warned_ghub_fallback = True

        if cfg.mouse_rzr and self.rzr is None:
            from logic.rzctl import RZCONTROL
            dll_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rzctl.dll")
            self.rzr = RZCONTROL(dll_path)
            if not self.rzr.init():
                logger.error("Failed to initialize rzctl")

        if getattr(cfg, "makcu_move", False):
            from logic.makcu import get_makcu
            self.makcu = get_makcu(cfg, connect=True)
            if not self.makcu.is_connected and not self._warned_makcu_unavailable:
                logger.warning(
                    "[Mouse] makcu_move=True but MAKCU serial connection failed; "
                    "mouse movement will stay paused (no unsafe SendInput fallback)."
                )
                self._warned_makcu_unavailable = True
            elif self.makcu.is_connected:
                self._warned_makcu_unavailable = False

    def update_settings(self):
        self.refresh_monitor_size()
        old_key = self._active_profile_key()
        self._lag_by_profile[old_key] = self.controller.est_lag_s
        if str(getattr(cfg, "aim_game_profile", "auto")).strip().lower() == "auto":
            self._detected_game = detect_foreground_game()
            self._last_game_poll = time.perf_counter()
        changed = self.controller.update_parameters(self._parameters())
        new_key = self._active_profile_key()
        if new_key != old_key and new_key in self._lag_by_profile:
            self.controller.est_lag_s = self._lag_by_profile[new_key]
        if changed:
            self._log_effective_parameters()
        self.setup_hardware()

    def notify_no_target(self, timestamp=None, grace_ms=None) -> bool:
        """Forget target identity once missing longer than the grace window.

        Returns True while still inside the dropout grace hold window.
        """
        now = time.perf_counter() if timestamp is None else float(timestamp)
        eff_grace = float(getattr(cfg, "aim_lost_grace_ms", 80.0)) if grace_ms is None else float(grace_ms)
        if (
            self.is_aim_active()
            and self._last_target_seen_at is not None
            and eff_grace > 0.0
            and (now - self._last_target_seen_at) * 1000.0 <= eff_grace
        ):
            return True
        self._last_target_seen_at = None
        self.bScope = False
        self.controller.clear_target()
        return False

    def is_aim_active(self) -> bool:
        return bool(cfg.mouse_auto_aim or self.get_shooting_key_state())

    # ------------------------------------------------------------- processing
    def process_data(self, data):
        """Process one aim sample.

        ``data`` may be ``(x, y, w, h, cls)`` for backward compatibility or a
        dict containing ``track_id``, ``aim_part`` and ``timestamp`` as well.
        """
        self.poll_game_profile()
        target_key = None
        aim_part = None
        timestamp = None
        if isinstance(data, dict):
            target_x = data["x"]
            target_y = data["y"]
            box_x = data.get("box_x", target_x)
            box_y = data.get("box_y", target_y)
            target_w = data.get("w", 0.0)
            target_h = data.get("h", 0.0)
            target_cls = data.get("cls")
            target_key = data.get("track_id")
            aim_part = data.get("aim_part")
            timestamp = data.get("timestamp")
        else:
            values = list(data)
            target_x, target_y, target_w, target_h, target_cls = values[:5]
            box_x, box_y = target_x, target_y
            if len(values) >= 6:
                target_key = values[5]
            if len(values) >= 7:
                timestamp = values[6]

        if target_key is None:
            target_key = (int(target_cls) if target_cls is not None else -1,)
        elif aim_part is not None:
            target_key = (target_key, aim_part)

        cap_time = time.perf_counter() if timestamp is None else float(timestamp)
        sent_time = time.perf_counter() if timestamp is not None else cap_time
        self._last_target_seen_at = cap_time

        shooting_state = self.get_shooting_key_state()
        aim_active = bool(shooting_state or cfg.mouse_auto_aim)
        self.visualize_target(target_x, target_y, target_cls)

        # Trigger checks the geometric box bounds (not vertically shifted aim offset).
        in_scope = False
        if cfg.auto_shoot or cfg.triggerbot:
            in_scope = self.check_target_in_scope(box_x, box_y, target_w, target_h, self.bScope_multiplier)
        in_scope = bool(cfg.force_click) or in_scope
        self.bScope = in_scope

        output = self.controller.process(
            target_x,
            target_y,
            target_key,
            timestamp=cap_time,
            sent_time=sent_time,
            active=aim_active,
        )
        if aim_active and not cfg.disable_prediction:
            self.visualize_prediction(output.predicted_x, output.predicted_y, target_cls)
        if aim_active:
            self.visualize_history(output.predicted_x, output.predicted_y)

        if aim_active:
            dispatched = self.move_mouse(output.move_x, output.move_y, shooting_state)
            if not dispatched:
                self.controller.rollback_camera(output.move_x, output.move_y)

        shooting.submit(self.bScope, shooting_state)
        return output

    def _send_ghub_split(self, move_x: int, move_y: int) -> bool:
        # ghub_mouse.dll packs dx/dy into signed 8-bit HID bytes (-127..127).
        # Splitting larger deltas prevents 8-bit overflow wrap-around.
        rx, ry = move_x, move_y
        use_sendinput = not bool(getattr(self.ghub, "gmok", False))
        while rx != 0 or ry != 0:
            step_x = max(-127, min(127, rx))
            step_y = max(-127, min(127, ry))
            if use_sendinput:
                try:
                    sent = self.ghub.mouse_xy(step_x, step_y)
                except Exception as exc:
                    logger.error("[Mouse] GHub fallback SendInput error: %s", exc)
                    return False
                if sent == 0 or sent is False:
                    return False
            elif not self._call_backend(self.ghub.mouse_xy, step_x, step_y):
                return False
            rx -= step_x
            ry -= step_y
        return True

    def move_mouse(self, x, y, shooting_state):
        move_x = int(x)
        move_y = int(y)
        if move_x == 0 and move_y == 0:
            return True

        if shooting_state or cfg.mouse_auto_aim:
            use_makcu = bool(getattr(cfg, "makcu_move", False))
            if not cfg.mouse_ghub and not cfg.arduino_move and not cfg.mouse_rzr and not use_makcu:
                if not input_backend.move_mouse(move_x, move_y):
                    if not self._warned_input_unavailable:
                        logger.warning("[Mouse] Native mouse movement backend is unavailable on this platform.")
                        self._warned_input_unavailable = True
                    return False
                return True
            if use_makcu:
                if self.makcu is None:
                    from logic.makcu import get_makcu
                    self.makcu = get_makcu(cfg, connect=True)
                try:
                    ok = bool(self.makcu.move(move_x, move_y))
                except Exception as exc:  # pragma: no cover - hardware specific
                    logger.error("[Mouse] MAKCU move exception: %s", exc)
                    ok = False
                if not ok and not self._warned_makcu_unavailable:
                    logger.warning("[Mouse] MAKCU move failed; verify USB2 COM cable & port.")
                    self._warned_makcu_unavailable = True
                elif ok:
                    self._warned_makcu_unavailable = False
                return ok
            if cfg.mouse_ghub:
                return self._send_ghub_split(move_x, move_y)
            if cfg.arduino_move:
                from logic.arduino import arduino
                return self._call_backend(arduino.move, move_x, move_y)
            if cfg.mouse_rzr:
                return self._call_backend(self.rzr.mouse_move, move_x, move_y, True)
        return False

    @staticmethod
    def _call_backend(fn, *args):
        try:
            fn(*args)
            return True
        except Exception as exc:  # pragma: no cover - hardware specific
            logger.error("[Mouse] Input backend error: %s", exc)
            return False

    def get_shooting_key_state(self):
        for key_name in cfg.hotkey_targeting_list:
            if input_backend.is_pressed(key_name.strip()):
                return True
        return False

    def check_target_in_scope(self, target_x, target_y, target_w, target_h, reduction_factor):
        reduction_factor = max(0.0, float(reduction_factor))
        reduced_w, reduced_h = target_w * reduction_factor / 2, target_h * reduction_factor / 2
        x1, x2, y1, y2 = target_x - reduced_w, target_x + reduced_w, target_y - reduced_h, target_y + reduced_h
        bScope = x1 <= self.center_x <= x2 and y1 <= self.center_y <= y2

        if cfg.show_window and cfg.show_bScope_box:
            visuals.draw_bScope(x1, x2, y1, y2, bScope)
        return bScope

    @property
    def center_x(self):
        return self.controller.params.capture_width / 2.0

    @property
    def center_y(self):
        return self.controller.params.capture_height / 2.0

    @property
    def bScope_multiplier(self):
        return float(cfg.bScope_multiplier)

    def visualize_target(self, target_x, target_y, target_cls):
        if (cfg.show_window and cfg.show_target_line) or (cfg.show_overlay and cfg.overlay_show_target_line):
            visuals.draw_target_line(target_x, target_y, target_cls)

    def visualize_prediction(self, target_x, target_y, target_cls):
        if (cfg.show_window and cfg.show_target_prediction_line) or (cfg.show_overlay and cfg.overlay_show_target_prediction_line):
            visuals.draw_predicted_position(target_x, target_y, target_cls)

    def visualize_history(self, target_x, target_y):
        if (cfg.show_window and cfg.show_history_points) or (
            cfg.show_overlay and getattr(cfg, "overlay_show_history_points", False)
        ):
            visuals.draw_history_point_add_point(target_x, target_y)


mouse = MouseThread()
