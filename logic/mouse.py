"""Mouse aim adapter.

All aim math lives in :mod:`logic.aim_engine` (pure, unit-tested).  This
module connects the controller to the config, the input backends and the
optional debug visuals.
"""

from __future__ import annotations

from collections import deque
import os
import sys
import threading
import time

from logic.config_watcher import cfg
from logic.logger import logger
from logic.platform import input_backend
from logic.aim_engine import (
    AimController,
    AimParameters,
    describe_lock_strength,
    normalize_lock_strength,
    step_lock_strength,
)
from logic.aim_profile import build_parameters, effective_values
from logic.game_profiles import detect_foreground_game, detect_foreground_game_state, is_foreground_non_game
from logic.session_diag import get_cursor_pos, session_diag
from logic.shooting import shooting
from logic.visual import visuals

_REAL_DETECT_FG_STATE = detect_foreground_game_state
_REAL_IS_FG_NON_GAME = is_foreground_non_game


def _is_process_elevated() -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes

        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _is_foreground_process_elevated() -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        advapi32 = ctypes.windll.advapi32
        hwnd = int(user32.GetForegroundWindow() or 0)
        if not hwnd:
            return False
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        if not pid.value or int(pid.value) == os.getpid():
            return False
        h_proc = kernel32.OpenProcess(0x1000, False, pid.value)
        if not h_proc:
            # Access denied on an elevated/protected foreground process implies UIPI mismatch.
            return int(ctypes.GetLastError() or 0) == 5
        try:
            h_tok = wintypes.HANDLE()
            if not advapi32.OpenProcessToken(h_proc, 0x0008, ctypes.byref(h_tok)):
                return False
            try:
                elev = wintypes.DWORD(0)
                ret_len = wintypes.DWORD(0)
                if advapi32.GetTokenInformation(h_tok, 20, ctypes.byref(elev), ctypes.sizeof(elev), ctypes.byref(ret_len)):
                    return bool(elev.value)
            finally:
                kernel32.CloseHandle(h_tok)
        finally:
            kernel32.CloseHandle(h_proc)
    except Exception:
        pass
    return False


_REAL_IS_FG_ELEVATED = _is_foreground_process_elevated


class MouseThread:
    def __init__(self):
        self.ghub = None
        self.rzr = None
        self.makcu = None
        self._warned_input_unavailable = False
        self._warned_ghub_fallback = False
        self._warned_makcu_unavailable = False
        self._warned_uipi_elevation = False
        self._is_admin = _is_process_elevated()
        self._foreground_is_elevated = False
        self._makcu_btn_cache: dict[str, tuple[float, bool, bool]] = {}
        self._makcu_poll_lock = threading.Lock()
        self._makcu_poll_pending: set[str] = set()
        self._makcu_poll_inflight: set[str] = set()
        self._makcu_poll_worker: threading.Thread | None = None
        self._switch_lock = threading.Lock()
        self._switch_pending = False
        self._switch_prev_down = False
        self._switch_win32_was_down = False
        self._monitor_size = (0, 0)
        self._capture_size = (0, 0)
        self._detected_game = detect_foreground_game()
        self._foreground_is_own_window = False
        self._foreground_is_non_game = (
            bool(is_foreground_non_game())
            if self._detected_game is None and is_foreground_non_game is _REAL_IS_FG_NON_GAME
            else False
        )
        self._last_game_poll = 0.0
        self._game_poll_interval = 0.10
        self._lag_by_profile: dict[str, float] = {}
        self._gain_scale_by_profile: dict[str, float] = {}
        self._recent_tracker_moves: deque[tuple[float, float, float]] = deque(maxlen=16)
        self._last_target_seen_at: float | None = None
        self.bScope = False
        self.last_aim_output = None
        self.last_dispatch_info: dict[str, object] = {}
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

    def _update_foreground_flags(self, detected, is_own_window: bool) -> None:
        self._foreground_is_own_window = bool(is_own_window)
        if is_own_window or detected is not None:
            self._foreground_is_non_game = False
        elif detect_foreground_game_state is _REAL_DETECT_FG_STATE or is_foreground_non_game is not _REAL_IS_FG_NON_GAME:
            self._foreground_is_non_game = bool(is_foreground_non_game())
        else:
            self._foreground_is_non_game = False
        if not is_own_window and (
            detect_foreground_game_state is _REAL_DETECT_FG_STATE
            or _is_foreground_process_elevated is not _REAL_IS_FG_ELEVATED
        ):
            self._foreground_is_elevated = bool(_is_foreground_process_elevated())
        else:
            self._foreground_is_elevated = False
        if (
            os.name == "nt"
            and not self._is_admin
            and self._foreground_is_elevated
            and detected is not None
            and not self._warned_uipi_elevation
        ):
            logger.warning(
                "[Hotkeys] Foreground game (%s) is running as Administrator while Aimbot is non-elevated; "
                "Windows UIPI blocks GetAsyncKeyState hotkeys. Run run_makcu.bat as Administrator "
                "(mouse buttons will try MAKCU serial fallback).",
                detected,
            )
            self._warned_uipi_elevation = True

    def poll_game_profile(self, force=False):
        """When profile is 'auto', follow the foreground CS2/OW2 window."""
        now = time.perf_counter()
        if not force and now - self._last_game_poll < self._game_poll_interval:
            return
        self._last_game_poll = now
        detected, is_own_window = detect_foreground_game_state()
        self._update_foreground_flags(detected, bool(is_own_window))
        if is_own_window:
            return
        if str(getattr(cfg, "aim_game_profile", "auto")).strip().lower() != "auto":
            return
        if detected != self._detected_game:
            old_key = self._active_profile_key()
            self._lag_by_profile[old_key] = self.controller.est_lag_s
            self._gain_scale_by_profile[old_key] = self.controller.eff_gain_scale
            self._detected_game = detected
            self.controller.update_parameters(self._parameters())
            new_key = self._active_profile_key()
            if new_key in self._lag_by_profile:
                self.controller.est_lag_s = self._lag_by_profile[new_key]
            else:
                self.controller.est_lag_s = self.controller.params.input_lag_ms / 1000.0
            self.controller.eff_gain_scale = self._gain_scale_by_profile.get(new_key, 1.0)
            self._recent_tracker_moves.clear()
            self._last_target_seen_at = None
            self._log_effective_parameters()

    def _log_effective_parameters(self):
        values = effective_values(self.controller.params)
        strength, level, tag, _zh = self.current_lock_strength_info()
        logger.info(
            "[Aim] profile=%s mode=%s counts/deg=(%.3f, %.3f) hfov=%.2f monitor=%s smoothing=%.2f lock=Lv.%d(%s %.0f%%)",
            self._detected_game or getattr(cfg, "aim_game_profile", "custom"),
            values["mode"], values["counts_per_deg_x"], values["counts_per_deg_y"],
            values["horizontal_fov_deg"], values["monitor"], self.controller.params.smoothing,
            level, tag, strength * 100.0,
        )

    def current_lock_strength_info(self) -> tuple[float, int, str, str]:
        strength = normalize_lock_strength(
            getattr(cfg, "aim_lock_strength", self.controller.params.lock_strength)
        )
        level, tag, zh_label = describe_lock_strength(strength)
        return strength, level, tag, zh_label

    def set_lock_strength(self, strength: float, persist: bool = False) -> tuple[float, int, str, str]:
        norm = normalize_lock_strength(strength)
        if hasattr(cfg, "set_lock_strength_value"):
            norm = cfg.set_lock_strength_value(norm, persist=persist)
        else:
            cfg.aim_lock_strength = norm
        updated = self._parameters()
        self.controller.set_lock_strength(norm, max_counts_per_frame=updated.max_counts_per_frame)
        fp_mod = sys.modules.get("logic.frame_parser")
        if fp_mod is not None:
            fp = getattr(fp_mod, "frameParser", None)
            if fp is not None:
                try:
                    fp.update_settings()
                except Exception:
                    pass
        level, tag, zh_label = describe_lock_strength(norm)
        logger.info("[Aim] Lock strength -> Lv.%d %s (%.0f%% / %s)", level, tag, norm * 100.0, zh_label)
        return norm, level, tag, zh_label

    def cycle_lock_strength(
        self,
        direction: int = 1,
        wrap: bool = True,
        persist: bool = False,
    ) -> tuple[float, int, str, str]:
        cur = normalize_lock_strength(getattr(cfg, "aim_lock_strength", self.controller.params.lock_strength))
        nxt = step_lock_strength(cur, direction=direction, wrap=wrap)
        return self.set_lock_strength(nxt, persist=persist)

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
        self._gain_scale_by_profile[old_key] = self.controller.eff_gain_scale
        detected, is_own_window = detect_foreground_game_state()
        self._update_foreground_flags(detected, bool(is_own_window))
        if str(getattr(cfg, "aim_game_profile", "auto")).strip().lower() == "auto":
            if not is_own_window:
                self._detected_game = detected
            self._last_game_poll = time.perf_counter()
        changed = self.controller.update_parameters(self._parameters())
        new_key = self._active_profile_key()
        if new_key != old_key and new_key in self._lag_by_profile:
            self.controller.est_lag_s = self._lag_by_profile[new_key]
            self.controller.eff_gain_scale = self._gain_scale_by_profile.get(new_key, 1.0)
        elif not changed and new_key == old_key:
            self.controller.eff_gain_scale = self._gain_scale_by_profile.get(new_key, self.controller.eff_gain_scale)
        if changed:
            self._log_effective_parameters()
        self.setup_hardware()

    def _is_ads_active(self) -> bool:
        key_name = str(getattr(cfg, "aim_ads_key", "None") or "").strip()
        if not key_name or key_name.lower() == "none":
            return False
        if float(getattr(cfg, "aim_ads_scale", 1.0) or 1.0) == 1.0:
            return False
        return bool(self._is_key_pressed(key_name))

    def _is_firing_active(self, shooting_state: bool) -> bool:
        if shooting_state:
            return True
        recoil_on = bool(getattr(cfg, "aim_auto_recoil", False))
        damp_on = float(getattr(cfg, "aim_recoil_y_damp", 0.0) or 0.0) > 0.0
        if not recoil_on and not damp_on:
            return False
        return bool(self._is_key_pressed("LeftMouseButton"))

    def notify_no_target(self, timestamp=None, grace_ms=None, allow_recoil: bool = True) -> bool:
        """Forget target identity once missing longer than the grace window.

        Returns True while still inside the dropout grace hold window.
        """
        self.last_aim_output = None
        self.last_dispatch_info = {}
        now = time.perf_counter() if timestamp is None else float(timestamp)
        eff_grace = float(getattr(cfg, "aim_lost_grace_ms", 80.0)) if grace_ms is None else float(grace_ms)
        aim_active = self.is_aim_active()
        ads_active = self._is_ads_active() if aim_active else False
        shooting_state = self.get_shooting_key_state() if aim_active else False
        auto_recoil_on = bool(getattr(cfg, "aim_auto_recoil", False))
        firing_active = (allow_recoil and aim_active and auto_recoil_on and self._is_firing_active(shooting_state))
        if (
            aim_active
            and self._last_target_seen_at is not None
            and eff_grace > 0.0
            and (now - self._last_target_seen_at) * 1000.0 <= eff_grace
        ):
            coast_out = self.controller.coast(
                timestamp=now,
                sent_time=time.perf_counter(),
                active=True,
                ads_active=ads_active,
                firing=firing_active,
            )
            if coast_out.move_x == 0 and coast_out.move_y == 0 and firing_active:
                coast_out = self.controller.step_recoil_only(
                    timestamp=now,
                    firing=True,
                    active=True,
                    ads_active=ads_active,
                )
            if coast_out.move_x != 0 or coast_out.move_y != 0:
                lock_track_state = self.get_lock_track_key_state()
                dispatched = self.move_mouse(
                    coast_out.move_x,
                    coast_out.move_y,
                    bool(shooting_state or lock_track_state or firing_active),
                )
                if not dispatched:
                    self.controller.rollback_camera(coast_out.move_x, coast_out.move_y)
                else:
                    self.last_aim_output = coast_out
                    aim_mx = coast_out.move_x - getattr(self.controller, "_last_recoil_move_x", 0)
                    aim_my = coast_out.move_y - getattr(self.controller, "_last_recoil_move_y", 0)
                    if aim_mx != 0 or aim_my != 0:
                        cpd_x = self.controller._last_eff_cpd_x or (
                            self.controller._counts_per_deg_x / max(self.controller.eff_gain_scale, 1e-6)
                        )
                        cpd_y = self.controller._last_eff_cpd_y or (
                            self.controller._counts_per_deg_y / max(self.controller.eff_gain_scale, 1e-6)
                        )
                        self._recent_tracker_moves.append((now, aim_mx / cpd_x, aim_my / cpd_y))
            return True
        self._last_target_seen_at = None
        self._recent_tracker_moves.clear()
        self.bScope = False
        self.controller.clear_target(keep_recoil=firing_active)
        if firing_active:
            rec_out = self.controller.step_recoil_only(
                timestamp=now,
                firing=True,
                active=True,
                ads_active=ads_active,
            )
            if rec_out.move_x != 0 or rec_out.move_y != 0:
                dispatched = self.move_mouse(rec_out.move_x, rec_out.move_y, True)
                if not dispatched:
                    self.controller.rollback_camera(rec_out.move_x, rec_out.move_y)
                else:
                    self.last_aim_output = rec_out
        return False

    def consume_tracker_camera_shift_px(self, timestamp=None) -> tuple[float, float]:
        if not self._recent_tracker_moves or not self.is_aim_active():
            self._recent_tracker_moves.clear()
            return (0.0, 0.0)
        now = time.perf_counter() if timestamp is None else float(timestamp)
        lag_s = max(0.004, min(0.044, float(getattr(self.controller, "est_lag_s", 0.008))))
        eff_now = now - lag_s
        expire_before = eff_now - 0.075
        dx_deg = 0.0
        dy_deg = 0.0
        # Pop and accumulate each lag-matured move exactly once so frames never replay prior shift sums.
        while self._recent_tracker_moves:
            m_ts, m_dx, m_dy = self._recent_tracker_moves[0]
            if m_ts > now + 0.02 or m_ts < expire_before:
                self._recent_tracker_moves.popleft()
                continue
            if m_ts <= eff_now:
                self._recent_tracker_moves.popleft()
                dx_deg += m_dx
                dy_deg += m_dy
            else:
                break
        if dx_deg == 0.0 and dy_deg == 0.0:
            return (0.0, 0.0)
        return self.controller.angle_to_pixel_offset(dx_deg, dy_deg)

    def is_lock_track_active(self) -> bool:
        if cfg.mouse_auto_aim and not (self._foreground_is_own_window or self._foreground_is_non_game):
            if bool(getattr(cfg, "aim_always_lock_track", True)):
                return True
        if self.get_lock_track_key_state():
            return True
        return False

    def is_aim_active(self) -> bool:
        if self.get_shooting_key_state() or self.get_lock_track_key_state():
            return True
        return bool(cfg.mouse_auto_aim and not (self._foreground_is_own_window or self._foreground_is_non_game))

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
            target_key = data.get("lock_id")
            if target_key is None:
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

        cap_time = time.perf_counter() if timestamp is None else float(timestamp)
        sent_time = time.perf_counter() if timestamp is not None else cap_time
        self._last_target_seen_at = cap_time

        shooting_state = self.get_shooting_key_state()
        lock_track_state = self.get_lock_track_key_state()
        aim_active = self.is_aim_active()
        ads_active = self._is_ads_active() if aim_active else False
        firing_active = self._is_firing_active(shooting_state) if aim_active else False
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
            aim_part=aim_part,
            ads_active=ads_active,
            firing=firing_active,
        )
        self.last_aim_output = output
        self.last_dispatch_info = {}
        if aim_active and not cfg.disable_prediction:
            self.visualize_prediction(output.predicted_x, output.predicted_y, target_cls)
        if aim_active:
            self.visualize_history(output.predicted_x, output.predicted_y)

        if aim_active:
            dispatched = self.move_mouse(output.move_x, output.move_y, bool(shooting_state or lock_track_state or firing_active))
            if not dispatched:
                self.controller.rollback_camera(output.move_x, output.move_y)
            else:
                aim_mx = output.move_x - getattr(self.controller, "_last_recoil_move_x", 0)
                aim_my = output.move_y - getattr(self.controller, "_last_recoil_move_y", 0)
                if aim_mx != 0 or aim_my != 0:
                    eff_cpd_x = self.controller._counts_per_deg_x / max(self.controller.eff_gain_scale, 1e-6)
                    eff_cpd_y = self.controller._counts_per_deg_y / max(self.controller.eff_gain_scale, 1e-6)
                    self._recent_tracker_moves.append((cap_time, aim_mx / eff_cpd_x, aim_my / eff_cpd_y))
        else:
            self._recent_tracker_moves.clear()
            self.last_dispatch_info = {
                "backend": "inactive",
                "dispatched": False,
                "req_x": int(output.move_x),
                "req_y": int(output.move_y),
            }

        shooting.submit(self.bScope, shooting_state)
        return output

    def _send_ghub_split(self, move_x: int, move_y: int) -> bool:
        use_sendinput = not bool(getattr(self.ghub, "gmok", False))
        if use_sendinput:
            try:
                sent = self.ghub.mouse_xy(int(move_x), int(move_y))
            except Exception as exc:
                logger.error("[Mouse] GHub fallback SendInput error: %s", exc)
                self.last_dispatch_info = {
                    "backend": "ghub_sendinput",
                    "gmok": 0,
                    "ioctl_dropped": bool(getattr(self.ghub, "ioctl_dropped", False)),
                    "req_x": int(move_x),
                    "req_y": int(move_y),
                    "dispatched": False,
                    "error": str(exc),
                }
                return False
            ok = sent != 0 and sent is not False
            info = dict(getattr(self.ghub, "last_dispatch_info", {}) or {})
            info.setdefault("backend", "ghub_sendinput")
            info["req_x"] = int(move_x)
            info["req_y"] = int(move_y)
            info["dispatched"] = bool(ok)
            if "ret" not in info:
                info["ret"] = sent
            self.last_dispatch_info = info
            return ok

        # LGHUB 2026 V2 16-bit virtual HID handles up to +/-32767 per packet without 8-bit wrap;
        # Legacy V1 ghub_mouse.dll packs dx/dy into signed 8-bit HID bytes (-127..127).
        proto = getattr(self.ghub, "protocol", "v1_dll")
        max_step = 32767 if proto == "v2_16bit" else 127
        backend_label = "ghub_v2_16bit" if proto == "v2_16bit" else "ghub_dll"
        rx, ry = move_x, move_y
        steps = 0
        while rx != 0 or ry != 0:
            step_x = max(-max_step, min(max_step, rx))
            step_y = max(-max_step, min(max_step, ry))
            ok_step = False
            try:
                ret = self.ghub.mouse_xy(step_x, step_y)
                ok_step = True if proto != "v2_16bit" and ret is None else bool(ret)
            except Exception as exc:
                logger.error("[Mouse] GHub IOCTL move error: %s", exc)
                ok_step = False
            if not ok_step:
                info = dict(getattr(self.ghub, "last_dispatch_info", {}) or {})
                info.setdefault("backend", backend_label)
                info["req_x"] = int(move_x)
                info["req_y"] = int(move_y)
                info["steps"] = steps + 1
                info["dispatched"] = False
                self.last_dispatch_info = info
                return False
            steps += 1
            rx -= step_x
            ry -= step_y
        info = dict(getattr(self.ghub, "last_dispatch_info", {}) or {})
        info.setdefault("backend", backend_label)
        info["req_x"] = int(move_x)
        info["req_y"] = int(move_y)
        info["steps"] = steps
        info["dispatched"] = True
        self.last_dispatch_info = info
        return True

    def move_mouse(self, x, y, shooting_state):
        move_x = int(x)
        move_y = int(y)
        if move_x == 0 and move_y == 0:
            self.last_dispatch_info = {
                "backend": "noop_zero",
                "dispatched": True,
                "req_x": 0,
                "req_y": 0,
            }
            return True

        if shooting_state or (cfg.mouse_auto_aim and not (self._foreground_is_own_window or self._foreground_is_non_game)):
            diag_on = bool(session_diag.enabled)
            cursor_before = get_cursor_pos() if diag_on else None
            use_makcu = bool(getattr(cfg, "makcu_move", False))
            ok = False
            if not cfg.mouse_ghub and not cfg.arduino_move and not cfg.mouse_rzr and not use_makcu:
                ok = bool(input_backend.move_mouse(move_x, move_y))
                if not ok and not self._warned_input_unavailable:
                    logger.warning("[Mouse] Native mouse movement backend is unavailable on this platform.")
                    self._warned_input_unavailable = True
                info = dict(getattr(input_backend, "last_dispatch_info", {}) or {})
                info.setdefault("backend", f"native_{getattr(input_backend, 'mode', 'unknown')}")
                info["req_x"] = move_x
                info["req_y"] = move_y
                info["dispatched"] = ok
            elif use_makcu:
                if self.makcu is None:
                    from logic.makcu import get_makcu
                    self.makcu = get_makcu(cfg, connect=True)
                err_msg = None
                try:
                    ok = bool(self.makcu.move(move_x, move_y))
                except Exception as exc:  # pragma: no cover - hardware specific
                    logger.error("[Mouse] MAKCU move exception: %s", exc)
                    err_msg = str(exc)
                    ok = False
                if not ok and not self._warned_makcu_unavailable:
                    logger.warning("[Mouse] MAKCU move failed; verify USB2 COM cable & port.")
                    self._warned_makcu_unavailable = True
                elif ok:
                    self._warned_makcu_unavailable = False
                info = {
                    "backend": "makcu",
                    "port": getattr(self.makcu, "connected_port", None),
                    "baud": getattr(self.makcu, "active_baudrate", None),
                    "req_x": move_x,
                    "req_y": move_y,
                    "dispatched": ok,
                    "error": err_msg,
                }
            elif cfg.mouse_ghub:
                ok = bool(self._send_ghub_split(move_x, move_y))
                info = dict(self.last_dispatch_info or {})
            elif cfg.arduino_move:
                from logic.arduino import arduino
                ok = bool(self._call_backend(arduino.move, move_x, move_y))
                info = {
                    "backend": "arduino",
                    "req_x": move_x,
                    "req_y": move_y,
                    "dispatched": ok,
                }
            elif cfg.mouse_rzr:
                ok = bool(self._call_backend(self.rzr.mouse_move, move_x, move_y, True))
                info = {
                    "backend": "razer",
                    "req_x": move_x,
                    "req_y": move_y,
                    "dispatched": ok,
                }
            else:
                info = {"backend": "unknown", "req_x": move_x, "req_y": move_y, "dispatched": False}

            if diag_on:
                cursor_after = get_cursor_pos()
                info["cursor_before"] = cursor_before
                info["cursor_after"] = cursor_after
                if cursor_before is not None and cursor_after is not None:
                    info["cursor_dx"] = int(cursor_after[0] - cursor_before[0])
                    info["cursor_dy"] = int(cursor_after[1] - cursor_before[1])
            self.last_dispatch_info = info
            return ok

        self.last_dispatch_info = {
            "backend": "gated_off",
            "dispatched": False,
            "req_x": move_x,
            "req_y": move_y,
        }
        return False

    @staticmethod
    def _call_backend(fn, *args):
        try:
            fn(*args)
            return True
        except Exception as exc:  # pragma: no cover - hardware specific
            logger.error("[Mouse] Input backend error: %s", exc)
            return False

    def _ensure_makcu_poll_worker(self) -> None:
        with self._makcu_poll_lock:
            if self._makcu_poll_worker is not None and self._makcu_poll_worker.is_alive():
                return

            def _worker():
                while True:
                    with self._makcu_poll_lock:
                        if not self._makcu_poll_pending:
                            self._makcu_poll_worker = None
                            return
                        name = self._makcu_poll_pending.pop()
                        self._makcu_poll_inflight.add(name)
                    try:
                        mk = self.makcu
                        if mk is not None and getattr(mk, "is_connected", False):
                            state = mk.query_button(name, wait_s=0.015)
                            now = time.monotonic()
                            if state is None:
                                self._makcu_btn_cache[name] = (now, False, False)
                            else:
                                self._makcu_btn_cache[name] = (now, bool(state), True)
                    except Exception:
                        pass
                    finally:
                        with self._makcu_poll_lock:
                            self._makcu_poll_inflight.discard(name)

            t = threading.Thread(target=_worker, name="MakcuBtnPoll", daemon=True)
            self._makcu_poll_worker = t
            t.start()

    def _schedule_makcu_button_refresh(self, name: str) -> None:
        with self._makcu_poll_lock:
            if name in self._makcu_poll_inflight or name in self._makcu_poll_pending:
                return
            self._makcu_poll_pending.add(name)
        self._ensure_makcu_poll_worker()

    def _is_key_pressed(self, key_name: str) -> bool:
        name = str(key_name or "").strip()
        if not name or name.lower() == "none":
            return False
        if input_backend.is_pressed(name):
            self._makcu_btn_cache[name] = (time.monotonic(), True, True)
            return True

        if (
            getattr(cfg, "makcu_move", False)
            and self.makcu is not None
            and getattr(self.makcu, "is_connected", False)
            and hasattr(self.makcu, "query_button")
            and (self._foreground_is_elevated or self._detected_game is not None)
        ):
            try:
                from logic.makcu import MAKCU_MOUSE_BUTTON_MAP
            except Exception:
                return False
            if name not in MAKCU_MOUSE_BUTTON_MAP and name.lower() not in MAKCU_MOUSE_BUTTON_MAP:
                return False
            now = time.monotonic()
            cached = self._makcu_btn_cache.get(name)
            if cached is not None:
                last_ts, last_state, supported = cached
                if not supported and (now - last_ts) < 0.50:
                    return False
                interval = 0.020 if (last_state or self._foreground_is_elevated) else 0.035
                if (now - last_ts) >= interval:
                    # Refresh asynchronously so the main inference -> aim -> move loop never stalls 8-20ms on serial reads.
                    self._schedule_makcu_button_refresh(name)
                return bool(last_state)
            state = self.makcu.query_button(name, wait_s=0.020)
            if state is None:
                self._makcu_btn_cache[name] = (now, False, False)
                return False
            self._makcu_btn_cache[name] = (now, bool(state), True)
            return bool(state)
        return False

    def get_shooting_key_state(self):
        for key_name in cfg.hotkey_targeting_list:
            if self._is_key_pressed(key_name):
                return True
        return False

    def get_lock_track_key_state(self):
        for key_name in getattr(cfg, "hotkey_lock_track_list", ()):
            if self._is_key_pressed(key_name):
                return True
        return False

    def get_switch_target_key_state(self):
        for key_name in getattr(cfg, "hotkey_switch_target_list", ()):
            if self._is_key_pressed(key_name):
                return True
        return False

    def notify_switch_key_win32_state(self, is_down: bool) -> None:
        down = bool(is_down)
        with self._switch_lock:
            if not getattr(cfg, "hotkey_switch_target_list", ()):
                self._switch_pending = False
                self._switch_prev_down = False
                self._switch_win32_was_down = False
                return
            if down:
                if not self._switch_win32_was_down:
                    if not self._switch_prev_down:
                        self._switch_pending = True
                        self._switch_prev_down = True
                    self._switch_win32_was_down = True
            else:
                if self._switch_win32_was_down:
                    self._switch_win32_was_down = False
                    self._switch_prev_down = False

    def consume_switch_target_trigger(self) -> bool:
        keys = getattr(cfg, "hotkey_switch_target_list", ())
        if not keys:
            with self._switch_lock:
                self._switch_pending = False
                self._switch_prev_down = False
                self._switch_win32_was_down = False
            return False
        cur_down = bool(self.get_switch_target_key_state())
        with self._switch_lock:
            triggered = False
            if self._switch_pending:
                self._switch_pending = False
                triggered = True
                if cur_down:
                    self._switch_prev_down = True
            else:
                if cur_down and not self._switch_prev_down:
                    triggered = True
                self._switch_prev_down = bool(cur_down or self._switch_win32_was_down)
            return triggered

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
