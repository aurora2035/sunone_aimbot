import os
import threading
import time
from typing import List

import cv2

from logic.capture import capture
from logic.config_watcher import cfg
from logic.logger import logger
from logic.model_classes import (
    HEAD_CLASS_ID,
    HIDEOUT_TARGET_CLASS_IDS,
    PLAYER_CLASS_ID,
)
from logic.mouse import mouse
from logic.platform import input_backend
from logic.visual import visuals


class HotkeysWatcher(threading.Thread):
    def __init__(self):
        super(HotkeysWatcher, self).__init__()
        self.daemon = True
        self.name = "HotkeysWatcher"

        self.app_pause = 0
        self.clss = self.active_classes()
        self._next_config_poll_at = 0.0
        self._pause_prev_state = False
        self._lock_strength_up_prev = False
        self._lock_strength_down_prev = False
        self._persist_lock_strength = True

        self.start()

    def run(self):
        cfg_reload_prev_state = False
        while True:
            cfg_reload_prev_state = self.process_hotkeys(cfg_reload_prev_state)
            self.reload_config_if_changed()

            # terminate
            if input_backend.is_pressed(cfg.hotkey_exit):
                try:
                    from logic.shooting import shooting

                    shooting.stop()
                except Exception:
                    pass
                try:
                    from logic.makcu import release_active_makcu

                    release_active_makcu()
                except Exception:
                    pass
                try:
                    from logic.session_diag import session_diag

                    session_diag.stop(timeout=1.5)
                except Exception:
                    pass
                try:
                    capture.Quit()
                except Exception:
                    pass
                if cfg.show_window:
                    try:
                        visuals.stop()
                    except Exception:
                        pass
                os._exit(0)
            time.sleep(0.01)

    @staticmethod
    def _any_pressed(key_list) -> bool:
        for key_name in key_list or ():
            name = str(key_name).strip()
            if name and name.lower() != "none" and input_backend.is_pressed(name):
                return True
        return False

    @staticmethod
    def _beep_lock_strength(level: int) -> None:
        if not getattr(cfg, "aim_lock_strength_beep", True) or os.name != "nt":
            return

        def _play():
            try:
                import winsound

                freqs = {1: (480, 40), 2: (660, 40), 3: (880, 45), 4: (1100, 50)}
                if level >= 5:
                    winsound.Beep(1320, 40)
                    winsound.Beep(1660, 55)
                else:
                    hz, ms = freqs.get(level, (660, 40))
                    winsound.Beep(hz, ms)
            except Exception:
                pass

        threading.Thread(target=_play, name="LockBeep", daemon=True).start()

    def process_hotkeys(self, cfg_reload_prev_state):
        pause_keys = [
            t.strip()
            for t in str(getattr(cfg, "hotkey_pause", "F3")).split(",")
            if t.strip() and t.strip().lower() != "none"
        ]
        pause_pressed = self._any_pressed(pause_keys)
        pause_prev = bool(getattr(self, "_pause_prev_state", False))
        if pause_pressed and not pause_prev:
            self.app_pause = 0 if self.app_pause != 0 else -1
            paused_now = self.app_pause != 0
            logger.info("[Hotkeys] Aimbot %s (%s)", "PAUSED" if paused_now else "RESUMED", getattr(cfg, "hotkey_pause", "F3"))
            try:
                from logic.frame_parser import frameParser

                if hasattr(frameParser, "pipeline") and hasattr(frameParser.pipeline, "selector"):
                    frameParser.pipeline.selector.reset()
            except Exception:
                pass
            if hasattr(mouse, "consume_switch_target_trigger"):
                mouse.consume_switch_target_trigger()
        self._pause_prev_state = pause_pressed

        switch_keys = getattr(cfg, "hotkey_switch_target_list", None)
        if switch_keys is None:
            raw_sw = str(getattr(cfg, "hotkey_switch_target", "None"))
            switch_keys = [t.strip() for t in raw_sw.split(",") if t.strip() and t.strip().lower() != "none"]
        if hasattr(mouse, "notify_switch_key_win32_state"):
            mouse.notify_switch_key_win32_state(self._any_pressed(switch_keys))

        app_reload_cfg = input_backend.is_pressed(cfg.hotkey_reload_config)

        up_keys = getattr(cfg, "hotkey_lock_strength_list", None)
        if up_keys is None:
            raw_up = str(getattr(cfg, "hotkey_lock_strength", "F5"))
            up_keys = [t.strip() for t in raw_up.split(",") if t.strip() and t.strip().lower() != "none"]
        down_keys = getattr(cfg, "hotkey_lock_strength_down_list", None)
        if down_keys is None:
            raw_down = str(getattr(cfg, "hotkey_lock_strength_down", "None"))
            down_keys = [t.strip() for t in raw_down.split(",") if t.strip() and t.strip().lower() != "none"]

        up_pressed = self._any_pressed(up_keys)
        down_pressed = self._any_pressed(down_keys)
        up_prev = bool(getattr(self, "_lock_strength_up_prev", False))
        down_prev = bool(getattr(self, "_lock_strength_down_prev", False))
        persist = bool(getattr(self, "_persist_lock_strength", True))

        if up_pressed and not up_prev:
            try:
                _val, level, _tag, _zh = mouse.cycle_lock_strength(
                    direction=1,
                    wrap=not bool(down_keys),
                    persist=persist,
                )
                self._beep_lock_strength(level)
            except Exception as exc:
                logger.error("[Hotkeys] Lock strength cycle failed: %s", exc)
        elif down_pressed and not down_prev:
            try:
                _val, level, _tag, _zh = mouse.cycle_lock_strength(
                    direction=-1,
                    wrap=False,
                    persist=persist,
                )
                self._beep_lock_strength(level)
            except Exception as exc:
                logger.error("[Hotkeys] Lock strength step-down failed: %s", exc)

        self._lock_strength_up_prev = up_pressed
        self._lock_strength_down_prev = down_pressed

        if app_reload_cfg and not cfg_reload_prev_state:
            try:
                cfg.Read(verbose=True)
                self.apply_config_changes()
            except Exception as exc:
                logger.error("[Hotkeys] Manual config reload failed: %s", exc)

        return app_reload_cfg

    def reload_config_if_changed(self):
        now = time.monotonic()
        if now < self._next_config_poll_at:
            return
        self._next_config_poll_at = now + 0.25
        try:
            if cfg.reload_if_changed(verbose=True):
                self.apply_config_changes()
        except Exception as exc:
            logger.error("[Hotkeys] Auto config reload failed: %s", exc)

    def apply_config_changes(self):
        try:
            capture.restart()
        except Exception as exc:
            logger.error("[Hotkeys] Failed to restart capture on reload: %s", exc)

        try:
            mouse.update_settings()
        except Exception as exc:
            logger.error("[Hotkeys] Failed to update mouse settings on reload: %s", exc)

        try:
            from logic.frame_parser import frameParser

            frameParser.update_settings()
        except ImportError:
            pass
        except Exception as exc:
            logger.error("[Hotkeys] Failed to update frameParser on reload: %s", exc)

        try:
            self.clss = self.active_classes()
        except Exception as exc:
            logger.error("[Hotkeys] Failed to refresh active classes on reload: %s", exc)

        try:
            from logic.session_diag import session_diag

            want_diag = bool(getattr(cfg, "diag_lock_track_log", True))
            if want_diag and not session_diag.enabled:
                session_diag.enable(base_dir="logs", cfg=cfg, capture=capture, mouse=mouse)
            elif not want_diag and session_diag.enabled:
                session_diag.disable(timeout=1.5)
        except Exception as exc:
            logger.error("[Hotkeys] Failed to toggle session diagnostics on reload: %s", exc)

        if cfg.show_window == False:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    def active_classes(self) -> List[int]:
        clss = [PLAYER_CLASS_ID]

        if cfg.hideout_targets:
            clss.extend(HIDEOUT_TARGET_CLASS_IDS)

        if not cfg.disable_headshot:
            clss.append(HEAD_CLASS_ID)

        self.clss = sorted(set(clss))
        return self.clss


hotkeys_watcher = HotkeysWatcher()
