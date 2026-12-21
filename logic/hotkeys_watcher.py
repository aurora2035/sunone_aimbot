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

    def process_hotkeys(self, cfg_reload_prev_state):
        self.app_pause = -1 if input_backend.is_pressed(cfg.hotkey_pause) else 0
        app_reload_cfg = input_backend.is_pressed(cfg.hotkey_reload_config)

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
