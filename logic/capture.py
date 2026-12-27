import cv2
import mss
from screeninfo import get_monitors
import threading
import queue
import time
import numpy as np

from logic.config_watcher import cfg
from logic.logger import logger
from logic.platform import IS_WINDOWS, ensure_windows_dpi_awareness


class Capture(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.name = "Capture"

        ensure_windows_dpi_awareness()
        self.print_startup_messages()

        self._custom_region = []
        self._offset_x = None
        self._offset_y = None

        self.screen_x_center = int(cfg.detection_window_width / 2)
        self.screen_y_center = int(cfg.detection_window_height / 2)

        self.frame_queue = queue.Queue(maxsize=1)
        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._latest_frame = None
        self._latest_frame_id = 0
        self._latest_frame_time = None
        self._latest_frame_shape = None
        self._last_frame_id = 0
        self._capture_times = []

        self._backend_lock = threading.RLock()
        self._capture_backend = self._selected_backend()
        self._publish_mode = self._read_publish_mode()
        self._settings_snapshot = self._capture_settings_snapshot()
        self._frame_interval = self._calculate_frame_interval()

        self.bc = None
        self.obs_camera = None
        self.monitor = None
        self.sct = None
        self._circle_mask = None
        self._circle_mask_shape = None
        self._monitor_region = None

        self.running = True

        if self._capture_backend is None:
            raise SystemExit(1)
        self._setup_backend()

    @staticmethod
    def _read_publish_mode():
        mode = str(getattr(cfg, "capture_publish_mode", "latest")).strip().lower()
        return mode if mode in {"latest", "queue"} else "latest"

    def _selected_backend(self):
        enabled = []
        if cfg.Bettercam_capture:
            enabled.append("bettercam")
        if cfg.Obs_capture:
            enabled.append("obs")
        if cfg.mss_capture:
            enabled.append("mss")

        if len(enabled) != 1:
            logger.error("[Capture] Enable exactly one capture backend: BetterCam, OBS, or MSS.")
            return None
        return enabled[0]

    def _capture_settings_snapshot(self, backend=None):
        if backend is None:
            backend = self._capture_backend

        return (
            backend,
            cfg.detection_window_width,
            cfg.detection_window_height,
            cfg.capture_fps,
            cfg.bettercam_monitor_id,
            cfg.bettercam_gpu_id,
            int(getattr(cfg, "bettercam_max_buffer_len", 4)),
            float(getattr(cfg, "bettercam_acquire_timeout", 0.02)),
            cfg.Obs_camera_id,
            self._read_publish_mode(),
        )

    def _calculate_frame_interval(self):
        return 1.0 / max(1, int(cfg.capture_fps))

    def _setup_backend(self):
        if self._capture_backend == "bettercam":
            self.setup_bettercam()
        elif self._capture_backend == "obs":
            self.setup_obs()
        elif self._capture_backend == "mss":
            self.setup_mss()

    def _release_backend(self):
        bc = getattr(self, "bc", None)
        if bc is not None:
            try:
                if getattr(bc, "is_capturing", False):
                    bc.stop()
            except Exception:
                pass
            finally:
                self.bc = None

        obs_camera = getattr(self, "obs_camera", None)
        if obs_camera is not None:
            try:
                obs_camera.release()
            except Exception:
                pass
            finally:
                self.obs_camera = None

        sct = getattr(self, "sct", None)
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass
            finally:
                self.sct = None

    def _log_capture_warning(self, backend_name: str, exc: Exception) -> None:
        now = time.monotonic()
        last_warn = float(getattr(self, "_last_capture_warn_at", 0.0) or 0.0)
        if now - last_warn >= 2.0:
            self._last_capture_warn_at = now
            streak = int(getattr(self, "_capture_error_streak", 0) or 0)
            logger.warning(f"[Capture] {backend_name} frame grab failed (streak={streak}): {exc}")

    def setup_bettercam(self):
        import bettercam

        max_buf = max(1, int(getattr(cfg, "bettercam_max_buffer_len", 4)))
        self.bc = bettercam.create(
            device_idx=cfg.bettercam_gpu_id,
            output_idx=cfg.bettercam_monitor_id,
            output_color="BGR",
            max_buffer_len=max_buf,
            region=None
        )
        region = self.calculate_screen_offset(
            custom_region=(self.bc.width, self.bc.height) if len(self._custom_region) == 0 else self._custom_region,
            x_offset=self._offset_x if self._offset_x is not None else 0,
            y_offset=self._offset_y if self._offset_y is not None else 0
        )
        if not self.bc.is_capturing:
            self.bc.start(
                region=region,
                target_fps=cfg.capture_fps
            )
        self._monitor_region = region

    def setup_obs(self):
        camera_id = self.find_obs_virtual_camera() if cfg.Obs_camera_id == 'auto' else int(cfg.Obs_camera_id) if cfg.Obs_camera_id.isdigit() else None
        if camera_id is None or camera_id < 0:
            logger.info('[Capture] OBS Virtual Camera not found')
            exit(0)

        self.obs_camera = cv2.VideoCapture(camera_id)
        self.obs_camera.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.detection_window_width)
        self.obs_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.detection_window_height)
        self.obs_camera.set(cv2.CAP_PROP_FPS, cfg.capture_fps)

    def setup_mss(self):
        left, top, width, height = self.calculate_mss_offset()
        self.monitor = {"left": left, "top": top, "width": width, "height": height}
        self._monitor_region = (left, top, left + width, top + height)

    def run(self):
        next_frame_at = time.perf_counter()
        bc_idle_since = None
        try:
            while self.running:
                try:
                    frame = self.capture_frame()
                except Exception as exc:
                    self._capture_error_streak = int(getattr(self, "_capture_error_streak", 0) or 0) + 1
                    if self.running:
                        self._log_capture_warning(str(getattr(self, "_capture_backend", "unknown")), exc)
                    frame = None
                if frame is not None:
                    bc_idle_since = None
                    self._publish_frame(frame)
                elif getattr(self, "_capture_backend", None) == "bettercam":
                    now = time.perf_counter()
                    if bc_idle_since is None:
                        bc_idle_since = now
                    timeout_s = max(0.001, float(getattr(self, "bettercam_acquire_timeout", 0.02) or 0.02))
                    if now - bc_idle_since >= timeout_s:
                        time.sleep(min(0.005, max(0.001, timeout_s * 0.25)))
                    else:
                        time.sleep(0.001)
                elif int(getattr(self, "_capture_error_streak", 0) or 0) > 0:
                    time.sleep(0.05)

                if getattr(self, "_capture_backend", None) != "bettercam":
                    bc_idle_since = None
                    next_frame_at = self._sleep_until_next_frame(next_frame_at)
        finally:
            self._release_backend()

    def capture_frame(self):
        if not getattr(self, "running", True):
            return None

        with self._backend_lock:
            if self._capture_backend == "bettercam":
                bc = self.bc
            else:
                bc = None

            if self._capture_backend == "obs" and self.obs_camera is not None:
                try:
                    ret_val, img = self.obs_camera.read()
                    if ret_val:
                        self._capture_error_streak = 0
                        return img
                    return None
                except Exception as exc:
                    self._capture_error_streak = int(getattr(self, "_capture_error_streak", 0) or 0) + 1
                    if self.running:
                        self._log_capture_warning("OBS", exc)
                    return None

            if self._capture_backend == "mss" and self.monitor is not None:
                try:
                    if self.sct is None:
                        self.sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
                    screenshot = self.sct.grab(self.monitor)
                    img = np.frombuffer(screenshot.bgra, np.uint8).reshape((screenshot.height, screenshot.width, 4))
                    self._capture_error_streak = 0
                    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                except Exception as exc:
                    self._capture_error_streak = int(getattr(self, "_capture_error_streak", 0) or 0) + 1
                    sct = self.sct
                    self.sct = None
                    if sct is not None:
                        try:
                            sct.close()
                        except Exception:
                            pass
                    if self.running:
                        self._log_capture_warning("MSS", exc)
                        prev_monitor = dict(self.monitor) if isinstance(self.monitor, dict) else self.monitor
                        try:
                            self.setup_mss()
                        except Exception:
                            self.monitor = prev_monitor
                    return None

        if bc is not None:
            try:
                frame = bc.get_latest_frame()
                if frame is not None:
                    self._capture_error_streak = 0
                return frame
            except Exception as e:
                self._capture_error_streak = int(getattr(self, "_capture_error_streak", 0) or 0) + 1
                if self.running:
                    self._log_capture_warning("BetterCam", e)

        return None

    def _publish_frame(self, frame):
        captured_at = time.perf_counter()
        with self._frame_cond:
            self._latest_frame = frame
            self._latest_frame_id += 1
            self._latest_frame_time = captured_at
            self._latest_frame_shape = frame.shape[:2]
            self._capture_times.append(captured_at)
            if len(self._capture_times) > 120:
                del self._capture_times[:60]
            self._frame_cond.notify_all()
        if self._publish_mode == "queue":
            packet = (frame, captured_at)
            try:
                self.frame_queue.put_nowait(packet)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                self.frame_queue.put_nowait(packet)

    def _sleep_until_next_frame(self, next_frame_at):
        next_frame_at += self._frame_interval
        now = time.perf_counter()
        sleep_for = next_frame_at - now
        if sleep_for > 0:
            if sleep_for > 0.0020:
                time.sleep(sleep_for - 0.0014)
            while time.perf_counter() < next_frame_at:
                time.sleep(0)
        else:
            next_frame_at = now
        return next_frame_at

    def get_new_frame(self):
        if self._publish_mode == "latest":
            with self._frame_cond:
                if self._latest_frame is None or self._latest_frame_id == self._last_frame_id:
                    self._frame_cond.wait(timeout=0.05)
                if not self.running:
                    return None
                frame = self._latest_frame
                frame_id = self._latest_frame_id
                captured_at = self._latest_frame_time
                if frame is None or frame_id == self._last_frame_id:
                    return None
                self._last_frame_id = frame_id
                self.last_frame_time = captured_at
                return frame
        try:
            item = self.frame_queue.get(timeout=0.1)
            if isinstance(item, tuple) and len(item) == 2:
                frame, captured_at = item
                self.last_frame_time = float(captured_at)
            else:
                frame = item
                self.last_frame_time = time.perf_counter()
            return frame
        except queue.Empty:
            return None

    def get_frame_with_time(self):
        frame = self.get_new_frame()
        if frame is None:
            return None, None
        return frame, getattr(self, "last_frame_time", None)

    def capture_fps_estimate(self):
        with self._frame_lock:
            times = list(self._capture_times)
        if len(times) < 2:
            return 0.0
        if time.perf_counter() - times[-1] > 1.0:
            return 0.0
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 0 else 0.0

    def frame_size(self):
        with self._frame_lock:
            shape = self._latest_frame_shape
        if shape:
            return int(shape[1]), int(shape[0])
        return int(cfg.detection_window_width), int(cfg.detection_window_height)

    def restart(self):
        with self._backend_lock:
            new_backend = self._selected_backend()
            if new_backend is None:
                return
            new_snapshot = self._capture_settings_snapshot(new_backend)

            if new_snapshot == self._settings_snapshot:
                return

            self._release_backend()
            self._capture_backend = new_backend
            self._publish_mode = self._read_publish_mode()
            self._setup_backend()
            self._clear_frame_queue()

            self._settings_snapshot = new_snapshot
            self._frame_interval = self._calculate_frame_interval()
            self.screen_x_center = int(cfg.detection_window_width / 2)
            self.screen_y_center = int(cfg.detection_window_height / 2)

            logger.info('[Capture] Capture reloaded')

    def calculate_screen_offset(self, custom_region=None, x_offset=None, y_offset=None):
        if x_offset is None:
            x_offset = 0
        if y_offset is None:
            y_offset = 0

        if not custom_region:
            screen_width, screen_height = self.get_primary_display_resolution()
        else:
            screen_width, screen_height = custom_region

        width = cfg.detection_window_width
        height = cfg.detection_window_height
        left, top = self._center_region(screen_width, screen_height, width, height, x_offset, y_offset)

        return (left, top, left + width, top + height)

    def _clear_frame_queue(self):
        with self._frame_cond:
            self._latest_frame = None
            self._latest_frame_id += 1
            self._latest_frame_time = None
            self._latest_frame_shape = None
            self._last_frame_id = self._latest_frame_id
            self._frame_cond.notify_all()
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                return

    def calculate_mss_offset(self):
        monitor = self.get_primary_display()
        left, top = self._center_region(
            monitor.width,
            monitor.height,
            cfg.detection_window_width,
            cfg.detection_window_height,
            0,
            0,
        )
        left += monitor.x
        top += monitor.y
        return int(left), int(top), int(cfg.detection_window_width), int(cfg.detection_window_height)

    def _center_region(self, screen_width, screen_height, width, height, x_offset, y_offset):
        if width > screen_width or height > screen_height:
            raise ValueError(
                f"[Capture] Detection window {width}x{height} is larger than display {screen_width}x{screen_height}."
            )

        left = int((screen_width - width) / 2 + x_offset)
        top = int((screen_height - height) / 2 - y_offset)

        left = max(0, min(left, screen_width - width))
        top = max(0, min(top, screen_height - height))
        return left, top

    def get_primary_display(self):
        monitors = list(get_monitors())
        if not monitors:
            raise RuntimeError("[Capture] No displays found.")

        return next((m for m in monitors if m.is_primary), monitors[0])

    def get_primary_display_resolution(self):
        try:
            monitor = self.get_primary_display()
            if monitor.width > 0 and monitor.height > 0:
                return int(monitor.width), int(monitor.height)
        except Exception:
            pass
        if IS_WINDOWS:
            try:
                import ctypes
                user32 = ctypes.windll.user32
                w = int(user32.GetSystemMetrics(0))
                h = int(user32.GetSystemMetrics(1))
                if w > 0 and h > 0:
                    return w, h
            except Exception:
                pass
        raise RuntimeError("[Capture] No displays found.")

    def find_obs_virtual_camera(self):
        max_tested = 20
        obs_camera_name = 'DSHOW'

        for i in range(max_tested):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if not cap.isOpened():
                continue
            if cap.getBackendName() == obs_camera_name:
                logger.info(f'[Capture] OBS Virtual Camera found at index {i}')
                cap.release()
                return i
            cap.release()
        return -1

    def print_startup_messages(self):
        version = 0
        try:
            with open('./version', 'r') as f:
                version = f.readline().split('=')[1].strip()
        except FileNotFoundError:
            logger.info('(version file is not found)')
        except Exception as e:
            logger.info(f'Error with read version file: {str(e)}')

        auto_mode = "ON (No hold hotkey)" if getattr(cfg, "mouse_auto_aim", False) else "OFF (Hotkey hold)"
        logger.info(f"""
Sunone Aimbot is started! (Version {version})
Auto-Lock: {auto_mode} | Single-Target Lock: {bool(getattr(cfg, "aim_always_lock_track", True))}
Hotkeys:
[{cfg.hotkey_targeting}] - Hold to aim (optional when Auto-Lock is ON)
[{getattr(cfg, "hotkey_lock_track", "None")}] - Hold to auto-track & lock single enemy (optional)
[{getattr(cfg, "hotkey_switch_target", "None")}] - Press to switch locked enemy (in multi-enemy fight)
[{getattr(cfg, "hotkey_lock_strength", "F5")}] - Cycle lock adhesion strength (Light -> MAX GLUE)
[{cfg.hotkey_exit}] - EXIT
[{cfg.hotkey_pause}] - Toggle PAUSE / RESUME aim
[{cfg.hotkey_reload_config}] - Reload config
""")

    def convert_to_circle(self, image):
        height, width = image.shape[:2]
        shape = (height, width)
        if self._circle_mask is None or self._circle_mask_shape != shape:
            mask = np.zeros(shape, dtype=np.uint8)
            cv2.ellipse(mask, (width // 2, height // 2), (width // 2, height // 2), 0, 0, 360, 255, -1)
            self._circle_mask = mask
            self._circle_mask_shape = shape
        return cv2.bitwise_and(image, image, mask=self._circle_mask)

    def Quit(self):
        self.running = False
        with self._frame_cond:
            self._frame_cond.notify_all()
        with self._backend_lock:
            self._release_backend()
        self.join()


capture = Capture()
capture.start()
