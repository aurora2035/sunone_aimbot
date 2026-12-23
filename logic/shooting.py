import os
import queue
import threading

from logic.config_watcher import cfg
from logic.logger import logger
from logic.platform import input_backend

if cfg.mouse_rzr:
    from logic.rzctl import MOUSE_CLICK, RZCONTROL

if cfg.arduino_move or cfg.arduino_shoot:
    from logic.arduino import arduino


class Shooting(threading.Thread):
    def __init__(self):
        super(Shooting, self).__init__()
        self.queue = queue.Queue(maxsize=1)
        self.daemon = True
        self.name = "Shooting"
        self.button_pressed = False
        self._pressed_backend = None
        self._stopped = False
        self.ghub = None
        self.rzr = None
        self.makcu = None
        self._warned_makcu_unavailable = False
        self.lock = threading.Lock()

        if cfg.mouse_ghub:
            from logic.ghub import gHub
            self.ghub = gHub

        if cfg.mouse_rzr:
            self._init_rzr()

        if getattr(cfg, "makcu_shoot", False):
            from logic.makcu import get_makcu
            self.makcu = get_makcu(cfg, connect=True)

        self.start()

    def _init_rzr(self):
        global RZCONTROL, MOUSE_CLICK
        try:
            from logic.rzctl import MOUSE_CLICK, RZCONTROL
            dll_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rzctl.dll")
            rzr = RZCONTROL(dll_path)
            if not rzr.init():
                logger.error("[Shooting] Failed to initialize rzctl")
                self.rzr = None
            else:
                self.rzr = rzr
        except Exception as exc:
            logger.error("[Shooting] Exception initializing rzctl: %s", exc)
            self.rzr = None

    @staticmethod
    def _selected_backend():
        if cfg.mouse_rzr:
            return "rzr"
        if cfg.mouse_ghub:
            return "ghub"
        if cfg.arduino_shoot:
            return "arduino"
        if getattr(cfg, "makcu_shoot", False):
            return "makcu"
        return "native"

    def submit(self, bScope, shooting_state):
        if self._stopped:
            return
        item = (bool(bScope), bool(shooting_state))
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                pass

    def run(self):
        while not self._stopped:
            try:
                item = self.queue.get()
                if item is None:
                    break
                bScope, shooting_state = item
                self.shoot(bScope, shooting_state)
            except Exception as e:
                logger.error("[Shooting] Shooting thread crashed: %s", e)

    def force_release(self):
        with self.lock:
            if not self.button_pressed:
                self._pressed_backend = None
                return
            backend = self._pressed_backend or self._selected_backend()
            try:
                self._release(backend)
            finally:
                self.button_pressed = False
                self._pressed_backend = None

    def stop(self, timeout=0.5):
        with self.lock:
            self._stopped = True
            if self.button_pressed:
                backend = self._pressed_backend or self._selected_backend()
                try:
                    self._release(backend)
                finally:
                    self.button_pressed = False
                    self._pressed_backend = None
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=timeout)

    def shoot(self, bScope, shooting_state):
        with self.lock:
            if self._stopped:
                return
            target_backend = self._selected_backend()
            self._ensure_hardware(target_backend)
            should_press = False

            if cfg.mouse_auto_aim and (cfg.auto_shoot or cfg.triggerbot or cfg.force_click) and bScope:
                should_press = True
            elif cfg.auto_shoot and cfg.triggerbot:
                should_press = bool(bScope)
            elif cfg.auto_shoot:
                should_press = bool(shooting_state and bScope)

            if self.button_pressed and should_press:
                if self._pressed_backend is not None and self._pressed_backend != target_backend:
                    try:
                        self._release(self._pressed_backend)
                    finally:
                        self.button_pressed = False
                        self._pressed_backend = None
                    if self._press(target_backend):
                        self.button_pressed = True
                        self._pressed_backend = target_backend
            elif should_press and not self.button_pressed:
                if self._press(target_backend):
                    self.button_pressed = True
                    self._pressed_backend = target_backend
            elif not should_press and self.button_pressed:
                rel_backend = self._pressed_backend or target_backend
                try:
                    self._release(rel_backend)
                finally:
                    self.button_pressed = False
                    self._pressed_backend = None

    def _ensure_hardware(self, backend=None):
        backend = backend or self._selected_backend()

        if backend == "ghub" and self.ghub is None:
            from logic.ghub import gHub
            self.ghub = gHub

        if backend == "rzr" and self.rzr is None:
            self._init_rzr()

        if backend == "makcu":
            from logic.makcu import get_makcu
            self.makcu = get_makcu(cfg, connect=True)
            if not self.makcu.is_connected and not self._warned_makcu_unavailable:
                logger.warning(
                    "[Shooting] makcu_shoot=True but MAKCU is not connected; hardware auto-shoot paused."
                )
                self._warned_makcu_unavailable = True
            elif self.makcu.is_connected:
                self._warned_makcu_unavailable = False

    def _press(self, backend=None):
        backend = backend or self._selected_backend()
        try:
            if backend == "rzr":
                if self.rzr is None:
                    self._init_rzr()
                if self.rzr is None:
                    return False
                res = self.rzr.mouse_click(MOUSE_CLICK.LEFT_DOWN)
                return res is not False
            if backend == "ghub":
                if self.ghub is None:
                    from logic.ghub import gHub
                    self.ghub = gHub
                res = self.ghub.mouse_down()
                if not getattr(self.ghub, "gmok", False) and res == 0:
                    return False
                return res is not False
            if backend == "arduino":
                from logic.arduino import arduino
                res = arduino.press()
                return res is not False
            if backend == "makcu":
                if self.makcu is None:
                    from logic.makcu import get_makcu
                    self.makcu = get_makcu(cfg, connect=True)
                return bool(self.makcu.press("left"))
            ok = bool(input_backend.left_down())
            if not ok:
                logger.warning("[Shooting] Native mouse click backend is unavailable on this platform.")
            return ok
        except Exception as exc:
            logger.error("[Shooting] Press failed on backend %s: %s", backend, exc)
            return False

    def _release(self, backend=None):
        backend = backend or self._selected_backend()
        try:
            if backend == "rzr":
                if self.rzr is None:
                    return False
                res = self.rzr.mouse_click(MOUSE_CLICK.LEFT_UP)
                return res is not False
            if backend == "ghub":
                if self.ghub is None:
                    return False
                res = self.ghub.mouse_up()
                if not getattr(self.ghub, "gmok", False) and res == 0:
                    return False
                return res is not False
            if backend == "arduino":
                from logic.arduino import arduino
                res = arduino.release()
                return res is not False
            if backend == "makcu":
                if self.makcu is None:
                    from logic.makcu import get_makcu
                    self.makcu = get_makcu(cfg, connect=True)
                return bool(self.makcu.release("left"))
            ok = bool(input_backend.left_up())
            if not ok:
                logger.warning("[Shooting] Native mouse click backend is unavailable on this platform.")
            return ok
        except Exception as exc:
            logger.error("[Shooting] Release failed on backend %s: %s", backend, exc)
            return False


shooting = Shooting()
