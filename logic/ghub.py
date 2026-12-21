from ctypes import *
from os import path
import time

from logic.logger import logger


class _POINT(Structure):
    _fields_ = [('x', LONG := c_long), ('y', c_long)]


class GhubMouse:
    def __init__(self, verify_move: bool = True):
        self.basedir = path.dirname(path.abspath(__file__))
        self.dlldir = path.join(self.basedir, 'ghub_mouse.dll')
        self.gm = None
        self.gmok = 0
        self.ioctl_dropped = False

        try:
            self.gm = CDLL(self.dlldir)
            self.gm.mouse_open.argtypes = []
            self.gm.mouse_open.restype = c_int
            self.gm.moveR.argtypes = [c_int, c_int]
            self.gm.moveR.restype = c_int
            self.gm.press.argtypes = [c_int]
            self.gm.press.restype = c_int
            self.gm.release.argtypes = []
            self.gm.release.restype = c_int
            self.gm.mouse_close.argtypes = []
            self.gm.mouse_close.restype = c_int
            self.gmok = int(bool(self.gm.mouse_open()))
        except Exception as exc:
            self.gm = None
            self.gmok = 0
            logger.warning(
                "[GHub] Failed to open ghub_mouse.dll (%s); falling back to Win32 SendInput "
                "(higher anti-cheat risk). Switch to hardware HID (e.g. MAKCU) when available.",
                exc,
            )
            return

        if not self.gmok:
            logger.warning(
                "[GHub] ghub_mouse.dll mouse_open() returned 0; falling back to Win32 SendInput "
                "(easily flagged by AC). Install/run older compatible LGHUB or switch to hardware HID."
            )
            return

        if verify_move and not self._verify_virtual_mouse():
            self.ioctl_dropped = True
            self.gmok = 0
            try:
                self.gm.mouse_close()
            except Exception:
                pass
            logger.warning(
                "[GHub] ghub_mouse.dll mouse_open() returned 1, but moveR() moved (0, 0) px "
                "(newer LGHUB >= 2022 / 2026.x ignores legacy IOCTL 0x2a2010). "
                "Falling back to Win32 SendInput so aiming still works while waiting for MAKCU "
                "(or install LGHUB 2021.3.5164 if you require real LGHUB virtual HID)."
            )

    def _verify_virtual_mouse(self) -> bool:
        """Probe whether ghub_mouse.dll IOCTL actually moves the cursor, and restore immediately."""
        if not self.gm or not self.gmok:
            return False
        pt0, pt1 = _POINT(), _POINT()
        if not windll.user32.GetCursorPos(byref(pt0)):
            return True  # Non-interactive desktop; keep gmok conservatively.
        test_dx = -6 if pt0.x > 100 else 6
        try:
            self.gm.moveR(test_dx, 0)
            time.sleep(0.015)
            windll.user32.GetCursorPos(byref(pt1))
            if pt1.x == pt0.x and pt1.y == pt0.y:
                time.sleep(0.02)
                windll.user32.GetCursorPos(byref(pt1))
            if pt1.x != pt0.x or pt1.y != pt0.y:
                self.gm.moveR(-test_dx, 0)
                return True
        except Exception:
            return False
        return False

    @staticmethod
    def _ghub_SendInput(*inputs):
        nInputs = len(inputs)
        LPINPUT = INPUT * nInputs
        pInputs = LPINPUT(*inputs)
        cbSize = c_int(sizeof(INPUT))
        return windll.user32.SendInput(nInputs, pInputs, cbSize)

    @staticmethod
    def _ghub_Input(structure):
        return INPUT(0, _INPUTunion(mi=structure))

    @staticmethod
    def _ghub_MouseInput(flags, x, y, data):
        return MOUSEINPUT(x, y, data, flags, 0, None)

    @staticmethod
    def _ghub_Mouse(flags, x=0, y=0, data=0):
        return GhubMouse._ghub_Input(GhubMouse._ghub_MouseInput(flags, x, y, data))

    def mouse_xy(self, x, y):
        if self.gmok:
            return self.gm.moveR(x, y)
        return self._ghub_SendInput(self._ghub_Mouse(0x0001, x, y))

    def mouse_down(self, key=1):
        if self.gmok:
            return self.gm.press(key)
        if key == 1:
            return self._ghub_SendInput(self._ghub_Mouse(0x0002))
        elif key == 2:
            return self._ghub_SendInput(self._ghub_Mouse(0x0008))

    def mouse_up(self, key=1):
        if self.gmok:
            return self.gm.release()
        if key == 1:
            return self._ghub_SendInput(self._ghub_Mouse(0x0004))
        elif key == 2:
            return self._ghub_SendInput(self._ghub_Mouse(0x0010))

    def mouse_close(self):
        if self.gmok:
            return self.gm.mouse_close()

LONG = c_long
DWORD = c_ulong
ULONG_PTR = POINTER(DWORD)
            
class MOUSEINPUT(Structure):
    _fields_ = (('dx', LONG),
                ('dy', LONG),
                ('mouseData', DWORD),
                ('dwFlags', DWORD),
                ('time', DWORD),
                ('dwExtraInfo', ULONG_PTR))

class _INPUTunion(Union):
    _fields_ = (('mi', MOUSEINPUT),)

class INPUT(Structure):
    _fields_ = (('type', DWORD),
                ('union', _INPUTunion))
    
gHub = GhubMouse()