from ctypes import *
from os import path
import struct
import time

from logic.logger import logger

try:
    _USER32_ERR = WinDLL("user32", use_last_error=True)
except Exception:
    _USER32_ERR = None

_GHUB_IOCTL = 0x2A2010
_GENERIC_WRITE = 0x40000000
_FILE_SHARE_RW = 0x00000003
_OPEN_EXISTING = 3
_INVALID_HANDLE = -1


class _POINT(Structure):
    _fields_ = [('x', LONG := c_long), ('y', c_long)]


class _IO_STATUS_BLOCK(Structure):
    _fields_ = [('Status', c_ulong), ('Information', c_size_t)]


class GhubMouse:
    def __init__(self, verify_move: bool = True):
        self.basedir = path.dirname(path.abspath(__file__))
        self.dlldir = path.join(self.basedir, 'ghub_mouse.dll')
        self.gm = None
        self.gmok = 0
        self.protocol = "sendinput"
        self.ioctl_dropped = False
        self._v2_handle = None
        self._v2_device_path = ""
        self._v2_buttons = 0
        self._v2_zero_move_paths: list[str] = []
        self.last_dispatch_info = {}

        real_win = self._has_real_win32_apis()
        if real_win and self._try_init_v2(verify_move=verify_move):
            return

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
            self.protocol = "sendinput"
            logger.warning(
                "[GHub] Failed to open ghub_mouse.dll (%s); falling back to Win32 SendInput "
                "(higher anti-cheat risk). Switch to hardware HID (e.g. MAKCU) when available.",
                exc,
            )
            return

        if not self.gmok:
            self.protocol = "sendinput"
            logger.warning(
                "[GHub] ghub_mouse.dll mouse_open() returned 0; falling back to Win32 SendInput "
                "(easily flagged by AC). Install/run older compatible LGHUB or switch to hardware HID."
            )
            return

        if verify_move and not self._verify_virtual_mouse():
            self.ioctl_dropped = True
            self.gmok = 0
            self.protocol = "sendinput"
            try:
                self.gm.mouse_close()
            except Exception:
                pass
            logger.warning(
                "[GHub] ghub_mouse.dll mouse_open() returned 1, but moveR() failed verification "
                "(newer LGHUB >= 2022 / 2026.x ignores or wraps 5-byte IOCTL 0x2a2010). "
                "Falling back to Win32 SendInput so aiming still works cleanly while waiting for MAKCU."
            )
            return

        self.protocol = "v1_dll"

    @staticmethod
    def _has_real_win32_apis() -> bool:
        try:
            k32 = getattr(windll, "kernel32", None)
            ntd = getattr(windll, "ntdll", None)
            u32 = getattr(windll, "user32", None)
            return bool(
                k32 is not None
                and ntd is not None
                and u32 is not None
                and hasattr(k32, "CreateFileW")
                and hasattr(k32, "CloseHandle")
                and hasattr(ntd, "NtDeviceIoControlFile")
                and hasattr(u32, "GetCursorPos")
            )
        except Exception:
            return False

    def _send_v2_report(self, handle, buttons: int, dx: int, dy: int, wheel: int = 0) -> int:
        ix = max(-32767, min(32767, int(dx)))
        iy = max(-32767, min(32767, int(dy)))
        iw = max(-127, min(127, int(wheel)))
        btn = int(buttons) & 0xFF
        payload = struct.pack("<BBhhbb", btn, 0, ix, iy, iw, 0)
        buf = (c_ubyte * 8).from_buffer_copy(payload)
        iosb = _IO_STATUS_BLOCK()
        st = windll.ntdll.NtDeviceIoControlFile(
            handle, None, None, None, byref(iosb), _GHUB_IOCTL, buf, 8, None, 0
        )
        return int(st)

    def _measure_step(self, move_fn, step_x: int, step_y: int) -> tuple[bool, int, int]:
        pt0, pt1 = _POINT(), _POINT()
        if not windll.user32.GetCursorPos(byref(pt0)):
            return False, 0, 0
        try:
            move_fn(step_x, step_y)
            time.sleep(0.015)
            windll.user32.GetCursorPos(byref(pt1))
            if pt1.x == pt0.x and pt1.y == pt0.y:
                time.sleep(0.02)
                windll.user32.GetCursorPos(byref(pt1))
        except Exception:
            return False, 0, 0
        return True, int(pt1.x - pt0.x), int(pt1.y - pt0.y)

    def _verify_4way(self, move_fn) -> bool:
        """Verify X and Y respond cleanly in both + and - directions without axis swap/wrap."""
        pt0 = _POINT()
        if not windll.user32.GetCursorPos(byref(pt0)):
            return False
        sx = -8 if pt0.x > 120 else 8
        sy = -8 if pt0.y > 120 else 8
        steps = (
            (sx, 0),
            (-sx, 0),
            (0, sy),
            (0, -sy),
        )
        saw_nonzero = False
        for step_x, step_y in steps:
            ok, dx, dy = self._measure_step(move_fn, step_x, step_y)
            if not ok:
                return False
            if dx != 0 or dy != 0:
                saw_nonzero = True
            if step_x != 0:
                if (dx * step_x) <= 0 or abs(dx) < 3 or abs(dy) > 3:
                    return False
            if step_y != 0:
                if (dy * step_y) <= 0 or abs(dy) < 3 or abs(dx) > 3:
                    return False
        return saw_nonzero

    def _try_init_v2(self, verify_move: bool = True) -> bool:
        """Detect LGHUB >= 2022/2026 8-byte 16-bit virtual HID IOCTL device."""
        try:
            k32 = windll.kernel32
            k32.CreateFileW.argtypes = [c_wchar_p, c_ulong, c_ulong, c_void_p, c_ulong, c_ulong, c_void_p]
            k32.CreateFileW.restype = c_void_p
            k32.CloseHandle.argtypes = [c_void_p]
            k32.CloseHandle.restype = c_int
            ntd = windll.ntdll
            ntd.NtDeviceIoControlFile.argtypes = [
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
                c_ulong, c_void_p, c_ulong, c_void_p, c_ulong,
            ]
            ntd.NtDeviceIoControlFile.restype = c_ulong
        except Exception:
            return False

        for idx in range(1, 10):
            dev_path = rf"\\?\ROOT#SYSTEM#{idx:04d}#{{1abc05c0-c378-41b9-9cef-df1aba82b015}}"
            try:
                h = k32.CreateFileW(dev_path, _GENERIC_WRITE, _FILE_SHARE_RW, None, _OPEN_EXISTING, 0, None)
            except Exception:
                continue
            if not h or int(h) in (0, _INVALID_HANDLE, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF):
                continue

            if not verify_move:
                st = self._send_v2_report(h, 0, 0, 0, 0)
                if st == 0:
                    self._v2_handle = h
                    self._v2_device_path = dev_path
                    self.protocol = "v2_16bit"
                    self.gmok = 1
                    self.ioctl_dropped = False
                    logger.info("[GHub] Using LGHUB 16-bit virtual HID IOCTL (%s).", dev_path)
                    return True
                try:
                    k32.CloseHandle(h)
                except Exception:
                    pass
                continue

            v2_statuses: list[int] = []

            def _v2_probe(dx: int, dy: int, hh=h) -> bool:
                st = self._send_v2_report(hh, 0, dx, dy, 0)
                v2_statuses.append(st)
                return st == 0

            pt_probe = _POINT()
            probe_dx = -10 if (windll.user32.GetCursorPos(byref(pt_probe)) and pt_probe.x > 120) else 10
            _, dx_probe, dy_probe = self._measure_step(_v2_probe, probe_dx, 0)
            if dx_probe != 0 or dy_probe != 0:
                self._measure_step(_v2_probe, -probe_dx, 0)
                verified = self._verify_4way(_v2_probe)
            else:
                verified = False
                if v2_statuses and v2_statuses[0] == 0:
                    self._v2_zero_move_paths.append(dev_path)

            if verified:
                self._v2_handle = h
                self._v2_device_path = dev_path
                self.protocol = "v2_16bit"
                self.gmok = 1
                self.ioctl_dropped = False
                logger.info("[GHub] Verified LGHUB 16-bit virtual HID IOCTL (%s).", dev_path)
                return True

            try:
                k32.CloseHandle(h)
            except Exception:
                pass
        if self._v2_zero_move_paths:
            self.ioctl_dropped = True
            logger.warning(
                "[GHub] LGHUB V2 virtual HID handle %s opened and returned STATUS_SUCCESS, "
                "but moved cursor 0px (start Logitech G HUB / lghub_agent.exe if you want driver HID, "
                "otherwise SendInput fallback will handle movement).",
                self._v2_zero_move_paths[0],
            )
        return False

    def _verify_virtual_mouse(self) -> bool:
        """Probe whether legacy 5-byte ghub_mouse.dll IOCTL moves correctly without axis/sign swap."""
        if not self.gm or not self.gmok:
            return False
        if self._has_real_win32_apis():
            return self._verify_4way(lambda dx, dy: self.gm.moveR(int(dx), int(dy)))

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
            dx = int(pt1.x - pt0.x)
            dy = int(pt1.y - pt0.y)
            if (dx * test_dx) > 0 and abs(dy) <= 2:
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
        if _USER32_ERR is not None:
            set_last_error(0)
            sent = _USER32_ERR.SendInput(nInputs, pInputs, cbSize)
            return int(sent), int(get_last_error())
        return int(windll.user32.SendInput(nInputs, pInputs, cbSize)), 0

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
        ix = int(x)
        iy = int(y)
        if self.gmok and self.protocol == "v2_16bit" and self._v2_handle is not None:
            st = self._send_v2_report(self._v2_handle, self._v2_buttons, ix, iy, 0)
            ok = st == 0
            self.last_dispatch_info = {
                "backend": "ghub_v2_16bit",
                "gmok": 1,
                "ioctl_dropped": False,
                "x": ix,
                "y": iy,
                "ret": 1 if ok else 0,
                "ntstatus": int(st),
                "win32_err": 0,
            }
            if not ok:
                self.ioctl_dropped = True
                self.gmok = 0
                self.protocol = "sendinput"
                return 0
            return 1
        if self.gmok:
            ret = self.gm.moveR(ix, iy)
            self.last_dispatch_info = {
                "backend": "ghub_dll",
                "gmok": 1,
                "ioctl_dropped": bool(self.ioctl_dropped),
                "x": ix,
                "y": iy,
                "ret": int(ret) if ret is not None else None,
                "win32_err": 0,
            }
            return ret
        sent, win32_err = self._ghub_SendInput(self._ghub_Mouse(0x0001, ix, iy))
        self.last_dispatch_info = {
            "backend": "ghub_sendinput",
            "gmok": 0,
            "ioctl_dropped": bool(self.ioctl_dropped),
            "x": ix,
            "y": iy,
            "ret": int(sent),
            "win32_err": int(win32_err),
        }
        return sent

    def mouse_down(self, key=1):
        if self.gmok and self.protocol == "v2_16bit" and self._v2_handle is not None:
            bit = 1 if int(key) == 1 else (2 if int(key) == 2 else (4 if int(key) == 3 else 0))
            self._v2_buttons |= bit
            st = self._send_v2_report(self._v2_handle, self._v2_buttons, 0, 0, 0)
            return 1 if st == 0 else 0
        if self.gmok:
            return self.gm.press(key)
        if key == 1:
            return self._ghub_SendInput(self._ghub_Mouse(0x0002))[0]
        elif key == 2:
            return self._ghub_SendInput(self._ghub_Mouse(0x0008))[0]

    def mouse_up(self, key=1):
        if self.gmok and self.protocol == "v2_16bit" and self._v2_handle is not None:
            bit = 1 if int(key) == 1 else (2 if int(key) == 2 else (4 if int(key) == 3 else 0))
            self._v2_buttons &= ~bit
            st = self._send_v2_report(self._v2_handle, self._v2_buttons, 0, 0, 0)
            return 1 if st == 0 else 0
        if self.gmok:
            return self.gm.release()
        if key == 1:
            return self._ghub_SendInput(self._ghub_Mouse(0x0004))[0]
        elif key == 2:
            return self._ghub_SendInput(self._ghub_Mouse(0x0010))[0]

    def mouse_close(self):
        if self._v2_handle is not None:
            h = self._v2_handle
            self._v2_handle = None
            try:
                if self._v2_buttons:
                    self._v2_buttons = 0
                    self._send_v2_report(h, 0, 0, 0, 0)
            except Exception:
                pass
            try:
                windll.kernel32.CloseHandle(h)
            except Exception:
                pass
        if self.gmok and self.gm is not None:
            return self.gm.mouse_close()

    def __del__(self):
        try:
            self.mouse_close()
        except Exception:
            pass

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