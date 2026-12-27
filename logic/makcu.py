"""MAKCU (Dual ESP32-S3 HID passthrough) high-speed serial controller.

Supports MAKCU V4 (4,000,000 bps default, ``km.version()``, ``km.baud()``,
``km.move()``, ``km.left()``) as well as V1–V3 legacy 115,200 bps firmware
with automatic binary baudrate negotiation (``0xDE 0xAD 0x05 0x00 0xA5 ...``).

This module gracefully handles missing ``pyserial`` in headless unit-test
environments via dependency injection (``serial_factory`` / ``port_lister``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Callable, Iterable, Optional

try:
    import serial  # type: ignore
    import serial.tools.list_ports  # type: ignore
except ImportError:  # pragma: no cover - allows offline unit testing without pyserial
    serial = None  # type: ignore[assignment]

from logic.logger import logger


MAKCU_DEFAULT_BAUD = 4_000_000
MAKCU_FALLBACK_BAUD = 115_200
MAKCU_LEGACY_4M_FRAME = bytes((0xDE, 0xAD, 0x05, 0x00, 0xA5, 0x00, 0x09, 0x3D, 0x00))

CH343_VID = 0x1A86
CH343_PID = 0x55D3
ESP32_VID = 0x303A

LINE_ENDINGS: dict[str, bytes] = {
    "auto": b"\r\n",
    "crlf": b"\r\n",
    "cr": b"\r",
    "lf": b"\n",
}

BUTTON_COMMANDS: dict[str, str] = {
    "left": "km.left",
    "right": "km.right",
    "middle": "km.middle",
    "ms1": "km.ms1",
    "ms2": "km.ms2",
}

MAKCU_MOUSE_BUTTON_MAP: dict[str, str] = {
    "LeftMouseButton": "left",
    "RightMouseButton": "right",
    "MiddleMouseButton": "middle",
    "X1MouseButton": "ms1",
    "X2MouseButton": "ms2",
    "left": "left",
    "right": "right",
    "middle": "middle",
    "ms1": "ms1",
    "ms2": "ms2",
}


@dataclass
class MakcuConfig:
    port: str = "auto"
    baudrate: int = MAKCU_DEFAULT_BAUD
    auto_baud: bool = True
    line_ending: str = "auto"
    bit16_move: bool = True
    human_curve: bool = False
    reconnect: bool = True


def normalize_line_ending(mode: str) -> bytes:
    return LINE_ENDINGS.get(str(mode or "auto").strip().lower(), b"\r\n")


def candidate_line_endings(mode: str) -> list[bytes]:
    """Return ordered candidate EOL sequences for handshake negotiation."""
    norm = str(mode or "auto").strip().lower()
    if norm == "auto":
        return [b"\r\n", b"\r", b"\n"]
    return [LINE_ENDINGS.get(norm, b"\r\n")]


def _extract_com_number(port_name: str) -> Optional[int]:
    m = re.match(r"^COM(\d+)$", str(port_name or "").strip(), re.IGNORECASE)
    return int(m.group(1)) if m else None


def score_makcu_port(port_info: Any) -> int:
    """Rank a serial port descriptor by likelihood of being a MAKCU CH343 bridge."""
    device = str(getattr(port_info, "device", "") or "").lower()
    desc = str(getattr(port_info, "description", "") or "").lower()
    hwid = str(getattr(port_info, "hwid", "") or "").lower()
    mfg = str(getattr(port_info, "manufacturer", "") or "").lower()
    text = f"{device} {desc} {hwid} {mfg}"

    if "bluetooth" in text or "蓝牙" in text:
        return -100

    vid = getattr(port_info, "vid", None)
    pid = getattr(port_info, "pid", None)

    score = 0
    if vid == CH343_VID and pid == CH343_PID:
        score += 100
    elif vid == CH343_VID:
        score += 35
    elif vid == ESP32_VID:
        score += 45

    if "makcu" in text:
        score += 90
    if "ch343" in text or "usb-enhanced-serial" in text:
        score += 75
    elif "usb single serial" in text or "wch" in text:
        score += 40
    elif "vid_1a86" in hwid and "pid_55d3" in hwid:
        score += 100

    return score


def list_candidate_ports(port_lister: Optional[Callable[[], Iterable[Any]]] = None) -> list[tuple[int, Any]]:
    lister = port_lister or (serial.tools.list_ports.comports if serial is not None else None)
    if lister is None:
        return []
    ranked: list[tuple[int, Any]] = []
    for info in lister():
        score = score_makcu_port(info)
        if score > 0:
            ranked.append((score, info))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def _default_serial_factory(**kwargs: Any) -> Any:
    if serial is None:
        raise RuntimeError(
            "pyserial is not installed; run `pip install pyserial` or launch via run_ai.bat."
        )
    return serial.Serial(**kwargs)


def split_signed_8bit(value: int) -> list[int]:
    """Split an integer delta into chunks within [-127, 127]."""
    iv = int(value)
    if iv == 0:
        return [0]
    parts: list[int] = []
    step = 127 if iv > 0 else -127
    while abs(iv) > 127:
        parts.append(step)
        iv -= step
    if iv != 0:
        parts.append(iv)
    return parts


class MakcuMouse:
    """Thread-safe MAKCU serial driver with auto-detection, baud negotiation & auto-reconnect."""

    def __init__(
        self,
        config: Optional[MakcuConfig] = None,
        serial_factory: Optional[Callable[..., Any]] = None,
        port_lister: Optional[Callable[[], Iterable[Any]]] = None,
        auto_connect: bool = False,
    ) -> None:
        self.config = config or MakcuConfig()
        self._serial_factory = serial_factory or _default_serial_factory
        self._port_lister = port_lister
        self._lock = threading.RLock()
        self._serial: Any = None
        self._connected_port: Optional[str] = None
        self._active_baud: int = int(self.config.baudrate or MAKCU_DEFAULT_BAUD)
        self._firmware_version: str = ""
        self._pressed_buttons: set[str] = set()
        self._last_connect_attempt: float = 0.0
        self._reconnect_cooldown_s: float = 1.2
        self._cmds_since_drain: int = 0
        self._negotiated_eol: Optional[bytes] = None
        self._warned_high_com: bool = False

        if auto_connect:
            self.connect()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return bool(self._serial is not None and getattr(self._serial, "is_open", False))

    @property
    def connected_port(self) -> Optional[str]:
        with self._lock:
            return self._connected_port

    @property
    def active_baudrate(self) -> int:
        with self._lock:
            return self._active_baud

    @property
    def firmware_version(self) -> str:
        with self._lock:
            return self._firmware_version

    def _effective_eol(self) -> bytes:
        mode = str(self.config.line_ending or "auto").strip().lower()
        if mode == "auto" and self._negotiated_eol is not None:
            return self._negotiated_eol
        return normalize_line_ending(mode)

    def update_config(self, config: MakcuConfig) -> bool:
        """Apply new config; reconnect and reset cooldown when link parameters changed."""
        with self._lock:
            old_eol = str(self.config.line_ending or "auto").strip().lower()
            new_eol = str(config.line_ending or "auto").strip().lower()
            link_changed = (
                str(config.port).strip() != str(self.config.port).strip()
                or int(config.baudrate) != int(self.config.baudrate)
                or bool(config.auto_baud) != bool(self.config.auto_baud)
                or old_eol != new_eol
            )
            self.config = config
            if link_changed:
                self._last_connect_attempt = 0.0
                self._negotiated_eol = None
                if self.is_connected:
                    self.close()
                    return True
            return link_changed

    # ------------------------------------------------------------- connection
    def _open_port(self, port_name: str, baudrate: int) -> Any:
        ser = self._serial_factory(
            port=port_name,
            baudrate=int(baudrate),
            bytesize=getattr(serial, "EIGHTBITS", 8) if serial is not None else 8,
            parity=getattr(serial, "PARITY_NONE", "N") if serial is not None else "N",
            stopbits=getattr(serial, "STOPBITS_ONE", 1) if serial is not None else 1,
            timeout=0.05,
            write_timeout=0.05,
        )
        # Clear any stray CH343 RX prompts left in OS buffer before handshake.
        self._clear_rx(ser)
        return ser

    @staticmethod
    def _clear_rx(ser: Any) -> None:
        try:
            if hasattr(ser, "reset_input_buffer"):
                ser.reset_input_buffer()
            elif getattr(ser, "in_waiting", 0) > 0:
                ser.read(int(ser.in_waiting))
        except Exception:
            pass

    @staticmethod
    def _set_baud(ser: Any, baudrate: int) -> None:
        try:
            ser.baudrate = int(baudrate)
        except Exception:
            pass

    def _probe_version(self, ser: Any, eol: bytes, wait_s: float = 0.04) -> tuple[bool, str]:
        """Send ``km.version()`` and inspect response for MAKCU / km. prompt markers."""
        self._clear_rx(ser)
        payload = b"km.version()" + eol
        try:
            written = ser.write(payload)
            if written is not None and int(written) < len(payload):
                return False, ""
            if hasattr(ser, "flush"):
                ser.flush()
        except Exception:
            return False, ""

        deadline = time.monotonic() + max(0.015, wait_s)
        chunks: list[bytes] = []
        while time.monotonic() < deadline:
            waiting = int(getattr(ser, "in_waiting", 0) or 0)
            if waiting > 0:
                data = ser.read(waiting)
                if data:
                    chunks.append(bytes(data))
                    joined = b"".join(chunks).decode("utf-8", errors="ignore")
                    if "makcu" in joined.lower() or ">>>" in joined:
                        break
            else:
                try:
                    # Handle mock serial implementations returning available data on read_all/read.
                    if hasattr(ser, "read_all") and not hasattr(ser, "in_waiting"):
                        data = ser.read_all()
                        if data:
                            chunks.append(bytes(data))
                            break
                except Exception:
                    pass
                time.sleep(0.004)

        if not chunks and hasattr(ser, "read"):
            try:
                waiting = int(getattr(ser, "in_waiting", 0) or 0)
                if waiting > 0:
                    chunks.append(bytes(ser.read(waiting)))
            except Exception:
                pass

        text = b"".join(chunks).decode("utf-8", errors="ignore").strip()
        lower = text.lower()
        ok = ("makcu" in lower) or ("km." in lower) or (">>>" in text)
        return ok, text

    def _probe_with_eols(
        self,
        ser: Any,
        eols: list[bytes],
        wait_s: float = 0.04,
    ) -> tuple[bool, str, bytes]:
        for eol in eols:
            ok, text = self._probe_version(ser, eol, wait_s=wait_s)
            if ok:
                return True, text, eol
        return False, "", eols[0]

    def _negotiate_on_port(self, port_name: str) -> tuple[Optional[Any], int, str, bool, bytes]:
        """Try connecting and probing MAKCU on one serial port across baudrates & line endings.

        Returns ``(serial_obj, active_baud, version_text, verified_handshake, eol)``.
        """
        target_baud = int(self.config.baudrate or MAKCU_DEFAULT_BAUD)
        if target_baud <= 0:
            target_baud = MAKCU_DEFAULT_BAUD
        eols = candidate_line_endings(self.config.line_ending)

        ser: Any = None
        try:
            ser = self._open_port(port_name, target_baud)
        except Exception as exc:
            logger.debug("[MAKCU] Failed opening %s at %d: %s", port_name, target_baud, exc)
            return None, target_baud, "", False, eols[0]

        wait_initial = 0.06 if target_baud <= MAKCU_FALLBACK_BAUD else 0.04
        ok, ver, matched_eol = self._probe_with_eols(ser, eols, wait_s=wait_initial)
        if ok:
            return ser, target_baud, ver, True, matched_eol

        if not self.config.auto_baud:
            return ser, target_baud, ver, False, eols[0]

        alt_baud = MAKCU_FALLBACK_BAUD if target_baud != MAKCU_FALLBACK_BAUD else MAKCU_DEFAULT_BAUD
        self._set_baud(ser, alt_baud)
        wait_alt = 0.06 if alt_baud <= MAKCU_FALLBACK_BAUD else 0.04
        ok_alt, ver_alt, matched_eol = self._probe_with_eols(ser, eols, wait_s=wait_alt)
        if not ok_alt:
            # Neither rate replied to km.version(); revert to requested baudrate and keep available as unverified.
            self._set_baud(ser, target_baud)
            return ser, target_baud, "", False, eols[0]

        reordered_eols = [matched_eol] + [e for e in eols if e != matched_eol]

        # Port answered at alt_baud! Attempt upgrade to target_baud if user wants 4M.
        if target_baud == MAKCU_DEFAULT_BAUD and alt_baud == MAKCU_FALLBACK_BAUD:
            # Try V4 text baud switch first (`km.baud(4000000)`).
            try:
                self._clear_rx(ser)
                cmd = f"km.baud({MAKCU_DEFAULT_BAUD})".encode("ascii") + matched_eol
                written = ser.write(cmd)
                if written is not None and int(written) < len(cmd):
                    raise OSError(f"Serial short write ({written}/{len(cmd)} bytes)")
                if hasattr(ser, "flush"):
                    ser.flush()
                time.sleep(0.03)
                self._set_baud(ser, MAKCU_DEFAULT_BAUD)
                ok_v4, ver_v4, eol_v4 = self._probe_with_eols(ser, reordered_eols)
                if ok_v4:
                    logger.info("[MAKCU] Switched firmware baudrate to %d via km.baud().", MAKCU_DEFAULT_BAUD)
                    return ser, MAKCU_DEFAULT_BAUD, ver_v4 or ver_alt, True, eol_v4
            except Exception:
                pass

            # Fall back to legacy V1-V3 binary 4M switch frame from 115200.
            try:
                self._set_baud(ser, MAKCU_FALLBACK_BAUD)
                self._clear_rx(ser)
                written = ser.write(MAKCU_LEGACY_4M_FRAME)
                if written is not None and int(written) < len(MAKCU_LEGACY_4M_FRAME):
                    raise OSError(f"Serial short write ({written}/{len(MAKCU_LEGACY_4M_FRAME)} bytes)")
                if hasattr(ser, "flush"):
                    ser.flush()
                time.sleep(0.05)
                self._set_baud(ser, MAKCU_DEFAULT_BAUD)
                ok_leg, ver_leg, eol_leg = self._probe_with_eols(ser, reordered_eols)
                if ok_leg:
                    logger.info("[MAKCU] Switched firmware baudrate to %d via legacy binary frame.", MAKCU_DEFAULT_BAUD)
                    return ser, MAKCU_DEFAULT_BAUD, ver_leg or ver_alt, True, eol_leg
            except Exception:
                pass

            # Keep reliable 115200 connection if device stays locked at 115200.
            self._set_baud(ser, MAKCU_FALLBACK_BAUD)
            logger.warning(
                "[MAKCU] Responding at 115200 baud on %s, auto-switch to 4000000 did not reply; "
                "continuing at 115200 (or press USB1-side button 4 times / 1s to enable 4M mode).",
                port_name,
            )
            return ser, MAKCU_FALLBACK_BAUD, ver_alt, True, matched_eol

        # Device is running 4M while config asked for 115200: optionally switch or stay at 4M.
        if alt_baud == MAKCU_DEFAULT_BAUD and target_baud == MAKCU_FALLBACK_BAUD:
            try:
                self._clear_rx(ser)
                cmd = f"km.baud({MAKCU_FALLBACK_BAUD})".encode("ascii") + matched_eol
                written = ser.write(cmd)
                if written is not None and int(written) < len(cmd):
                    raise OSError(f"Serial short write ({written}/{len(cmd)} bytes)")
                if hasattr(ser, "flush"):
                    ser.flush()
                time.sleep(0.03)
                self._set_baud(ser, MAKCU_FALLBACK_BAUD)
                ok_down, ver_down, eol_down = self._probe_with_eols(ser, reordered_eols)
                if ok_down:
                    return ser, MAKCU_FALLBACK_BAUD, ver_down or ver_alt, True, eol_down
            except Exception:
                pass
            self._set_baud(ser, MAKCU_DEFAULT_BAUD)
            return ser, MAKCU_DEFAULT_BAUD, ver_alt, True, matched_eol

        return ser, alt_baud, ver_alt, True, matched_eol

    def connect(self, force: bool = False) -> bool:
        with self._lock:
            if self.is_connected and not force:
                return True
            if self._serial is not None:
                self.close()

            now = time.monotonic()
            self._last_connect_attempt = now

            configured = str(self.config.port or "auto").strip()
            is_explicit_port = configured.lower() != "auto"
            candidate_ports: list[str] = []
            if is_explicit_port:
                candidate_ports = [configured]
            else:
                ranked = list_candidate_ports(self._port_lister)
                candidate_ports = [str(info.device) for _, info in ranked if getattr(info, "device", None)]

            if not candidate_ports:
                logger.error(
                    "[MAKCU] No MAKCU/CH343 serial port detected. Verify USB2 is plugged into this PC "
                    "and CH343 driver is installed, or set makcu_port = COMx in config.ini."
                )
                return False

            fallback_candidate: Optional[tuple[Any, int, str, str, bytes]] = None
            for port_name in candidate_ports:
                ser, baud, ver, verified, matched_eol = self._negotiate_on_port(port_name)
                if ser is None:
                    continue
                if verified:
                    if fallback_candidate is not None:
                        try:
                            fallback_candidate[0].close()
                        except Exception:
                            pass
                    self._finish_connect(ser, port_name, baud, ver, verified=True, eol=matched_eol)
                    return True
                if is_explicit_port and fallback_candidate is None:
                    fallback_candidate = (ser, baud, ver, port_name, matched_eol)
                else:
                    try:
                        ser.close()
                    except Exception:
                        pass

            if fallback_candidate is not None:
                ser, baud, ver, port_name, matched_eol = fallback_candidate
                self._finish_connect(ser, port_name, baud, ver, verified=False, eol=matched_eol)
                return True

            if is_explicit_port:
                logger.error("[MAKCU] Failed to open serial port: %s", ", ".join(candidate_ports))
            else:
                logger.error(
                    "[MAKCU] Scanned candidate ports (%s) but none answered km.version(); "
                    "refusing to connect to unverified serial device (set explicit COMx if custom quiet firmware).",
                    ", ".join(candidate_ports),
                )
            return False

    def _finish_connect(
        self,
        ser: Any,
        port_name: str,
        baud: int,
        ver: str,
        verified: bool,
        eol: Optional[bytes] = None,
    ) -> None:
        self._serial = ser
        self._connected_port = port_name
        self._active_baud = int(baud)
        self._firmware_version = ver.splitlines()[0].strip() if ver else ""
        self._cmds_since_drain = 0
        self._negotiated_eol = eol if verified else None

        com_num = _extract_com_number(port_name)
        if com_num is not None and com_num >= 10 and not self._warned_high_com:
            logger.warning(
                "[MAKCU] Port %s is >= COM10; if you hit dropouts, reassign CH343 to COM1-COM9 in Device Manager.",
                port_name,
            )
            self._warned_high_com = True

        # Switch operational timeout low so runtime writes never stall loop timing.
        try:
            if hasattr(ser, "timeout"):
                ser.timeout = 0
        except Exception:
            pass

        if verified:
            logger.info(
                "[MAKCU] Connected port=%s baud=%d version=%s",
                port_name,
                baud,
                self._firmware_version or "km.MAKCU",
            )
        else:
            logger.warning(
                "[MAKCU] Opened %s at %d baud without km.version() reply (custom/quiet firmware); "
                "continuing with text command stream.",
                port_name,
                baud,
            )

    def ensure_connected(self) -> bool:
        with self._lock:
            if self.is_connected:
                return True
            if not self.config.reconnect and self._last_connect_attempt > 0.0:
                return False
            if time.monotonic() - self._last_connect_attempt < self._reconnect_cooldown_s:
                return False
            return self.connect()

    def close(self) -> None:
        with self._lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                except Exception:
                    pass
            self._serial = None
            self._connected_port = None
            self._pressed_buttons.clear()

    def __del__(self) -> None:
        self.close()

    # --------------------------------------------------------------- commands
    def _drain_rx_if_needed(self) -> None:
        ser = self._serial
        if ser is None:
            return
        try:
            waiting = int(getattr(ser, "in_waiting", 0) or 0)
            if waiting >= 32 or self._cmds_since_drain >= 12:
                if waiting > 0:
                    ser.read(waiting)
                self._cmds_since_drain = 0
        except Exception:
            pass

    def _write_command(self, cmd: str) -> bool:
        with self._lock:
            if not self.ensure_connected():
                return False
            ser = self._serial
            if ser is None:
                return False
            self._drain_rx_if_needed()
            payload = cmd.encode("ascii") + self._effective_eol()
            try:
                written = ser.write(payload)
                if written is not None and int(written) < len(payload):
                    raise OSError(f"Serial short write ({written}/{len(payload)} bytes)")
                self._cmds_since_drain += 1
                return True
            except Exception as exc:
                logger.error("[MAKCU] Serial write failed (%s): %s", self._connected_port, exc)
                self.close()
                return False

    def _query_command(self, cmd: str, wait_s: float = 0.025) -> Optional[str]:
        """Send a read-only ``km.*()`` query and return the stripped response line."""
        with self._lock:
            if not self.ensure_connected():
                return None
            ser = self._serial
            if ser is None:
                return None
            self._clear_rx(ser)
            self._cmds_since_drain = 0
            payload = cmd.encode("ascii") + self._effective_eol()
            try:
                written = ser.write(payload)
                if written is not None and int(written) < len(payload):
                    raise OSError(f"Serial short write ({written}/{len(payload)} bytes)")
                if hasattr(ser, "flush"):
                    ser.flush()
            except Exception as exc:
                logger.error("[MAKCU] Serial query failed (%s): %s", self._connected_port, exc)
                self.close()
                return None

            deadline = time.monotonic() + max(0.008, float(wait_s))
            chunks: list[bytes] = []
            while time.monotonic() < deadline:
                waiting = int(getattr(ser, "in_waiting", 0) or 0)
                if waiting > 0:
                    data = ser.read(waiting)
                    if data:
                        chunks.append(bytes(data))
                        if b">>>" in b"".join(chunks):
                            break
                else:
                    try:
                        if hasattr(ser, "read_all") and not hasattr(ser, "in_waiting"):
                            data = ser.read_all()
                            if data:
                                chunks.append(bytes(data))
                                if b">>>" in b"".join(chunks):
                                    break
                    except Exception:
                        pass
                    time.sleep(0.0003)

            if not chunks:
                return None
            text = b"".join(chunks).decode("utf-8", errors="ignore")
            cmd_head = cmd.split("(", 1)[0].strip().lower()
            values: list[str] = []
            for raw_line in text.replace("\r", "\n").split("\n"):
                line = raw_line.replace(">>>", "").strip()
                if not line:
                    continue
                lower = line.lower()
                if lower == cmd.strip().lower() or lower.startswith(cmd_head + "("):
                    continue
                values.append(line)
            if not values:
                return None
            return values[-1]

    def query_button(self, button_name: str, wait_s: float = 0.025) -> Optional[bool]:
        """Query physical mouse button state directly from MAKCU over serial.

        Accepts Windows key names (``X1MouseButton``, ``X2MouseButton``, etc.)
        or MAKCU button names (``ms1``, ``ms2``, ``left``, ``right``, ``middle``).
        Returns ``True``/``False`` when the firmware replies, or ``None`` if the
        key is not a MAKCU mouse button or the query did not receive a state value.
        """
        raw = str(button_name or "").strip()
        btn = MAKCU_MOUSE_BUTTON_MAP.get(raw) or MAKCU_MOUSE_BUTTON_MAP.get(raw.lower())
        if not btn:
            return None
        cmd_prefix = BUTTON_COMMANDS.get(btn)
        if not cmd_prefix:
            return None
        ans = self._query_command(f"{cmd_prefix}()", wait_s=wait_s)
        if ans is None:
            return None
        norm = ans.strip().lower()
        if norm in {"1", "true", "pressed", "down"}:
            return True
        if norm in {"0", "false", "released", "up"}:
            return False
        return None

    def move(self, x: int, y: int) -> bool:
        """Send relative mouse displacement via ``km.move(dx,dy)``."""
        dx = int(x)
        dy = int(y)
        if dx == 0 and dy == 0:
            return True

        with self._lock:
            if self.config.bit16_move:
                dx = max(-32767, min(32767, dx))
                dy = max(-32767, min(32767, dy))
                mag = abs(dx) + abs(dy)
                if self.config.human_curve and mag > 8:
                    steps = max(2, min(8, mag // 12))
                    return self._write_command(f"km.move({dx},{dy},{steps})")
                return self._write_command(f"km.move({dx},{dy})")

            x_parts = split_signed_8bit(dx)
            y_parts = split_signed_8bit(dy)
            steps = max(len(x_parts), len(y_parts))
            for i in range(steps):
                px = x_parts[i] if i < len(x_parts) else 0
                py = y_parts[i] if i < len(y_parts) else 0
                if not self._write_command(f"km.move({px},{py})"):
                    return False
            return True

    def press(self, button: str = "left") -> bool:
        cmd_prefix = BUTTON_COMMANDS.get(button.lower(), "km.left")
        with self._lock:
            ok = self._write_command(f"{cmd_prefix}(1)")
            if ok:
                self._pressed_buttons.add(button.lower())
            return ok

    def release(self, button: str = "left") -> bool:
        cmd_prefix = BUTTON_COMMANDS.get(button.lower(), "km.left")
        with self._lock:
            ok = self._write_command(f"{cmd_prefix}(0)")
            self._pressed_buttons.discard(button.lower())
            return ok

    def click(self, button: str = "left", hold_ms: float = 12.0) -> bool:
        with self._lock:
            if not self.press(button):
                return False
            if hold_ms > 0.0:
                time.sleep(hold_ms / 1000.0)
            return self.release(button)

    def release_all(self) -> None:
        with self._lock:
            for btn in list(self._pressed_buttons):
                self.release(btn)


_MAKCU_LOCK = threading.Lock()
_MAKCU_INSTANCE: Optional[MakcuMouse] = None


def makcu_config_from_cfg(cfg_obj: Any) -> MakcuConfig:
    return MakcuConfig(
        port=str(getattr(cfg_obj, "makcu_port", "auto")).strip() or "auto",
        baudrate=int(getattr(cfg_obj, "makcu_baudrate", MAKCU_DEFAULT_BAUD) or MAKCU_DEFAULT_BAUD),
        auto_baud=bool(getattr(cfg_obj, "makcu_auto_baud", True)),
        line_ending=str(getattr(cfg_obj, "makcu_line_ending", "auto")).strip().lower(),
        bit16_move=bool(getattr(cfg_obj, "makcu_16_bit_mouse", True)),
        human_curve=bool(getattr(cfg_obj, "makcu_human_curve", False)),
        reconnect=bool(getattr(cfg_obj, "makcu_reconnect", True)),
    )


def get_makcu(cfg_obj: Any = None, connect: bool = True) -> MakcuMouse:
    """Return shared lazy MakcuMouse instance synchronized with config."""
    global _MAKCU_INSTANCE
    with _MAKCU_LOCK:
        if cfg_obj is None:
            from logic.config_watcher import cfg as runtime_cfg
            cfg_obj = runtime_cfg
        desired = makcu_config_from_cfg(cfg_obj)
        if _MAKCU_INSTANCE is None:
            _MAKCU_INSTANCE = MakcuMouse(config=desired, auto_connect=connect)
        else:
            _MAKCU_INSTANCE.update_config(desired)
            if connect and not _MAKCU_INSTANCE.is_connected:
                _MAKCU_INSTANCE.ensure_connected()
        return _MAKCU_INSTANCE


def release_active_makcu() -> None:
    """Release any held hardware mouse buttons on clean exit if MAKCU was initialized."""
    with _MAKCU_LOCK:
        inst = _MAKCU_INSTANCE
    if inst is not None and inst.is_connected:
        inst.release_all()
        inst.close()


def resolve_cli_makcu_config(
    cfg_obj: Any = None,
    port: Optional[str] = None,
    baudrate: Optional[int] = None,
    no_auto_baud: bool = False,
    line_ending: Optional[str] = None,
) -> MakcuConfig:
    """Resolve CLI MakcuConfig using config.ini values unless explicitly overridden."""
    if cfg_obj is None:
        try:
            from logic.config_watcher import cfg as runtime_cfg
            cfg_obj = runtime_cfg
        except Exception:
            cfg_obj = None
    base = makcu_config_from_cfg(cfg_obj) if cfg_obj is not None else MakcuConfig()
    if port is not None and str(port).strip():
        base.port = str(port).strip()
    if baudrate is not None and int(baudrate) > 0:
        base.baudrate = int(baudrate)
    if no_auto_baud:
        base.auto_baud = False
    if line_ending is not None and str(line_ending).strip():
        base.line_ending = str(line_ending).strip().lower()
    return base


def _cli_main() -> int:  # pragma: no cover - interactive hardware diagnostic CLI
    parser = argparse.ArgumentParser(description="MAKCU serial probe and G502 passthrough diagnostic tool.")
    parser.add_argument("--port", default=None, help="COM port (e.g. COM5) or 'auto' (defaults to config.ini)")
    parser.add_argument("--baudrate", type=int, default=None, help="Target baudrate: 4000000 or 115200 (defaults to config.ini)")
    parser.add_argument("--line-ending", default=None, help="Line ending: auto/crlf/cr/lf (defaults to config.ini)")
    parser.add_argument("--no-auto-baud", action="store_true", help="Disable automatic 115200 <-> 4000000 handshake")
    parser.add_argument("--test-move", action="store_true", help="Send a tiny 10px square relative test movement")
    args = parser.parse_args()

    print("=== Scanning serial ports ===")
    ranked = list_candidate_ports()
    if not ranked:
        print("No CH343 / MAKCU candidate serial ports found.")
    else:
        for score, info in ranked:
            print(
                f"  score={score:3d} port={info.device} desc={getattr(info, 'description', '')!r} "
                f"hwid={getattr(info, 'hwid', '')!r}"
            )

    cfg_cli = resolve_cli_makcu_config(
        port=args.port,
        baudrate=args.baudrate,
        no_auto_baud=args.no_auto_baud,
        line_ending=args.line_ending,
    )
    dev = MakcuMouse(config=cfg_cli, auto_connect=True)
    if not dev.is_connected:
        print("FAIL: Could not connect to MAKCU.")
        return 1

    print(
        f"OK: Connected port={dev.connected_port} baud={dev.active_baudrate} "
        f"version={dev.firmware_version or '(quiet firmware)'}"
    )
    if args.test_move:
        print("Sending tiny 10px closed square test (mouse returns to origin)...")
        for dx, dy in ((10, 0), (0, 10), (-10, 0), (0, -10)):
            dev.move(dx, dy)
            time.sleep(0.08)
        print("Done.")
    dev.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
