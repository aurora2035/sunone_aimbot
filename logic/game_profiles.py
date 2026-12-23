"""Per-game calibration profiles and optional foreground game detection.

Different FPS titles convert the same mouse counts into very different view
rotations (yaw constants) and render different fields of view.  Using one
global sensitivity/FOV for every game is the main reason aim feels
inconsistent between Overwatch 2 and CS2.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import platform
from typing import Any, Optional


# Executable basename match is authoritative (avoids false positives on browser
# tabs or folders whose title mentions a game).
GAME_EXE_NAMES = {
    "cs2": ("cs2.exe",),
    "ow2": ("overwatch.exe",),
}

# Known non-game desktop, launcher, browser, chat, and utility processes where
# hotkey-free auto-aim must stay idle rather than dragging the desktop cursor.
NON_GAME_EXE_NAMES = frozenset({
    "battle.net.exe",
    "explorer.exe",
    "searchhost.exe",
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "applicationframehost.exe",
    "steam.exe",
    "steamwebhelper.exe",
    "epicgameslauncher.exe",
    "eadesktop.exe",
    "riotclientux.exe",
    "riotclientservices.exe",
    "discord.exe",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "opera.exe",
    "brave.exe",
    "qq.exe",
    "wechat.exe",
    "weixin.exe",
    "code.exe",
    "pycharm64.exe",
    "devenv.exe",
    "windowsterminal.exe",
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "conhost.exe",
    "taskmgr.exe",
    "lghub.exe",
    "lghub_system_tray.exe",
    "nvidia app.exe",
    "nvcontainer.exe",
})

# Window-title keywords used only when exe path cannot be queried (e.g., an
# elevated game process blocking OpenProcess).
GAME_TITLE_KEYWORDS = {
    "cs2": ("counter-strike 2", "counter-strike: 2", "counter-strike", "反恐精英"),
    "ow2": ("overwatch", "守望先锋"),
}

SUPPORTED_PROFILES = ("auto", "custom", "cs2", "ow2", "legacy")

ASPECT_RATIOS = {
    "auto": 0.0,
    "4:3": 4.0 / 3.0,
    "16:10": 16.0 / 10.0,
    "16:9": 16.0 / 9.0,
}


def _float(cfg: Any, name: str, fallback: float) -> float:
    try:
        value = float(getattr(cfg, name, fallback))
    except (TypeError, ValueError):
        return fallback
    return value if value == value and abs(value) != float("inf") else fallback


def _aspect_ratio(cfg: Any, name: str) -> float:
    raw = str(getattr(cfg, name, "auto")).strip().lower()
    if raw in ASPECT_RATIOS:
        return ASPECT_RATIOS[raw]
    if ":" in raw:
        try:
            w, h = raw.split(":", 1)
            ratio = float(w) / float(h)
            if ratio > 0.1:
                return ratio
        except (ValueError, ZeroDivisionError):
            pass
    return 0.0


def _window_title_and_exe() -> tuple[str, str]:
    if platform.system() != "Windows":
        return "", ""
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.SendMessageTimeoutW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPWSTR,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        user32.SendMessageTimeoutW.restype = ctypes.c_ssize_t
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return "", ""

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == os.getpid():
            # Never call synchronous window-message queries on our own process windows
            # (e.g. Visuals OpenCV thread blocked on queue.get() would AB-BA deadlock).
            return "", ""

        exe = ""
        if pid.value:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
            if handle:
                try:
                    size = wintypes.DWORD(1024)
                    path_buf = ctypes.create_unicode_buffer(1024)
                    if kernel32.QueryFullProcessImageNameW(handle, 0, path_buf, ctypes.byref(size)):
                        exe = path_buf.value or ""
                finally:
                    kernel32.CloseHandle(handle)

        # Only fetch window title when exe lookup failed (e.g. elevated process),
        # and always use SendMessageTimeoutW so a hung foreground window cannot stall main loop.
        title = ""
        if not exe:
            WM_GETTEXT = 0x000D
            SMTO_ABORTIFHUNG = 0x0002
            title_buf = ctypes.create_unicode_buffer(256)
            copied = ctypes.c_size_t(0)
            ok = user32.SendMessageTimeoutW(
                hwnd,
                WM_GETTEXT,
                256,
                title_buf,
                SMTO_ABORTIFHUNG,
                40,
                ctypes.byref(copied),
            )
            if ok:
                title = title_buf.value or ""
        return title, exe
    except Exception:
        return "", ""


def match_game_from_window(title: str, exe: str) -> Optional[str]:
    """Identify ``"cs2"`` / ``"ow2"`` from a window title and executable path."""
    exe_base = os.path.basename(exe.strip()).lower() if exe else ""
    if exe_base:
        for game, names in GAME_EXE_NAMES.items():
            if exe_base in names:
                return game
        # Exe path succeeded and is a known non-game process (e.g. browser/IDE):
        # do not misclassify from a webpage or folder title.
        return None

    title_lower = (title or "").strip().lower()
    if not title_lower:
        return None
    for game, keywords in GAME_TITLE_KEYWORDS.items():
        if any(kw in title_lower for kw in keywords):
            return game
    return None


def detect_foreground_game_state() -> tuple[Optional[str], bool]:
    """Return ``(game_id, is_own_window)`` for the current foreground window."""
    if platform.system() == "Windows":
        try:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            hwnd = user32.GetForegroundWindow()
            if hwnd:
                pid = wintypes.DWORD(0)
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value == os.getpid():
                    return None, True
        except Exception:
            pass
    title, exe = _window_title_and_exe()
    return match_game_from_window(title, exe), False


def is_non_game_window(title: str, exe: str) -> bool:
    """Return True if the foreground window clearly belongs to a launcher/shell/browser."""
    exe_base = os.path.basename(exe.strip()).lower() if exe else ""
    if exe_base and exe_base in NON_GAME_EXE_NAMES:
        return True
    title_lower = (title or "").strip().lower()
    if not exe_base and title_lower in {"program manager", "task switching", "战网", "battle.net"}:
        return True
    return False


def is_foreground_non_game() -> bool:
    """Return True when the active foreground window is a known non-game desktop app."""
    if platform.system() != "Windows":
        return False
    title, exe = _window_title_and_exe()
    return is_non_game_window(title, exe)


def detect_foreground_game() -> Optional[str]:
    """Return ``"cs2"`` / ``"ow2"`` when the foreground window matches."""
    game, _ = detect_foreground_game_state()
    return game


def resolve_profile(cfg: Any, detected_game: Optional[str] = None) -> str:
    """Return the effective profile name (never ``"auto"``)."""
    configured = str(getattr(cfg, "aim_game_profile", "auto")).strip().lower()
    if configured not in SUPPORTED_PROFILES:
        configured = "auto"
    if configured == "auto":
        return detected_game if detected_game in ("cs2", "ow2") else "custom"
    return configured


def resolve_team_filter(cfg: Any, detected_game: Optional[str] = None) -> str:
    """Return the concrete team color filter mode for the active game."""
    from logic.team_filter import resolve_team_filter_mode

    profile = resolve_profile(cfg, detected_game)
    return resolve_team_filter_mode(
        str(getattr(cfg, "aim_team_filter", "auto")),
        profile if profile in ("cs2", "ow2") else detected_game,
    )


def profile_overrides(cfg: Any, profile: str) -> dict[str, float]:
    """Per-game overrides; a sensitivity of 0 means "use mouse_sensitivity"."""
    if profile == "cs2":
        sensitivity = _float(cfg, "aim_cs2_sensitivity", 0.0)
        aspect = _aspect_ratio(cfg, "aim_cs2_aspect")
        default_hfov = 90.0 if abs(aspect - 4.0 / 3.0) < 1e-3 else 106.26
        hfov = _float(cfg, "aim_cs2_horizontal_fov", default_hfov)
        # If user kept 16:9 default 106.26 while switching aspect to 4:3 stretched,
        # convert 106.26 -> 90.0 automatically unless user specified a custom FOV.
        if abs(aspect - 4.0 / 3.0) < 1e-3 and abs(hfov - 106.26) < 0.05:
            hfov = 90.0
        return {
            "sensitivity": sensitivity if sensitivity > 0.0 else _float(cfg, "mouse_sensitivity", 1.0),
            "horizontal_fov": hfov,
            "vertical_fov": _float(cfg, "aim_cs2_vertical_fov", 0.0),
            "aspect_ratio": aspect,
            "vertical_scale": _float(cfg, "aim_cs2_vertical_scale", 1.0),
            "counts_scale": _float(cfg, "aim_cs2_counts_scale", 1.0),
            "yaw": 0.022,
        }
    if profile == "ow2":
        sensitivity = _float(cfg, "aim_ow2_sensitivity", 0.0)
        return {
            "sensitivity": sensitivity if sensitivity > 0.0 else _float(cfg, "mouse_sensitivity", 1.0),
            "horizontal_fov": _float(cfg, "aim_ow2_horizontal_fov", 103.0),
            "vertical_fov": _float(cfg, "aim_ow2_vertical_fov", 0.0),
            "aspect_ratio": 0.0,
            "vertical_scale": _float(cfg, "aim_ow2_vertical_scale", 1.0),
            "counts_scale": _float(cfg, "aim_ow2_counts_scale", 1.0),
            "yaw": 0.0066,
        }
    if profile == "legacy":
        return {
            "sensitivity": _float(cfg, "mouse_sensitivity", 1.0),
            "horizontal_fov": _float(cfg, "aim_horizontal_fov", 106.26),
            "vertical_fov": _float(cfg, "aim_vertical_fov", 0.0),
            "aspect_ratio": 0.0,
            "vertical_scale": _float(cfg, "aim_vertical_scale", 1.0),
            "counts_scale": _float(cfg, "aim_counts_scale", 1.0),
            "yaw": 0.022,
        }
    # custom
    return {
        "sensitivity": _float(cfg, "mouse_sensitivity", 1.0),
        "horizontal_fov": _float(cfg, "aim_horizontal_fov", 106.26),
        "vertical_fov": _float(cfg, "aim_vertical_fov", 0.0),
        "aspect_ratio": 0.0,
        "vertical_scale": _float(cfg, "aim_vertical_scale", 1.0),
        "counts_scale": _float(cfg, "aim_counts_scale", 1.0),
        "yaw": _float(cfg, "aim_yaw_per_count", 0.022),
    }
