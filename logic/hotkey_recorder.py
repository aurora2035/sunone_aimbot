"""Interactive keyboard & mouse-button hotkey recorder (Windows VK + Linux fallback).

Designed for mice with side buttons (e.g. Logitech G502 MB4/MB5 or G-HUB/onboard
remapped keys) so the user never has to guess button names before binding.
"""

from __future__ import annotations

import argparse
import configparser
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Callable, Iterable, Optional

from logic.buttons import Buttons
from logic.config_watcher import Config


VALID_SLOTS: dict[str, tuple[str, str, str]] = {
    "1": ("hotkey_lock_track", "按住单目标锁敌触发键 [推荐绑定鼠标侧键]", "Hotkeys"),
    "2": ("hotkey_switch_target", "切换锁定下一个敌人键 (默认锁定下推荐绑鼠标前进侧键)", "Hotkeys"),
    "3": ("hotkey_targeting", "按住常规自瞄触发键", "Hotkeys"),
    "4": ("hotkey_lock_strength", "锁敌强度切换/升高键 (默认 F5)", "Hotkeys"),
    "5": ("hotkey_lock_strength_down", "锁敌强度降低键 (可选)", "Hotkeys"),
    "6": ("hotkey_pause", "暂停/恢复开关键 (按一次切换, 默认 F3)", "Hotkeys"),
    "7": ("hotkey_exit", "退出程序热键 (默认 F2)", "Hotkeys"),
}

_SLOT_BY_FIELD: dict[str, str] = {field: slot for slot, (field, _desc, _sec) in VALID_SLOTS.items()}
_IGNORED_VK_ALWAYS = frozenset({0xFF})
_CANCEL_VKS = frozenset({0x1B})  # Escape


def _default_win32_key_state(vk: int) -> bool:
    import ctypes

    user32 = ctypes.windll.user32
    return bool(user32.GetAsyncKeyState(int(vk)) & 0x8000)


def _poll_candidate_vks() -> list[int]:
    """Ordered list of Windows VK codes: mouse buttons first, then specific keys."""
    vks: list[int] = [
        0x05,  # VK_XBUTTON1 (rear side button / MB4)
        0x06,  # VK_XBUTTON2 (forward side button / MB5)
        0x04,  # VK_MBUTTON
        0x02,  # VK_RBUTTON
        0x01,  # VK_LBUTTON
    ]
    seen = set(vks)
    # Named keys excluding generic Shift(16)/Control(17)/Alt(18) so L/R win cleanly.
    for name, code in Buttons.KEY_CODES.items():
        if code <= 0 or code in Buttons._GENERIC_MODIFIERS or code in seen:
            continue
        vks.append(code)
        seen.add(code)
    for vk in range(0x07, 0xFF):
        if vk in seen or vk in Buttons._GENERIC_MODIFIERS:
            continue
        vks.append(vk)
        seen.add(vk)
    return vks


def record_hotkey_once(
    timeout_s: float = 15.0,
    poll_interval_s: float = 0.01,
    key_state_fn: Optional[Callable[[int], bool]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    ignore_vks: Iterable[int] = (),
    hold_lmb_ms: float = 350.0,
) -> Optional[str]:
    """Wait for a clean press-edge of any keyboard key or mouse button.

    * Ignores keys already held when recording starts (e.g. ``Enter`` or a
      terminal-focus click).
    * Requires ``LeftMouseButton`` (VK=1) to be held >= ``hold_lmb_ms`` if
      chosen intentionally so stray window clicks are never bound by mistake.
    * Pressing ``Escape`` (VK=27) cancels cleanly and returns ``None``.
    """
    if key_state_fn is None:
        if os.name != "nt":
            raise RuntimeError("Hotkey recorder requires Windows GetAsyncKeyState or a custom key_state_fn.")
        key_state_fn = _default_win32_key_state

    ignored = set(int(v) for v in ignore_vks) | _IGNORED_VK_ALWAYS
    candidate_vks = [vk for vk in _poll_candidate_vks() if vk not in ignored]

    # Wait briefly for Enter/Click residue from starting the prompt to release cleanly.
    release_deadline = clock_fn() + 1.5
    baseline_down: set[int] = set()
    clean_polls = 0
    while clock_fn() < release_deadline:
        currently_down = {vk for vk in candidate_vks if key_state_fn(vk)}
        if not ({0x01, 0x0D} & currently_down):
            clean_polls += 1
            if clean_polls >= 2:
                baseline_down = currently_down
                break
        else:
            clean_polls = 0
        sleep_fn(poll_interval_s)
    else:
        baseline_down = {vk for vk in candidate_vks if key_state_fn(vk)}

    prev_down = set(baseline_down)
    lmb_pressed_at: Optional[float] = None
    deadline = clock_fn() + max(1.0, float(timeout_s))

    while clock_fn() < deadline:
        now = clock_fn()
        down_now: set[int] = set()
        for vk in candidate_vks:
            if key_state_fn(vk):
                down_now.add(vk)

        # Keep track of anything held since start until it releases once.
        baseline_down &= down_now

        newly_pressed = [vk for vk in candidate_vks if (vk in down_now and vk not in prev_down and vk not in baseline_down)]
        for vk in newly_pressed:
            if vk in _CANCEL_VKS:
                return None
            if vk == 0x01:
                lmb_pressed_at = now
                continue
            return Buttons.name_from_vk(vk)

        if 0x01 in down_now and 0x01 not in baseline_down:
            if lmb_pressed_at is None:
                lmb_pressed_at = now
            elif (now - lmb_pressed_at) * 1000.0 >= hold_lmb_ms:
                return Buttons.name_from_vk(0x01)
        else:
            lmb_pressed_at = None

        prev_down = down_now
        sleep_fn(poll_interval_s)

    return None


def save_hotkey_to_config(
    field_name: str,
    key_value: str,
    config_path: str | Path = "config.ini",
    disable_auto_aim: bool = False,
) -> Path:
    """Atomically write ``field_name`` (and optional ``mouse_auto_aim = False``) to ``config.ini``."""
    if field_name not in _SLOT_BY_FIELD:
        raise ValueError(f"Unsupported hotkey field: {field_name}")

    path = Path(config_path)
    parser = configparser.ConfigParser()
    if path.exists():
        parser.read(path, encoding="utf-8")

    slot_key = _SLOT_BY_FIELD[field_name]
    section = VALID_SLOTS[slot_key][2]
    if not parser.has_section(section):
        parser.add_section(section)
    cleaned = str(key_value or "None").strip() or "None"
    parser.set(section, field_name, cleaned)

    if disable_auto_aim:
        if not parser.has_section("Mouse"):
            parser.add_section("Mouse")
        parser.set("Mouse", "mouse_auto_aim", "False")

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            parser.write(fp)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def _print_banner(cfg_path: Path) -> None:
    cfg_obj = Config(path=cfg_path, window_names_path=cfg_path.parent / "window_names.txt")
    print("============================================================================")
    print("  Sunone Aimbot - 鼠标侧键 / 键盘热键交互录制工具")
    print("============================================================================")
    print(f"  配置文件: {cfg_path.resolve()}")
    print(f"  mouse_auto_aim       = {cfg_obj.mouse_auto_aim} (True = 默认开启锁敌 / False = 按住热键触发)")
    print(f"  hotkey_switch_target = {Buttons.describe(str(getattr(cfg_obj, 'hotkey_switch_target', 'None')))}")
    print(f"  hotkey_lock_track    = {Buttons.describe(str(getattr(cfg_obj, 'hotkey_lock_track', 'None')))}")
    print(f"  hotkey_targeting     = {Buttons.describe(str(getattr(cfg_obj, 'hotkey_targeting', 'None')))}")
    print(f"  hotkey_lock_strength = {Buttons.describe(str(getattr(cfg_obj, 'hotkey_lock_strength', 'F5')))}")
    print("----------------------------------------------------------------------------")
    print("  可录制的绑定槽位:")
    for idx, (field, desc, _sec) in VALID_SLOTS.items():
        print(f"    [{idx}] {field:26s} -> {desc}")
    print("    [0] 恢复纯按键模式 (mouse_auto_aim=False) 并退出")
    print("============================================================================")


def _cli_main() -> int:  # pragma: no cover - interactive terminal recorder
    parser = argparse.ArgumentParser(description="Interactive hotkey & mouse side-button recorder.")
    parser.add_argument("--config", default="config.ini", help="Path to config.ini")
    parser.add_argument("--slot", default="", help="Slot number (1-6) or field name")
    parser.add_argument("--timeout", type=float, default=15.0, help="Capture timeout in seconds")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    _print_banner(cfg_path)

    raw_choice = args.slot.strip()
    if not raw_choice:
        raw_choice = input("请选择要录制的编号 [直接回车默认选 1 - 鼠标侧键按住锁敌]: ").strip() or "1"

    if raw_choice == "0":
        save_hotkey_to_config("hotkey_lock_track", _read_current(cfg_path, "hotkey_lock_track", "X1MouseButton"), cfg_path, disable_auto_aim=True)
        print("[OK] 已确认 mouse_auto_aim = False。")
        return 0

    if raw_choice in VALID_SLOTS:
        field_name, field_desc, _ = VALID_SLOTS[raw_choice]
    elif raw_choice in _SLOT_BY_FIELD:
        field_name = raw_choice
        field_desc = VALID_SLOTS[_SLOT_BY_FIELD[field_name]][1]
    else:
        print(f"[ERROR] 无效选项: {raw_choice}")
        return 1

    print(f"\n准备录制: {field_name} ({field_desc})")
    while True:
        print("\n>>> 请现在【按一下】你要绑定的鼠标侧键 / 键盘键（长按左键0.4秒可选左键，按 Esc 取消）...")
        captured = record_hotkey_once(timeout_s=args.timeout)
        if captured is None:
            print("[CANCEL] 超时或已按 Esc 取消，未修改配置。")
            return 1

        print(f"[CAPTURED] 捕获到按键: {Buttons.describe(captured)}")
        if captured.startswith("VK_0x"):
            print("  提示: 这是自定义硬件/宏虚拟键码，运行时同样有效。")
        print("  注意: 若你刚才按G502的瞄准/狙击键完全没反应，请先插回电脑打开一次 G HUB -> 开启板载内存，")
        print("        把该按键设为「后退/前进 (MB4/MB5)」或某个键盘键后再试。")

        confirm = input("确认保存为当前触发键？[直接回车=保存 / R=重录 / Q=取消]: ").strip().lower()
        if confirm == "r":
            continue
        if confirm == "q":
            print("[CANCEL] 已放弃本次修改。")
            return 1

        turn_off_auto = False
        if field_name in {"hotkey_lock_track", "hotkey_targeting"}:
            turn_off_auto = True
        save_hotkey_to_config(field_name, captured, config_path=cfg_path, disable_auto_aim=turn_off_auto)
        print(f"\n[SAVED] 已写入 {cfg_path}:")
        print(f"        {field_name} = {captured}")
        if turn_off_auto:
            print("        mouse_auto_aim = False (仅在按住该按键时锁敌；松开立即释放)")
        print("\n现在可以直接运行 run_logitech.bat 或 run_makcu.bat（若程序已在运行，0.25秒内会自动热加载生效）！")
        return 0


def _read_current(cfg_path: Path, field_name: str, fallback: str) -> str:
    if not cfg_path.exists():
        return fallback
    p = configparser.ConfigParser()
    p.read(cfg_path, encoding="utf-8")
    sec = VALID_SLOTS[_SLOT_BY_FIELD[field_name]][2]
    return p.get(sec, field_name, fallback=fallback)


if __name__ == "__main__":
    raise SystemExit(_cli_main())
