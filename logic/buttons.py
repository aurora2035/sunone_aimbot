class Buttons:
    KEY_CODES = {
        'None': 0,
        'LeftMouseButton': 1,
        'RightMouseButton': 2,
        'ControlBreak': 3,
        'MiddleMouseButton': 4,
        'X1MouseButton': 5,
        'X2MouseButton': 6,
        'Backspace': 8,
        'Tab': 9,
        'Clear': 12,
        'Enter': 13,
        'Shift': 16,
        'Control': 17,
        'Alt': 18,
        'Pause': 19,
        'CapsLock': 20,
        'Escape': 27,
        'Space': 32,
        'PageUp': 33,
        'PageDown': 34,
        'End': 35,
        'Home': 36,
        'LeftArrow': 37,
        'UpArrow': 38,
        'RightArrow': 39,
        'DownArrow': 40,
        'Select': 41,
        'Print': 42,
        'Execute': 43,
        'PrintScreen': 44,
        'Ins': 45,
        'Delete': 46,
        'Help': 47,
        'Key0': 48,
        'Key1': 49,
        'Key2': 50,
        'Key3': 51,
        'Key4': 52,
        'Key5': 53,
        'Key6': 54,
        'Key7': 55,
        'Key8': 56,
        'Key9': 57,
        'A': 65,
        'B': 66,
        'C': 67,
        'D': 68,
        'E': 69,
        'F': 70,
        'G': 71,
        'H': 72,
        'I': 73,
        'J': 74,
        'K': 75,
        'L': 76,
        'M': 77,
        'N': 78,
        'O': 79,
        'P': 80,
        'Q': 81,
        'R': 82,
        'S': 83,
        'T': 84,
        'U': 85,
        'V': 86,
        'W': 87,
        'X': 88,
        'Y': 89,
        'Z': 90,
        'LeftWindowsKey': 91,
        'RightWindowsKey': 92,
        'Application': 93,
        'Sleep': 95,
        'NumpadKey0': 96,
        'NumpadKey1': 97,
        'NumpadKey2': 98,
        'NumpadKey3': 99,
        'NumpadKey4': 100,
        'NumpadKey5': 101,
        'NumpadKey6': 102,
        'NumpadKey7': 103,
        'NumpadKey8': 104,
        'NumpadKey9': 105,
        'Multiply': 106,
        'Add': 107,
        'Separator': 108,
        'Subtract': 109,
        'Decimal': 110,
        'Divide': 111,
        'F1': 112,
        'F2': 113,
        'F3': 114,
        'F4': 115,
        'F5': 116,
        'F6': 117,
        'F7': 118,
        'F8': 119,
        'F9': 120,
        'F10': 121,
        'F11': 122,
        'F12': 123,
        'F13': 124,
        'F14': 125,
        'F15': 126,
        'F16': 127,
        'F17': 128,
        'F18': 129,
        'F19': 130,
        'F20': 131,
        'F21': 132,
        'F22': 133,
        'F23': 134,
        'F24': 135,
        'NumLock': 144,
        'ScrollLock': 145,
        'LeftShift': 160,
        'RightShift': 161,
        'LeftControl': 162,
        'RightControl': 163,
        'LeftAlt': 164,
        'RightAlt': 165,
        'BrowserBack': 166,
        'BrowserForward': 167,
        'BrowserRefresh': 168,
        'BrowserStop': 169,
        'BrowserSearch': 170,
        'BrowserFavorites': 171,
        'BrowserHome': 172,
        'VolumeMute': 173,
        'VolumeDown': 174,
        'VolumeUp': 175,
        'NextTrack': 176,
        'PreviousTrack': 177,
        'StopMedia': 178,
        'PlayMedia': 179,
        'StartMailKey': 180,
        'SelectMedia': 181,
        'StartApplication1': 182,
        'StartApplication2': 183,
        'Semicolon': 186,
        'Equal': 187,
        'Comma': 188,
        'Minus': 189,
        'Period': 190,
        'Slash': 191,
        'Backtick': 192,
        'LeftBracket': 219,
        'Backslash': 220,
        'RightBracket': 221,
        'Quote': 222,
    }

    KEY_LABELS_ZH = {
        'LeftMouseButton': '鼠标左键 (LMB)',
        'RightMouseButton': '鼠标右键 (RMB)',
        'MiddleMouseButton': '鼠标中键 / 滚轮按下 (MMB)',
        'X1MouseButton': '鼠标后侧键 / G4 (MB4)',
        'X2MouseButton': '鼠标前侧键 / G5 (MB5)',
        'CapsLock': '大写锁定键 (CapsLock)',
        'LeftShift': '左 Shift',
        'RightShift': '右 Shift',
        'LeftControl': '左 Ctrl',
        'RightControl': '右 Ctrl',
        'LeftAlt': '左 Alt',
        'RightAlt': '右 Alt',
        'Space': '空格键',
        'Tab': 'Tab 键',
    }

    # Prefer specific left/right modifier names and named keys over generic 16/17/18/0.
    _GENERIC_MODIFIERS = frozenset({16, 17, 18})

    @classmethod
    def get_key_code(cls, key_name):
        name = str(key_name or '').strip()
        if not name:
            return None
        code = cls.KEY_CODES.get(name)
        if code is not None:
            return code
        upper = name.upper()
        if upper.startswith('VK_0X') or upper.startswith('VK_'):
            raw = upper[3:]
            try:
                val = int(raw, 16) if raw.startswith('0X') else int(raw, 10)
                if 1 <= val <= 254:
                    return val
            except ValueError:
                return None
        return None

    @classmethod
    def name_from_vk(cls, vk_code: int) -> str:
        vk = int(vk_code)
        for name, code in cls.KEY_CODES.items():
            if code == vk and name != 'None':
                return name
        return f'VK_0x{vk:02X}'

    @classmethod
    def describe(cls, key_name: str) -> str:
        name = str(key_name or '').strip()
        if not name or name.lower() == 'none':
            return '未绑定 (None)'
        zh = cls.KEY_LABELS_ZH.get(name)
        vk = cls.get_key_code(name)
        if zh and vk is not None:
            return f'{name} [{zh}, VK=0x{vk:02X}]'
        if vk is not None:
            return f'{name} [VK=0x{vk:02X}]'
        return name