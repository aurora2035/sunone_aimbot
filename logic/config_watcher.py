import configparser
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Union
import random

from logic.config_schema import OPTION_SPECS, cast_value, to_bool, to_str
from logic.logger import logger

StrPath = Union[str, Path]


class Config:
    CONFIG_PATH: Path
    WINDOW_NAMES_PATH: Path
    OPTION_SPECS = OPTION_SPECS

    def __init__(self, path: StrPath = "config.ini", window_names_path: StrPath = "window_names.txt"):
        self.CONFIG_PATH = Path(path)
        self.WINDOW_NAMES_PATH = Path(window_names_path)

        self.config = configparser.ConfigParser()
        self._dirty: bool = False
        self._last_mtime_ns: int = 0

        self.DEFAULTS: Dict[str, Dict[str, str]] = {}
        for section, option, _kind, default in self.OPTION_SPECS:
            self.DEFAULTS.setdefault(section, {})[option] = self._to_str(default)

        self.window_name: str = self._get_random_window_name()
        self.read(verbose=False)

    # ------------------------------------------------------------------ load
    def read(self, verbose: bool = False) -> None:
        """Load from disk, ensure defaults, expose typed attributes."""
        self._dirty = False
        parser = configparser.ConfigParser()

        if not self.CONFIG_PATH.exists():
            logger.warning("[Config] config.ini not found. Creating with defaults.")
            self._init_with_defaults()
            self._save()

        try:
            with self.CONFIG_PATH.open("r", encoding="utf-8") as f:
                parser.read_file(f)
        except Exception as e:
            logger.error(f"[Config] Failed to read config.ini: {e}. Re-initializing with defaults.")
            parser = configparser.ConfigParser()
            for section, kv in self.DEFAULTS.items():
                parser[section] = dict(kv)
            self._dirty = True

        # Keep the previous good configuration if the file is mid-write/empty.
        if not parser.sections():
            logger.warning("[Config] config.ini is empty; keeping previous settings.")
            return

        self.config = parser
        self._ensure_defaults_present()
        self._bind_attributes()

        if self._dirty:
            self._save()
            self._dirty = False

        if verbose:
            logger.info("[Config] Config loaded")

        self._last_mtime_ns = self._get_mtime_ns()

    def Read(self, verbose: bool = False) -> None:
        self.read(verbose=verbose)

    def _init_with_defaults(self) -> None:
        self.config.clear()
        for section, kv in self.DEFAULTS.items():
            self.config[section] = dict(kv)
        self._dirty = True

    def _ensure_defaults_present(self) -> None:
        for section, options in self.DEFAULTS.items():
            if not self.config.has_section(section):
                self.config.add_section(section)
                self._dirty = True
            for opt, val in options.items():
                if not self.config.has_option(section, opt):
                    self.config.set(section, opt, val)
                    self._dirty = True

    def _save(self) -> None:
        try:
            if self.CONFIG_PATH.exists():
                bak = self.CONFIG_PATH.with_suffix(self.CONFIG_PATH.suffix + ".bak")
                if not bak.exists():
                    bak.write_bytes(self.CONFIG_PATH.read_bytes())
            fd, tmp_name = tempfile.mkstemp(
                prefix=self.CONFIG_PATH.name + ".",
                suffix=".tmp",
                dir=str(self.CONFIG_PATH.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    self.config.write(f)
                os.replace(tmp_name, self.CONFIG_PATH)
            finally:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            self._last_mtime_ns = self._get_mtime_ns()
            logger.info("[Config] Saved config.ini")
        except Exception as e:
            logger.error(f"[Config] Failed to save config.ini: {e}")

    def _get_mtime_ns(self) -> int:
        try:
            return self.CONFIG_PATH.stat().st_mtime_ns
        except OSError:
            return 0

    def reload_if_changed(self, verbose: bool = False) -> bool:
        current_mtime_ns = self._get_mtime_ns()
        if current_mtime_ns == 0 or current_mtime_ns == self._last_mtime_ns:
            return False
        self.read(verbose=verbose)
        return True

    # ----------------------------------------------------------------- parse
    @staticmethod
    def _to_str(value: Any) -> str:
        return to_str(value)

    @staticmethod
    def _to_bool(v: Any) -> bool:
        return to_bool(v)

    @classmethod
    def cast(cls, kind: str, raw: Any) -> Any:
        return cast_value(kind, raw)

    def _ensure_and_get(self, section, option, fallback, caster, kind=None):
        if not self.config.has_section(section):
            self.config.add_section(section)
            self._dirty = True
        if not self.config.has_option(section, option):
            self.config.set(section, option, self._to_str(fallback))
            self._dirty = True
        raw = self.config.get(section, option, fallback=self._to_str(fallback))
        try:
            return caster(raw)
        except Exception:
            logger.warning(f"[Config] Invalid value for [{section}] {option!r}={raw!r}; resetting to default.")
            self.config.set(section, option, self._to_str(fallback))
            self._dirty = True
            return caster(self._to_str(fallback))

    def _bind_attributes(self) -> None:
        aliases = {
            "detection_window_width": "detection_window_width",
            "detection_window_height": "detection_window_height",
            "circle_capture": "circle_capture",
            "capture_fps": "capture_fps",
            "bettercam_capture": "Bettercam_capture",
            "bettercam_monitor_id": "bettercam_monitor_id",
            "bettercam_gpu_id": "bettercam_gpu_id",
            "obs_capture": "Obs_capture",
            "obs_camera_id": "Obs_camera_id",
            "mss_capture": "mss_capture",
            "AI_model_name": "AI_model_name",
            "ai_model_image_size": "ai_model_image_size",
            "AI_conf": "AI_conf",
            "AI_device": "AI_device",
            "AI_enable_AMD": "AI_enable_AMD",
            "disable_tracker": "disable_tracker",
            "bScope_multiplier": "bScope_multiplier",
        }
        casters = {
            "bool": self._to_bool,
            "int": lambda v: int(float(str(v).strip())),
            "float": lambda v: float(str(v).strip()),
            "str": str,
        }
        for section, option, kind, default in self.OPTION_SPECS:
            value = self._ensure_and_get(section, option, default, casters[kind], kind)
            setattr(self, aliases.get(option, option), value)

        self.hotkey_targeting_list = [
            t.strip()
            for t in str(self.hotkey_targeting).split(",")
            if t.strip() and t.strip().lower() != "none"
        ]
        self.hotkey_lock_track_list = [
            t.strip()
            for t in str(getattr(self, "hotkey_lock_track", "None")).split(",")
            if t.strip() and t.strip().lower() != "none"
        ]
        self.hotkey_switch_target_list = [
            t.strip()
            for t in str(getattr(self, "hotkey_switch_target", "None")).split(",")
            if t.strip() and t.strip().lower() != "none"
        ]
        self.hotkey_lock_strength_list = [
            t.strip()
            for t in str(getattr(self, "hotkey_lock_strength", "F5")).split(",")
            if t.strip() and t.strip().lower() != "none"
        ]
        self.hotkey_lock_strength_down_list = [
            t.strip()
            for t in str(getattr(self, "hotkey_lock_strength_down", "None")).split(",")
            if t.strip() and t.strip().lower() != "none"
        ]
        self.debug_window_name = self.window_name

        # Normalise enum-like options.
        self.aim_mode = str(self.aim_mode).strip().lower()
        if self.aim_mode not in {"angular", "legacy"}:
            logger.warning(f"[Config] Unknown aim_mode {self.aim_mode!r}; using 'angular'.")
            self.aim_mode = "angular"
        self.aim_game_profile = str(self.aim_game_profile).strip().lower()
        if self.aim_game_profile not in {"auto", "custom", "cs2", "ow2", "legacy"}:
            logger.warning(f"[Config] Unknown aim_game_profile {self.aim_game_profile!r}; using 'auto'.")
            self.aim_game_profile = "auto"
        self.aim_cs2_aspect = str(getattr(self, "aim_cs2_aspect", "auto")).strip().lower()
        if self.aim_cs2_aspect not in {"auto", "4:3", "16:10", "16:9"}:
            self.aim_cs2_aspect = "auto"
        self.aim_visibility_mode = str(self.aim_visibility_mode).strip().lower()
        if self.aim_visibility_mode not in {"off", "soft", "drop"}:
            self.aim_visibility_mode = "off"
        self.aim_target_lock_mode = str(getattr(self, "aim_target_lock_mode", "sticky")).strip().lower()
        if self.aim_target_lock_mode not in {"sticky", "hard", "nearest"}:
            self.aim_target_lock_mode = "sticky"
        self.aim_bone_mode = str(getattr(self, "aim_bone_mode", "head_priority")).strip().lower()
        if self.aim_bone_mode not in {"head_priority", "head_only", "upper_body"}:
            self.aim_bone_mode = "head_priority"
        self.aim_team_filter = str(getattr(self, "aim_team_filter", "auto")).strip().lower()
        if self.aim_team_filter not in {"auto", "off", "generic_ally", "ow2_enemy_red", "ow2_enemy_purple", "ow2_enemy_yellow", "cs2_ally_overhead"}:
            self.aim_team_filter = "auto"
        self.capture_publish_mode = str(self.capture_publish_mode).strip().lower()
        if self.capture_publish_mode not in {"latest", "queue"}:
            self.capture_publish_mode = "latest"
        self.makcu_line_ending = str(getattr(self, "makcu_line_ending", "auto")).strip().lower()
        if self.makcu_line_ending not in {"auto", "crlf", "cr", "lf"}:
            self.makcu_line_ending = "auto"
        try:
            self.aim_lock_strength = max(0.10, min(1.00, float(getattr(self, "aim_lock_strength", 0.50))))
        except (TypeError, ValueError):
            self.aim_lock_strength = 0.50
        if int(getattr(self, "makcu_baudrate", 4000000)) <= 0:
            self.makcu_baudrate = 4000000

    def set_lock_strength_value(self, value: float, persist: bool = False) -> float:
        try:
            clamped = max(0.10, min(1.00, round(float(value), 2)))
        except (TypeError, ValueError):
            clamped = 0.50
        self.aim_lock_strength = clamped
        if not self.config.has_section("Aim"):
            self.config.add_section("Aim")
        self.config.set("Aim", "aim_lock_strength", f"{clamped:.2f}")
        if persist:
            self._save()
        return clamped

    def _get_random_window_name(self) -> str:
        try:
            if self.WINDOW_NAMES_PATH.exists():
                lines = self.WINDOW_NAMES_PATH.read_text(encoding="utf-8").splitlines()
                return random.choice([ln for ln in lines if ln.strip()]) if lines else "Calculator"
            logger.warning("window_names.txt not found. Using default window name.")
            return "Calculator"
        except Exception as e:
            logger.error(f"[Config] Failed to read window_names.txt: {e}. Using default.")
            return "Calculator"


cfg = Config()
