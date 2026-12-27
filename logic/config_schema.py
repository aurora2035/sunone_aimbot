"""Canonical configuration schema and value coercers (zero I/O side effects).

Both the live runtime (``logic.config_watcher``) and the Helper API
(``helper_api``) import from here so neither has to trigger ``config.ini``
disk reads at import time.
"""

from __future__ import annotations

from typing import Any


# (section, option, type, default)
OPTION_SPECS: list[tuple[str, str, str, Any]] = [
    ("Detection window", "detection_window_width", "int", 320),
    ("Detection window", "detection_window_height", "int", 320),
    ("Detection window", "circle_capture", "bool", True),

    ("Capture Methods", "capture_fps", "int", 60),
    ("Capture Methods", "bettercam_capture", "bool", False),
    ("Capture Methods", "bettercam_monitor_id", "int", 0),
    ("Capture Methods", "bettercam_gpu_id", "int", 0),
    ("Capture Methods", "obs_capture", "bool", False),
    ("Capture Methods", "obs_camera_id", "str", "0"),
    ("Capture Methods", "mss_capture", "bool", True),
    ("Capture Methods", "capture_publish_mode", "str", "latest"),
    ("Capture Methods", "bettercam_max_buffer_len", "int", 4),
    ("Capture Methods", "bettercam_acquire_timeout", "float", 0.02),

    ("Aim", "body_y_offset", "float", 0.1),
    ("Aim", "hideout_targets", "bool", False),
    ("Aim", "disable_headshot", "bool", False),
    ("Aim", "disable_prediction", "bool", False),
    ("Aim", "prediction_interval", "float", 2.0),
    ("Aim", "aim_mode", "str", "angular"),
    ("Aim", "aim_game_profile", "str", "auto"),
    ("Aim", "aim_yaw_per_count", "float", 0.022),
    ("Aim", "aim_horizontal_fov", "float", 106.26),
    ("Aim", "aim_vertical_fov", "float", 0.0),
    ("Aim", "aim_cs2_sensitivity", "float", 0.0),
    ("Aim", "aim_cs2_horizontal_fov", "float", 106.26),
    ("Aim", "aim_cs2_vertical_fov", "float", 0.0),
    ("Aim", "aim_cs2_aspect", "str", "auto"),
    ("Aim", "aim_cs2_vertical_scale", "float", 1.0),
    ("Aim", "aim_cs2_counts_scale", "float", 1.0),
    ("Aim", "aim_ow2_sensitivity", "float", 0.0),
    ("Aim", "aim_ow2_horizontal_fov", "float", 103.0),
    ("Aim", "aim_ow2_vertical_fov", "float", 0.0),
    ("Aim", "aim_ow2_vertical_scale", "float", 1.0),
    ("Aim", "aim_ow2_counts_scale", "float", 1.0),
    ("Aim", "aim_vertical_scale", "float", 1.0),
    ("Aim", "aim_counts_scale", "float", 1.0),
    ("Aim", "aim_smoothing", "float", 0.65),
    ("Aim", "aim_deadzone_counts", "float", 0.75),
    ("Aim", "aim_deadzone_deg", "float", 0.025),
    ("Aim", "aim_max_counts_per_frame", "float", 0.0),
    ("Aim", "aim_input_lag_ms", "float", 8.0),
    ("Aim", "aim_prediction_max_ms", "float", 100.0),
    ("Aim", "aim_prediction_max_offset_deg", "float", 8.0),
    ("Aim", "aim_velocity_smoothing_ms", "float", 35.0),
    ("Aim", "aim_max_target_speed", "float", 900.0),
    ("Aim", "aim_reset_gap_ms", "float", 120.0),
    ("Aim", "aim_prediction_scale", "float", 1.0),
    ("Aim", "aim_compensate_self_motion", "bool", True),
    ("Aim", "aim_tracker_required", "bool", False),
    ("Aim", "aim_track_max_gap_ms", "float", 150.0),
    ("Aim", "aim_head_hold_ms", "float", 180.0),
    ("Aim", "aim_lost_grace_ms", "float", 80.0),
    ("Aim", "aim_target_lock_mode", "str", "sticky"),
    ("Aim", "aim_switch_delay_ms", "float", 120.0),
    ("Aim", "aim_switch_max_radius", "float", 0.35),
    ("Aim", "aim_lock_strength", "float", 0.50),
    ("Aim", "aim_lock_strength_beep", "bool", True),
    ("Aim", "aim_always_lock_track", "bool", True),
    ("Aim", "aim_hold_release_ms", "float", 460.0),
    ("Aim", "aim_bone_mode", "str", "head_priority"),
    ("Aim", "aim_head_y_offset", "float", 0.06),
    ("Aim", "aim_head_fallback_y_offset", "float", 0.38),
    ("Aim", "aim_team_filter", "str", "auto"),
    ("Aim", "aim_ignore_ally_occluded", "bool", True),
    ("Aim", "aim_filter_viewmodel", "bool", True),
    ("Aim", "aim_humanize", "bool", False),
    ("Aim", "aim_reaction_delay_ms", "float", 0.0),
    ("Aim", "aim_humanize_jitter", "float", 0.15),
    ("Aim", "monitor_width", "int", 0),
    ("Aim", "monitor_height", "int", 0),
    ("Aim", "aim_visibility_mode", "str", "off"),
    ("Aim", "aim_visibility_iou", "float", 0.15),
    ("Aim", "aim_coast_ms", "float", 38.0),
    ("Aim", "aim_ads_key", "str", "None"),
    ("Aim", "aim_ads_scale", "float", 1.0),
    ("Aim", "aim_recoil_y_damp", "float", 0.0),
    ("Aim", "aim_auto_recoil", "bool", False),
    ("Aim", "aim_recoil_pitch_deg_s", "float", 7.5),
    ("Aim", "aim_recoil_yaw_deg_s", "float", 0.0),
    ("Aim", "aim_recoil_delay_ms", "float", 55.0),
    ("Aim", "aim_recoil_max_time_ms", "float", 2200.0),
    ("Aim", "aim_recoil_adaptive", "bool", True),
    ("Aim", "aim_distant_zoom", "bool", False),

    ("Hotkeys", "hotkey_targeting", "str", "None"),
    ("Hotkeys", "hotkey_lock_track", "str", "None"),
    ("Hotkeys", "hotkey_switch_target", "str", "None"),
    ("Hotkeys", "hotkey_lock_strength", "str", "F5"),
    ("Hotkeys", "hotkey_lock_strength_down", "str", "None"),
    ("Hotkeys", "hotkey_exit", "str", "F2"),
    ("Hotkeys", "hotkey_pause", "str", "F3"),
    ("Hotkeys", "hotkey_reload_config", "str", "F4"),

    ("Mouse", "mouse_dpi", "int", 800),
    ("Mouse", "mouse_sensitivity", "float", 1.0),
    ("Mouse", "mouse_fov_width", "int", 200),
    ("Mouse", "mouse_fov_height", "int", 200),
    ("Mouse", "mouse_min_speed_multiplier", "float", 0.1),
    ("Mouse", "mouse_max_speed_multiplier", "float", 1.0),
    ("Mouse", "mouse_lock_target", "bool", False),
    ("Mouse", "mouse_auto_aim", "bool", True),
    ("Mouse", "mouse_ghub", "bool", False),
    ("Mouse", "mouse_rzr", "bool", False),

    ("Shooting", "auto_shoot", "bool", False),
    ("Shooting", "triggerbot", "bool", False),
    ("Shooting", "force_click", "bool", False),
    ("Shooting", "bScope_multiplier", "float", 1.0),

    ("Arduino", "arduino_move", "bool", False),
    ("Arduino", "arduino_shoot", "bool", False),
    ("Arduino", "arduino_port", "str", "COM3"),
    ("Arduino", "arduino_baudrate", "int", 115200),
    ("Arduino", "arduino_16_bit_mouse", "bool", False),

    ("Makcu", "makcu_move", "bool", False),
    ("Makcu", "makcu_shoot", "bool", False),
    ("Makcu", "makcu_port", "str", "auto"),
    ("Makcu", "makcu_baudrate", "int", 4000000),
    ("Makcu", "makcu_auto_baud", "bool", True),
    ("Makcu", "makcu_line_ending", "str", "auto"),
    ("Makcu", "makcu_16_bit_mouse", "bool", True),
    ("Makcu", "makcu_human_curve", "bool", False),
    ("Makcu", "makcu_reconnect", "bool", True),

    ("AI", "AI_model_name", "str", "sunxds_0.8.0.pt"),
    ("AI", "ai_model_image_size", "int", 640),
    ("AI", "AI_conf", "float", 0.2),
    ("AI", "AI_device", "str", "0"),
    ("AI", "AI_enable_AMD", "bool", False),
    ("AI", "disable_tracker", "bool", False),

    ("overlay", "show_overlay", "bool", True),
    ("overlay", "overlay_show_borders", "bool", False),
    ("overlay", "overlay_show_boxes", "bool", True),
    ("overlay", "overlay_show_target_line", "bool", False),
    ("overlay", "overlay_show_target_prediction_line", "bool", False),
    ("overlay", "overlay_show_labels", "bool", True),
    ("overlay", "overlay_show_conf", "bool", False),

    ("Debug window", "show_window", "bool", False),
    ("Debug window", "show_detection_speed", "bool", False),
    ("Debug window", "show_window_fps", "bool", False),
    ("Debug window", "show_boxes", "bool", False),
    ("Debug window", "show_labels", "bool", False),
    ("Debug window", "show_conf", "bool", False),
    ("Debug window", "show_target_line", "bool", False),
    ("Debug window", "show_target_prediction_line", "bool", False),
    ("Debug window", "show_bScope_box", "bool", False),
    ("Debug window", "show_history_points", "bool", False),
    ("Debug window", "debug_window_always_on_top", "bool", False),
    ("Debug window", "spawn_window_pos_x", "int", 100),
    ("Debug window", "spawn_window_pos_y", "int", 100),
    ("Debug window", "debug_window_scale_percent", "int", 100),
    ("Debug window", "debug_window_screenshot_key", "str", "F12"),
    ("Debug window", "diag_lock_track_log", "bool", True),
]


def to_str(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def cast_value(kind: str, raw: Any) -> Any:
    if kind == "bool":
        return to_bool(raw)
    if kind == "int":
        return int(float(str(raw).strip()))
    if kind == "float":
        return float(str(raw).strip())
    return str(raw)
