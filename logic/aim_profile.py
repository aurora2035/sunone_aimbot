"""Game calibration profiles and translation to controller parameters.

Angular mode: mouse counts are derived from the game's published yaw
constant and the full-screen field of view.  CS2/OW2 defaults are reference
values only; the actual in-game values must be selected in ``config.ini``.
"""

from __future__ import annotations

import math
from typing import Mapping, Optional

from logic.aim_engine import AimParameters, normalize_lock_strength
from logic.game_profiles import profile_overrides, resolve_profile


_YAW_PER_COUNT = {
    "legacy": 0.022,
    "cs2": 0.022,
    "ow2": 0.0066,
}


def _num(mapping: Mapping, key: str, fallback: float) -> float:
    try:
        value = float(mapping.get(key, fallback))
    except (TypeError, ValueError):
        return fallback
    return value if value == value and abs(value) != float("inf") else fallback


def _enabled(mapping: Mapping, key: str, fallback: bool) -> bool:
    raw = mapping.get(key, fallback)
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def profile_names() -> tuple[str, ...]:
    return tuple(_YAW_PER_COUNT)


def build_parameters(
    cfg: object,
    monitor_width: int = 0,
    monitor_height: int = 0,
    detected_game: Optional[str] = None,
    capture_width: int = 0,
    capture_height: int = 0,
) -> AimParameters:
    """Translate the flat Config object into sanitized controller parameters."""

    mode = str(getattr(cfg, "aim_mode", "angular")).strip().lower()
    if mode not in {"legacy", "angular"}:
        mode = "angular"

    profile = resolve_profile(cfg, detected_game)
    overrides = profile_overrides(cfg, profile)

    if mode == "legacy":
        yaw = _YAW_PER_COUNT["legacy"]
    else:
        yaw = _num({"v": overrides["yaw"]}, "v", 0.022)

    width = int(_num({"v": monitor_width}, "v", 0.0)) or int(_num({"v": getattr(cfg, "monitor_width", 0)}, "v", 0.0)) or 1920
    height = int(_num({"v": monitor_height}, "v", 0.0)) or int(_num({"v": getattr(cfg, "monitor_height", 0)}, "v", 0.0)) or 1080
    cap_w = int(_num({"v": capture_width}, "v", 0.0)) or int(_num({"v": getattr(cfg, "detection_window_width", 320)}, "v", 320.0))
    cap_h = int(_num({"v": capture_height}, "v", 0.0)) or int(_num({"v": getattr(cfg, "detection_window_height", 320)}, "v", 320.0))
    lock_strength = normalize_lock_strength(_num({"v": getattr(cfg, "aim_lock_strength", 0.50)}, "v", 0.50))
    raw_max_counts = _num({"v": getattr(cfg, "aim_max_counts_per_frame", 0.0)}, "v", 0.0)
    eff_max_counts = raw_max_counts
    if raw_max_counts >= 25.0 and lock_strength > 0.75:
        eff_max_counts = raw_max_counts * (1.0 + 0.80 * ((lock_strength - 0.75) / 0.25))

    params = AimParameters(
        mode=mode,
        dpi=_num({"v": getattr(cfg, "mouse_dpi", 800)}, "v", 800.0),
        sensitivity=_num({"v": overrides["sensitivity"]}, "v", 1.0),
        yaw_deg_per_count=yaw,
        fov_x_deg=_num({"v": getattr(cfg, "mouse_fov_width", 200)}, "v", 200.0),
        fov_y_deg=_num({"v": getattr(cfg, "mouse_fov_height", 200)}, "v", 200.0),
        horizontal_fov_deg=_num({"v": overrides["horizontal_fov"]}, "v", 106.26),
        vertical_fov_deg=_num({"v": overrides["vertical_fov"]}, "v", 0.0),
        aspect_ratio=_num({"v": overrides.get("aspect_ratio", 0.0)}, "v", 0.0),
        monitor_width=width,
        monitor_height=height,
        capture_width=cap_w,
        capture_height=cap_h,
        vertical_scale=_num({"v": overrides["vertical_scale"]}, "v", 1.0),
        counts_scale=_num({"v": overrides["counts_scale"]}, "v", 1.0),
        min_speed_multiplier=_num({"v": getattr(cfg, "mouse_min_speed_multiplier", 0.1)}, "v", 0.1),
        max_speed_multiplier=_num({"v": getattr(cfg, "mouse_max_speed_multiplier", 1.0)}, "v", 1.0),
        smoothing=_num({"v": getattr(cfg, "aim_smoothing", 0.65)}, "v", 0.65),
        deadzone_counts=_num({"v": getattr(cfg, "aim_deadzone_counts", 0.75)}, "v", 0.75),
        deadzone_deg=_num({"v": getattr(cfg, "aim_deadzone_deg", 0.025)}, "v", 0.025),
        max_counts_per_frame=eff_max_counts,
        input_lag_ms=_num({"v": getattr(cfg, "aim_input_lag_ms", 8.0)}, "v", 8.0),
        prediction_enabled=not _enabled({"v": getattr(cfg, "disable_prediction", False)}, "v", False),
        prediction_frames=_num({"v": getattr(cfg, "prediction_interval", 2.0)}, "v", 2.0),
        prediction_max_ms=_num({"v": getattr(cfg, "aim_prediction_max_ms", 100.0)}, "v", 100.0),
        prediction_max_offset_deg=_num({"v": getattr(cfg, "aim_prediction_max_offset_deg", 8.0)}, "v", 8.0),
        velocity_smoothing_ms=_num({"v": getattr(cfg, "aim_velocity_smoothing_ms", 35.0)}, "v", 35.0),
        max_target_speed_deg_s=_num({"v": getattr(cfg, "aim_max_target_speed", 900.0)}, "v", 900.0),
        reset_gap_ms=_num({"v": getattr(cfg, "aim_reset_gap_ms", 120.0)}, "v", 120.0),
        prediction_scale=_num({"v": getattr(cfg, "aim_prediction_scale", 1.0)}, "v", 1.0),
        compensate_self_motion=_enabled({"v": getattr(cfg, "aim_compensate_self_motion", True)}, "v", True),
        humanize=_enabled({"v": getattr(cfg, "aim_humanize", False)}, "v", False),
        reaction_delay_ms=_num({"v": getattr(cfg, "aim_reaction_delay_ms", 0.0)}, "v", 0.0),
        humanize_jitter=_num({"v": getattr(cfg, "aim_humanize_jitter", 0.15)}, "v", 0.15),
        lock_strength=lock_strength,
        coast_ms=_num({"v": getattr(cfg, "aim_coast_ms", 0.0)}, "v", 0.0),
        ads_scale=_num({"v": getattr(cfg, "aim_ads_scale", 1.0)}, "v", 1.0),
        recoil_y_damp=_num({"v": getattr(cfg, "aim_recoil_y_damp", 0.0)}, "v", 0.0),
        auto_recoil=_enabled({"v": getattr(cfg, "aim_auto_recoil", False)}, "v", False),
        recoil_pitch_deg_s=_num({"v": getattr(cfg, "aim_recoil_pitch_deg_s", 7.5)}, "v", 7.5),
        recoil_yaw_deg_s=_num({"v": getattr(cfg, "aim_recoil_yaw_deg_s", 0.0)}, "v", 0.0),
        recoil_delay_ms=_num({"v": getattr(cfg, "aim_recoil_delay_ms", 55.0)}, "v", 55.0),
        recoil_max_time_ms=_num({"v": getattr(cfg, "aim_recoil_max_time_ms", 2200.0)}, "v", 2200.0),
        recoil_adaptive=_enabled({"v": getattr(cfg, "aim_recoil_adaptive", True)}, "v", True),
    )
    return params.sanitized()


def effective_values(params: AimParameters) -> dict[str, float | str]:
    """Human readable diagnostics shown in startup logs."""

    p = params.sanitized()
    if p.mode == "angular":
        counts_per_deg = 1.0 / (p.yaw_deg_per_count * p.sensitivity)
    else:
        counts_per_deg = p.dpi / (360.0 * p.sensitivity)
    aspect = p.aspect_ratio if p.aspect_ratio > 0.0 else (p.monitor_width / p.monitor_height)
    if p.mode == "angular" and p.vertical_fov_deg > 0.0:
        hfov = math.degrees(2.0 * math.atan(math.tan(math.radians(p.vertical_fov_deg) / 2.0) * aspect))
    else:
        hfov = p.horizontal_fov_deg
    return {
        "mode": p.mode,
        "counts_per_deg_x": counts_per_deg * p.counts_scale,
        "counts_per_deg_y": counts_per_deg * p.counts_scale * p.vertical_scale,
        "horizontal_fov_deg": hfov,
        "monitor": f"{p.monitor_width}x{p.monitor_height}",
    }
