"""Game-independent aim math and closed-loop movement controller.

This module deliberately has no dependency on torch, OpenCV, win32 or the
config loader so it can be unit-tested offline with the standard library.

Coordinate conventions
----------------------
* Capture pixels: origin at the top-left of the detection window.
* Angles: degrees.  X grows to the right, Y grows downward (same as pixels and
  Windows relative mouse movement).
* Move ledger: dispatched integer mouse counts are stamped with send time so
  moves not yet visible in a captured frame are never double-counted or turned
  into phantom target velocity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import time
from typing import Optional


LOCK_STRENGTH_PRESETS: tuple[float, ...] = (0.25, 0.50, 0.75, 0.90, 1.00)
LOCK_STRENGTH_LABELS: tuple[tuple[float, str, str], ...] = (
    (0.25, "LIGHT", "轻柔微辅 25%"),
    (0.50, "BALANCED", "均衡跟枪 50%"),
    (0.75, "STRONG", "强力吸附 75%"),
    (0.90, "SNIPER", "狙击强锁 90%"),
    (1.00, "MAX GLUE", "极限死锁 100%"),
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _finite(value: float, fallback: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if math.isfinite(value) else fallback


def normalize_lock_strength(value: float) -> float:
    return _clamp(_finite(value, 0.50), 0.10, 1.00)


def describe_lock_strength(strength: float) -> tuple[int, str, str]:
    s = normalize_lock_strength(strength)
    best_idx = min(
        range(len(LOCK_STRENGTH_LABELS)),
        key=lambda i: abs(LOCK_STRENGTH_LABELS[i][0] - s),
    )
    _val, tag, zh_label = LOCK_STRENGTH_LABELS[best_idx]
    return best_idx + 1, tag, zh_label


def step_lock_strength(current: float, direction: int = 1, wrap: bool = True) -> float:
    s = normalize_lock_strength(current)
    if direction >= 0:
        for preset in LOCK_STRENGTH_PRESETS:
            if preset > s + 0.025:
                return preset
        return LOCK_STRENGTH_PRESETS[0] if wrap else LOCK_STRENGTH_PRESETS[-1]
    for preset in reversed(LOCK_STRENGTH_PRESETS):
        if preset < s - 0.025:
            return preset
    return LOCK_STRENGTH_PRESETS[-1] if wrap else LOCK_STRENGTH_PRESETS[0]


@dataclass
class AimParameters:
    """Everything the controller needs for one frame rate / game profile."""

    mode: str = "legacy"  # "legacy" (old config scaling) or "angular" (game profile)
    dpi: float = 800.0
    sensitivity: float = 1.0
    yaw_deg_per_count: float = 0.022

    # Legacy mode: angular span of the whole detection window on each axis.
    fov_x_deg: float = 200.0
    fov_y_deg: float = 200.0

    # Angular mode: full-screen field of view and native monitor geometry.
    horizontal_fov_deg: float = 106.26
    vertical_fov_deg: float = 0.0  # <= 0 means derive from horizontal FOV + aspect
    aspect_ratio: float = 0.0      # <= 0 means monitor_width / monitor_height
    monitor_width: int = 1920
    monitor_height: int = 1080
    capture_width: int = 320
    capture_height: int = 320

    vertical_scale: float = 1.0
    counts_scale: float = 1.0
    min_speed_multiplier: float = 0.1
    max_speed_multiplier: float = 1.0
    smoothing: float = 0.65
    deadzone_counts: float = 0.75
    deadzone_deg: float = 0.025
    max_counts_per_frame: float = 0.0  # <= 0 disables the clamp
    input_lag_ms: float = 8.0
    meas_noise_px: float = 1.2

    prediction_enabled: bool = True
    prediction_frames: float = 2.0
    prediction_max_ms: float = 100.0
    prediction_max_offset_deg: float = 8.0
    velocity_smoothing_ms: float = 35.0
    max_target_speed_deg_s: float = 900.0
    reset_gap_ms: float = 120.0
    prediction_scale: float = 1.0
    compensate_self_motion: bool = True
    humanize: bool = False
    reaction_delay_ms: float = 0.0
    humanize_jitter: float = 0.15
    lock_strength: float = 0.50
    coast_ms: float = 0.0
    ads_scale: float = 1.0
    recoil_y_damp: float = 0.0
    auto_recoil: bool = False
    recoil_pitch_deg_s: float = 7.5
    recoil_yaw_deg_s: float = 0.0
    recoil_delay_ms: float = 55.0
    recoil_max_time_ms: float = 2200.0
    recoil_adaptive: bool = True

    def sanitized(self) -> "AimParameters":
        """Return a copy with safe values; never raises on bad config input."""

        p = replace(self)
        p.mode = "angular" if str(p.mode).strip().lower() == "angular" else "legacy"
        p.dpi = max(1.0, _finite(p.dpi, 800.0))
        p.sensitivity = max(1e-6, _finite(p.sensitivity, 1.0))
        p.yaw_deg_per_count = max(1e-6, _finite(p.yaw_deg_per_count, 0.022))
        p.fov_x_deg = max(1e-3, _finite(p.fov_x_deg, 200.0))
        p.fov_y_deg = max(1e-3, _finite(p.fov_y_deg, 200.0))
        p.horizontal_fov_deg = _clamp(_finite(p.horizontal_fov_deg, 106.26), 1.0, 179.0)
        p.vertical_fov_deg = _finite(p.vertical_fov_deg, 0.0)
        if p.vertical_fov_deg > 0.0:
            p.vertical_fov_deg = _clamp(p.vertical_fov_deg, 1.0, 179.0)
        else:
            p.vertical_fov_deg = 0.0
        p.aspect_ratio = _finite(p.aspect_ratio, 0.0)
        if p.aspect_ratio > 0.0:
            p.aspect_ratio = _clamp(p.aspect_ratio, 0.5, 4.0)
        else:
            p.aspect_ratio = 0.0
        p.monitor_width = max(1, int(_finite(p.monitor_width, 1920.0)))
        p.monitor_height = max(1, int(_finite(p.monitor_height, 1080.0)))
        p.capture_width = max(1, int(_finite(p.capture_width, 320.0)))
        p.capture_height = max(1, int(_finite(p.capture_height, 320.0)))
        p.vertical_scale = _clamp(_finite(p.vertical_scale, 1.0), 0.05, 20.0)
        p.counts_scale = _clamp(_finite(p.counts_scale, 1.0), 0.01, 100.0)
        p.min_speed_multiplier = max(0.0, _finite(p.min_speed_multiplier, 0.1))
        p.max_speed_multiplier = max(0.0, _finite(p.max_speed_multiplier, 1.0))
        p.smoothing = _clamp(_finite(p.smoothing, 0.65), 0.01, 1.0)
        p.deadzone_counts = max(0.0, _finite(p.deadzone_counts, 0.75))
        p.deadzone_deg = _clamp(_finite(p.deadzone_deg, 0.025), 0.0, 2.0)
        p.max_counts_per_frame = max(0.0, _finite(p.max_counts_per_frame, 0.0))
        p.input_lag_ms = _clamp(_finite(p.input_lag_ms, 8.0), 0.0, 40.0)
        p.meas_noise_px = _clamp(_finite(p.meas_noise_px, 1.2), 0.05, 15.0)
        p.prediction_frames = _clamp(_finite(p.prediction_frames, 2.0), 0.0, 20.0)
        p.prediction_max_ms = _clamp(_finite(p.prediction_max_ms, 100.0), 0.0, 1000.0)
        p.prediction_max_offset_deg = max(0.0, _finite(p.prediction_max_offset_deg, 8.0))
        p.velocity_smoothing_ms = _clamp(_finite(p.velocity_smoothing_ms, 35.0), 0.0, 500.0)
        p.max_target_speed_deg_s = max(1.0, _finite(p.max_target_speed_deg_s, 900.0))
        p.reset_gap_ms = _clamp(_finite(p.reset_gap_ms, 120.0), 1.0, 5000.0)
        p.prediction_scale = _clamp(_finite(p.prediction_scale, 1.0), 0.0, 3.0)
        p.humanize = bool(p.humanize)
        p.reaction_delay_ms = _clamp(_finite(p.reaction_delay_ms, 0.0), 0.0, 500.0)
        p.humanize_jitter = _clamp(_finite(p.humanize_jitter, 0.15), 0.0, 2.0)
        p.lock_strength = normalize_lock_strength(p.lock_strength)
        p.coast_ms = _clamp(_finite(p.coast_ms, 0.0), 0.0, 160.0)
        p.ads_scale = _clamp(_finite(p.ads_scale, 1.0), 0.05, 5.0)
        p.recoil_y_damp = _clamp(_finite(p.recoil_y_damp, 0.0), 0.0, 0.90)
        p.auto_recoil = bool(p.auto_recoil)
        p.recoil_pitch_deg_s = _clamp(_finite(p.recoil_pitch_deg_s, 7.5), -60.0, 60.0)
        p.recoil_yaw_deg_s = _clamp(_finite(p.recoil_yaw_deg_s, 0.0), -30.0, 30.0)
        p.recoil_delay_ms = _clamp(_finite(p.recoil_delay_ms, 55.0), 0.0, 1000.0)
        p.recoil_max_time_ms = _clamp(_finite(p.recoil_max_time_ms, 2200.0), 0.0, 15000.0)
        p.recoil_adaptive = bool(p.recoil_adaptive)
        return p


@dataclass
class AimOutput:
    move_x: int = 0
    move_y: int = 0
    predicted_x: float = 0.0
    predicted_y: float = 0.0
    error_x_counts: float = 0.0
    error_y_counts: float = 0.0
    error_x_deg: float = 0.0
    error_y_deg: float = 0.0
    velocity_x_deg_s: float = 0.0
    velocity_y_deg_s: float = 0.0
    horizon_ms: float = 0.0
    gain: float = 0.0
    dt_ms: float = 0.0
    target_changed: bool = False


@dataclass
class _MoveEntry:
    t_sent: float
    dx_deg: float
    dy_deg: float
    committed: bool = False


class AimController:
    """Closed-loop aim controller with lag-safe velocity estimation & feedforward."""

    def __init__(self, params: Optional[AimParameters] = None):
        self.params = (params or AimParameters()).sanitized()
        self.est_lag_s = self.params.input_lag_ms / 1000.0
        self.eff_gain_scale: float = 1.0
        self.reset()

    # ------------------------------------------------------------------ config
    @staticmethod
    def _geometry_signature(p: AimParameters) -> tuple:
        return (
            p.mode,
            p.dpi,
            p.sensitivity,
            p.yaw_deg_per_count,
            p.fov_x_deg,
            p.fov_y_deg,
            p.horizontal_fov_deg,
            p.vertical_fov_deg,
            p.aspect_ratio,
            p.monitor_width,
            p.monitor_height,
            p.capture_width,
            p.capture_height,
            p.vertical_scale,
            p.counts_scale,
            p.input_lag_ms,
            p.meas_noise_px,
            p.velocity_smoothing_ms,
            p.max_target_speed_deg_s,
            p.reset_gap_ms,
            p.compensate_self_motion,
        )

    def set_lock_strength(self, strength: float, max_counts_per_frame: Optional[float] = None) -> float:
        """Update adhesion strength seamlessly without resetting learned calibration or active track."""
        norm = normalize_lock_strength(strength)
        if max_counts_per_frame is not None:
            self.params = replace(
                self.params,
                lock_strength=norm,
                max_counts_per_frame=max(0.0, _finite(max_counts_per_frame, self.params.max_counts_per_frame)),
            ).sanitized()
        else:
            self.params = replace(self.params, lock_strength=norm).sanitized()
        return self.params.lock_strength

    def update_parameters(self, params: AimParameters) -> bool:
        new_params = params.sanitized()
        if new_params != self.params:
            if self._geometry_signature(new_params) == self._geometry_signature(self.params):
                # Tuning/adhesion-only changes (e.g. sniper lock-strength hotkey) keep
                # learned sensitivity scaling, lag estimate, and active tracking intact.
                self.params = new_params
                return True
            lag_changed = abs(new_params.input_lag_ms - self.params.input_lag_ms) > 1e-6
            self.params = new_params
            self.eff_gain_scale = 1.0
            if lag_changed:
                self.est_lag_s = new_params.input_lag_ms / 1000.0
            self.reset(keep_lag=not lag_changed)
            return True
        return False

    def reset(self, keep_lag: bool = False) -> None:
        if not keep_lag:
            self.est_lag_s = self.params.input_lag_ms / 1000.0
            self.eff_gain_scale = 1.0
        self.target_key = None
        self._last_aim_part: Optional[str] = None
        self._part_blend_frames: int = 0
        self.last_time: Optional[float] = None
        self.prev_world_x: Optional[float] = None
        self.prev_world_y: Optional[float] = None
        self.filt_screen_x: Optional[float] = None
        self.filt_screen_y: Optional[float] = None
        self._prev_angle_x: Optional[float] = None
        self._prev_angle_y: Optional[float] = None
        self._undershoot_streak: int = 0
        self._overshoot_streak: int = 0
        self._last_overcross_at: Optional[float] = None
        self._last_lag_bump_t_sent: Optional[float] = None
        self._under_exp_x: float = 0.0
        self._under_obs_x: float = 0.0
        self._under_frames_x: int = 0
        self._under_exp_y: float = 0.0
        self._under_obs_y: float = 0.0
        self._under_frames_y: int = 0
        self._starve_frames: int = 0
        self._starve_anchor_err: float = 0.0
        self._starve_cooldown: int = 0
        self._osc_cooldown_x: int = 0
        self._osc_cooldown_y: int = 0
        self._flip_hist_x: deque[float] = deque(maxlen=4)
        self._flip_hist_y: deque[float] = deque(maxlen=4)
        self._coh_scale: float = 1.0
        self.vel_x_deg_s = 0.0
        self.vel_y_deg_s = 0.0
        self.camera_angle_x = 0.0
        self.camera_angle_y = 0.0
        self.cam_visible_x = 0.0
        self.cam_visible_y = 0.0
        self.pending_x = 0.0
        self.pending_y = 0.0
        self._pre_step_pending_x: Optional[float] = None
        self._pre_step_pending_y: Optional[float] = None
        self.dt_ema = 1.0 / 60.0
        self._target_acquired_time: Optional[float] = None
        self._humanize_phase = 0.0
        self._moves: deque[_MoveEntry] = deque(maxlen=64)
        self._vel_samples: deque[tuple[float, float, float]] = deque(maxlen=12)
        self._last_ads_active: bool = False
        self._last_eff_cpd_x: float = 0.0
        self._last_eff_cpd_y: float = 0.0
        self._last_coast_ts: Optional[float] = None
        self._fire_started_at: Optional[float] = None
        self._last_recoil_ts: Optional[float] = None
        self._recoil_pend_x: float = 0.0
        self._recoil_pend_y: float = 0.0
        self._learned_recoil_y_deg_s: float = 0.0
        self._last_recoil_move_x: int = 0
        self._last_recoil_move_y: int = 0
        self.last_output = AimOutput()

    def clear_target(self, keep_recoil: bool = False) -> None:
        """Reset transient tracking state while keeping learned input lag."""
        fire_started = self._fire_started_at if keep_recoil else None
        last_rec_ts = self._last_recoil_ts if keep_recoil else None
        rec_px = self._recoil_pend_x if keep_recoil else 0.0
        rec_py = self._recoil_pend_y if keep_recoil else 0.0
        learned_rec = self._learned_recoil_y_deg_s if keep_recoil else 0.0
        self.reset(keep_lag=True)
        if keep_recoil:
            self._fire_started_at = fire_started
            self._last_recoil_ts = last_rec_ts
            self._recoil_pend_x = rec_px
            self._recoil_pend_y = rec_py
            self._learned_recoil_y_deg_s = learned_rec

    def rollback_camera(self, move_x: int, move_y: int) -> None:
        """Undo the camera estimate for counts a backend did not deliver."""
        if move_x == 0 and move_y == 0:
            return
        aim_mx = int(move_x) - int(self._last_recoil_move_x)
        aim_my = int(move_y) - int(self._last_recoil_move_y)
        self._last_recoil_move_x = 0
        self._last_recoil_move_y = 0
        if aim_mx == 0 and aim_my == 0:
            return
        cpd_x = self._last_eff_cpd_x if self._last_eff_cpd_x > 1e-6 else (self._counts_per_deg_x / max(self.eff_gain_scale, 1e-6))
        cpd_y = self._last_eff_cpd_y if self._last_eff_cpd_y > 1e-6 else (self._counts_per_deg_y / max(self.eff_gain_scale, 1e-6))
        dx_deg = aim_mx / cpd_x
        dy_deg = aim_my / cpd_y
        self.camera_angle_x -= dx_deg
        self.camera_angle_y -= dy_deg
        popped = False
        if self._moves:
            last = self._moves[-1]
            if not last.committed and abs(last.dx_deg - dx_deg) < 1e-6 and abs(last.dy_deg - dy_deg) < 1e-6:
                self._moves.pop()
                popped = True
        if popped and self._pre_step_pending_x is not None and self._pre_step_pending_y is not None:
            self.pending_x = self._pre_step_pending_x
            self.pending_y = self._pre_step_pending_y
        self._pre_step_pending_x = None
        self._pre_step_pending_y = None

    # --------------------------------------------------------------- geometry
    @property
    def _counts_per_deg_x(self) -> float:
        p = self.params
        if p.mode == "angular":
            return p.counts_scale / (p.yaw_deg_per_count * p.sensitivity)
        return p.counts_scale * p.dpi / (360.0 * p.sensitivity)

    @property
    def _counts_per_deg_y(self) -> float:
        return self._counts_per_deg_x * self.params.vertical_scale

    def _effective_aspect(self) -> float:
        p = self.params
        if p.aspect_ratio > 0.0:
            return p.aspect_ratio
        return p.monitor_width / p.monitor_height

    def _full_vertical_fov_rad(self) -> float:
        p = self.params
        if p.vertical_fov_deg > 0.0:
            return math.radians(p.vertical_fov_deg)
        tan_half_h = math.tan(math.radians(p.horizontal_fov_deg) / 2.0)
        return 2.0 * math.atan(tan_half_h / self._effective_aspect())

    def _full_horizontal_fov_deg(self) -> float:
        p = self.params
        if p.vertical_fov_deg > 0.0:
            tan_half_v = math.tan(math.radians(p.vertical_fov_deg) / 2.0)
            return math.degrees(2.0 * math.atan(tan_half_v * self._effective_aspect()))
        return p.horizontal_fov_deg

    def pixel_offset_to_angle(self, dx: float, dy: float) -> tuple[float, float]:
        """Convert capture pixel offset from the window centre to degrees."""

        p = self.params
        if p.mode == "angular":
            tan_half_h = math.tan(math.radians(self._full_horizontal_fov_deg()) / 2.0)
            tan_half_v = math.tan(self._full_vertical_fov_rad() / 2.0)
            angle_x = math.degrees(math.atan((dx / (p.monitor_width / 2.0)) * tan_half_h))
            angle_y = math.degrees(math.atan((dy / (p.monitor_height / 2.0)) * tan_half_v))
            return angle_x, angle_y
        return dx * p.fov_x_deg / p.capture_width, dy * p.fov_y_deg / p.capture_height

    def angle_to_pixel_offset(self, angle_x: float, angle_y: float) -> tuple[float, float]:
        """Inverse of :meth:`pixel_offset_to_angle` (used for overlays/tests)."""

        p = self.params
        if p.mode == "angular":
            tan_half_h = math.tan(math.radians(self._full_horizontal_fov_deg()) / 2.0)
            tan_half_v = math.tan(self._full_vertical_fov_rad() / 2.0)
            dx = (p.monitor_width / 2.0) * math.tan(math.radians(angle_x)) / tan_half_h
            dy = (p.monitor_height / 2.0) * math.tan(math.radians(angle_y)) / tan_half_v
            return dx, dy
        return angle_x * p.capture_width / p.fov_x_deg, angle_y * p.capture_height / p.fov_y_deg

    def _adhesion_profile(self):
        """Map ``lock_strength`` in [0.10, 1.00] to physical adhesion & damping parameters.

        At 0.50 (default balanced preset), every returned multiplier reduces exactly
        to the legacy controller equations so existing closed-loop tuning is unchanged.
        At 1.00 (MAX GLUE), gain=1.0, full near-center speed, tight screen tracking,
        and minimal deadzone lock onto sniper heads with zero sluggishness.
        """
        p = self.params
        s = _clamp(p.lock_strength, 0.10, 1.00)
        if abs(s - 0.50) <= 1e-6:
            return (
                p.smoothing,
                p.deadzone_counts,
                p.deadzone_deg,
                0.38,
                0.96,
                3.0,
                1.0,
                1.0,
                False,
            )
        if s < 0.50:
            u = (0.50 - s) / 0.40
            eff_smooth = _clamp(p.smoothing * (1.0 - 0.72 * u), 0.10, p.smoothing)
            dz_scale = 1.0 + 0.60 * u
            return (
                eff_smooth,
                p.deadzone_counts * dz_scale,
                p.deadzone_deg * dz_scale,
                0.38 - 0.12 * u,
                0.96,
                3.0,
                1.0 + 0.35 * u,
                1.0 - 0.25 * u,
                False,
            )
        t = (s - 0.50) / 0.50
        target_smooth = max(p.smoothing, 0.85)
        eff_smooth = p.smoothing + (target_smooth - p.smoothing) * (t ** 0.72)
        dz_scale = 1.0 - 0.55 * (t ** 1.15)
        dz_counts = p.deadzone_counts * dz_scale
        dz_deg = p.deadzone_deg * dz_scale
        if s >= 0.95:
            dz_counts = min(dz_counts, 0.55)
            dz_deg = min(dz_deg, 0.017)
        alpha_min = 0.38 + (0.56 - 0.38) * (t ** 0.85)
        alpha_max = 0.94
        r_high = 3.0 - 0.8 * t
        vel_win_scale = 1.0 + 0.15 * t
        ff_boost = 1.0 + 0.05 * t
        return (
            eff_smooth,
            dz_counts,
            dz_deg,
            alpha_min,
            alpha_max,
            r_high,
            vel_win_scale,
            ff_boost,
            s >= 0.95,
        )

    def _speed_scale(self, error_deg: float) -> float:
        p = self.params
        low = min(p.min_speed_multiplier, p.max_speed_multiplier)
        high = max(p.min_speed_multiplier, p.max_speed_multiplier)
        # Angular scale (2.5 deg = fast flick, <0.5 deg = fine settle) makes
        # response identical regardless of capture_width/height.
        norm_dist = _clamp(abs(error_deg) / 2.5, 0.0, 1.0)
        base = low + (high - low) * norm_dist
        denominator = max(high, 1.0)
        raw_scale = _clamp(base / denominator, 0.35, 1.0)
        s = _clamp(p.lock_strength, 0.10, 1.00)
        if abs(s - 0.50) <= 1e-6:
            return raw_scale
        if s < 0.50:
            u = (0.50 - s) / 0.40
            floor = 0.35 - 0.17 * u
            return _clamp(raw_scale * (1.0 - 0.35 * u), floor, 1.0)
        t = (s - 0.50) / 0.50
        boost = min(0.85, 0.85 * (t ** 1.10))
        return _clamp(raw_scale + (1.0 - raw_scale) * boost, 0.35, 1.0)

    @staticmethod
    def _filter_screen(
        meas: float,
        prev_filt: float,
        vel: float,
        dt: float,
        sigma: float,
        cam_delta: float,
        alpha_min: float = 0.38,
        alpha_max: float = 0.96,
        r_high: float = 3.0,
    ) -> float:
        expected = prev_filt - cam_delta + vel * dt
        resid = meas - expected
        r = abs(resid) / max(sigma, 1e-4)
        if r <= 1.2:
            alpha = alpha_min
        elif r >= r_high:
            alpha = alpha_max
        else:
            alpha = alpha_min + (alpha_max - alpha_min) * ((r - 1.2) / max(0.1, r_high - 1.2))
        return expected + alpha * resid

    # ---------------------------------------------------------------- control
    def process(
        self,
        aim_x: float,
        aim_y: float,
        target_key,
        timestamp: Optional[float] = None,
        sent_time: Optional[float] = None,
        active: bool = True,
        aim_part: Optional[str] = None,
        ads_active: bool = False,
        firing: bool = False,
    ) -> AimOutput:
        """Compute the relative mouse counts for one captured frame.

        ``aim_x`` / ``aim_y`` are the aim point in detection-window pixels.
        ``timestamp`` is the monotonic capture time in seconds.
        ``sent_time`` is the monotonic time right before dispatching input
        (defaults to ``timestamp`` when omitted).
        ``active`` should be ``False`` when neither targeting hotkey nor auto-aim
        is engaged so human mouse motion never pollutes velocity or residuals.
        """

        p = self.params
        cap_time = time.perf_counter() if timestamp is None else float(timestamp)
        aim_x = _finite(aim_x, p.capture_width / 2.0)
        aim_y = _finite(aim_y, p.capture_height / 2.0)

        if not active:
            self.clear_target()
            angle_x, angle_y = self.pixel_offset_to_angle(
                aim_x - p.capture_width / 2.0, aim_y - p.capture_height / 2.0
            )
            out = AimOutput(
                move_x=0,
                move_y=0,
                predicted_x=aim_x,
                predicted_y=aim_y,
                error_x_counts=angle_x * self._counts_per_deg_x,
                error_y_counts=angle_y * self._counts_per_deg_y,
                error_x_deg=angle_x,
                error_y_deg=angle_y,
                target_changed=False,
            )
            self.last_output = out
            return out

        now = cap_time if sent_time is None else float(sent_time)
        angle_x, angle_y = self.pixel_offset_to_angle(
            aim_x - p.capture_width / 2.0, aim_y - p.capture_height / 2.0
        )
        counts_per_deg_x = self._counts_per_deg_x
        counts_per_deg_y = self._counts_per_deg_y
        (
            eff_smoothing,
            eff_dz_counts,
            eff_dz_deg,
            alpha_min,
            alpha_max,
            r_high,
            vel_win_scale,
            ff_boost,
            bypass_humanize,
        ) = self._adhesion_profile()

        ads_mult = p.ads_scale if (ads_active and p.ads_scale > 0.0) else 1.0
        eff_cpd_x = (counts_per_deg_x / self.eff_gain_scale) * ads_mult
        eff_cpd_y = (counts_per_deg_y / self.eff_gain_scale) * ads_mult
        self._last_eff_cpd_x = eff_cpd_x
        self._last_eff_cpd_y = eff_cpd_y
        self._last_coast_ts = None

        sx, sy = self.pixel_offset_to_angle(p.meas_noise_px, p.meas_noise_px)
        sigma_x = max(1e-4, abs(sx))
        sigma_y = max(1e-4, abs(sy))
        sigma_ang = math.hypot(sigma_x, sigma_y)
        anti_rev_floor = max(0.35, 3.0 * sigma_ang)

        target_changed = target_key != self.target_key or self.last_time is None
        dt = 0.0 if self.last_time is None else (cap_time - self.last_time)

        if not target_changed and dt <= 0.0:
            # Duplicate or out-of-order timestamp: emit zero move cleanly.
            self._last_recoil_move_x = 0
            self._last_recoil_move_y = 0
            out = AimOutput(
                move_x=0,
                move_y=0,
                predicted_x=aim_x,
                predicted_y=aim_y,
                error_x_counts=angle_x * eff_cpd_x,
                error_y_counts=angle_y * eff_cpd_y,
                error_x_deg=angle_x,
                error_y_deg=angle_y,
                velocity_x_deg_s=self.vel_x_deg_s,
                velocity_y_deg_s=self.vel_y_deg_s,
                horizon_ms=0.0,
                gain=0.0,
                dt_ms=0.0,
                target_changed=False,
            )
            self.last_output = out
            return out

        ads_changed = (not target_changed) and (bool(ads_active) != self._last_ads_active) and (abs(p.ads_scale - 1.0) > 1e-4)
        self._last_ads_active = bool(ads_active)
        gap_reset = (not target_changed) and (dt * 1000.0 > p.reset_gap_ms)
        bone_changed = (
            not target_changed
            and not gap_reset
            and aim_part is not None
            and self._last_aim_part is not None
            and aim_part != self._last_aim_part
        )
        part_changed = (
            not target_changed
            and not gap_reset
            and (ads_changed or bone_changed)
        )
        if bone_changed:
            self._part_blend_frames = 4
        coh_scale = 1.0
        if target_changed or gap_reset:
            self.target_key = target_key
            self._last_aim_part = aim_part
            self._part_blend_frames = 0
            self.last_time = cap_time
            if target_changed:
                self._target_acquired_time = cap_time
                self._humanize_phase = ((abs(hash(target_key)) % 628) / 100.0) if target_key is not None else 0.0
            self.camera_angle_x = 0.0
            self.camera_angle_y = 0.0
            self.cam_visible_x = 0.0
            self.cam_visible_y = 0.0
            self._moves.clear()
            self._vel_samples.clear()
            self.prev_world_x = angle_x
            self.prev_world_y = angle_y
            self.filt_screen_x = angle_x
            self.filt_screen_y = angle_y
            self._prev_angle_x = angle_x
            self._prev_angle_y = angle_y
            self._undershoot_streak = 0
            self._overshoot_streak = 0
            self._last_overcross_at = None
            self._under_exp_x = 0.0
            self._under_obs_x = 0.0
            self._under_frames_x = 0
            self._under_exp_y = 0.0
            self._under_obs_y = 0.0
            self._under_frames_y = 0
            self._starve_frames = 0
            self._starve_anchor_err = 0.0
            self._starve_cooldown = 0
            self._osc_cooldown_x = 0
            self._osc_cooldown_y = 0
            self._flip_hist_x.clear()
            self._flip_hist_y.clear()
            self._coh_scale = 1.0
            self.vel_x_deg_s = 0.0
            self.vel_y_deg_s = 0.0
            self.pending_x = 0.0
            self.pending_y = 0.0
            dt_eff = 1.0 / 60.0
            dt_ms = dt * 1000.0 if gap_reset else 0.0
            eff_err_x = angle_x
            eff_err_y = angle_y
            horizon_s = 0.0
            ff_dt = 0.0
        else:
            if aim_part is not None:
                self._last_aim_part = aim_part
            dt_ms = dt * 1000.0
            cam_dx = 0.0
            cam_dy = 0.0
            snap_uncertain = False
            overshot = False

            undershot_rescaled = False
            if p.compensate_self_motion:
                retired_dx = 0.0
                retired_dy = 0.0
                retired_count = 0
                # Retire stale in-flight moves older than 52ms so closed-loop lag tails (~28-44ms) never lock aim,
                # and prune committed moves older than 150ms so len(self._moves) reflects live motion.
                for m in self._moves:
                    if not m.committed and (cap_time - m.t_sent) >= 0.052:
                        m.committed = True
                        cam_dx += m.dx_deg
                        cam_dy += m.dy_deg
                        retired_dx += m.dx_deg
                        retired_dy += m.dy_deg
                        retired_count += 1
                while self._moves and self._moves[0].committed and (cap_time - self._moves[0].t_sent) > 0.15:
                    self._moves.popleft()

                uncommitted_pre = [m for m in self._moves if not m.committed and m.t_sent < cap_time]
                if uncommitted_pre:
                    pred_wx = self.prev_world_x + self.vel_x_deg_s * dt  # type: ignore[operator]
                    pred_wy = self.prev_world_y + self.vel_y_deg_s * dt  # type: ignore[operator]
                    default_k = sum(1 for m in uncommitted_pre if cap_time - m.t_sent >= self.est_lag_s)

                    # Detect sensitivity / FOV zoom overshoot BEFORE letting the lag matcher
                    # confuse extra camera rotation with zero timing lag. Ignore bone-step frames.
                    if not part_changed and self._prev_angle_x is not None and self._prev_angle_y is not None:
                        obs_dx = self._prev_angle_x - angle_x
                        obs_dy = self._prev_angle_y - angle_y
                        def_dx = sum(m.dx_deg for m in uncommitted_pre[:default_k]) if default_k > 0 else 0.0
                        def_dy = sum(m.dy_deg for m in uncommitted_pre[:default_k]) if default_k > 0 else 0.0
                        tot_dx = sum(m.dx_deg for m in uncommitted_pre)
                        tot_dy = sum(m.dy_deg for m in uncommitted_pre)

                        cross_thresh = max(0.46, 3.4 * sigma_ang)
                        # Keep ref_floor high enough to avoid false sensitivity spikes from tiny ADS/jitter flicks.
                        ref_floor = max(1.05 if self.eff_gain_scale >= 1.35 else 0.78, 4.5 * sigma_ang)
                        ratio_meas = None
                        crossed_zero = False
                        for prev_a, cur_a, obs_d, def_d, tot_d, vel_ax in (
                            (self._prev_angle_x, angle_x, obs_dx, def_dx, tot_dx, self.vel_x_deg_s),
                            (self._prev_angle_y, angle_y, obs_dy, def_dy, tot_dy, self.vel_y_deg_s),
                        ):
                            ref = abs(def_d) if abs(def_d) >= ref_floor else abs(tot_d)
                            if ref < ref_floor or prev_a * tot_d <= 0.0 or obs_d * tot_d <= 0.0:
                                continue
                            # Remove known target motion contribution (obs_d = cam_d - target_d)
                            # so fast moving targets crossing zero don't look like mouse sensitivity overshoot.
                            if abs(vel_ax) >= 14.0 and (len(self._vel_samples) >= 1 or abs(vel_ax) >= 22.0):
                                obs_cam = obs_d + 0.70 * vel_ax * dt
                                if obs_cam * tot_d <= 0.0:
                                    continue
                                obs_eff = min(abs(obs_d), abs(obs_cam))
                            else:
                                obs_eff = abs(obs_d)
                            if (prev_a * cur_a < 0.0) and abs(cur_a) > cross_thresh:
                                if self.eff_gain_scale >= 1.8 and abs(tot_d) < ref_floor:
                                    continue
                                # Ignore single-frame target leaps / box teleports way larger than possible self motion.
                                if abs(obs_d) > max(4.5, abs(tot_d) * 2.8 + 1.5):
                                    continue
                                if obs_eff > ref * 1.25 + max(0.32, 1.8 * sigma_ang):
                                    ratio_meas = obs_eff / ref
                                    crossed_zero = True
                                    break
                            if (
                                abs(tot_d) >= ref_floor
                                and abs(obs_d) <= max(4.5, abs(tot_d) * 2.8 + 1.5)
                                and obs_eff > abs(tot_d) * 1.45 + max(0.55, 3.5 * sigma_ang)
                            ):
                                denom = max(abs(def_d), abs(tot_d) * 0.70, ref_floor)
                                ratio_meas = obs_eff / denom
                                break

                        if ratio_meas is not None and dt <= 0.045:
                            self._overshoot_streak += 1
                            recent_cross = (
                                crossed_zero
                                and self._last_overcross_at is not None
                                and 0.0 < (cap_time - self._last_overcross_at) <= 0.35
                            )
                            if crossed_zero:
                                self._last_overcross_at = cap_time
                            need_o_streak = 2 if self.eff_gain_scale >= 1.35 else 4
                            if recent_cross or self._overshoot_streak >= need_o_streak:
                                overshot = True
                                k_cap = 2.0 if self.eff_gain_scale >= 1.35 else 1.55
                                k_clamped = _clamp(ratio_meas, 1.15, k_cap)
                                old_scale = self.eff_gain_scale
                                if old_scale < 1.35:
                                    blend = (0.62 + 0.38 * k_clamped) if crossed_zero else (0.72 + 0.28 * k_clamped)
                                elif crossed_zero:
                                    blend = 0.55 + 0.45 * k_clamped
                                else:
                                    blend = 0.65 + 0.35 * k_clamped
                                new_scale = _clamp(old_scale * blend, 0.25, 6.0)
                                rel_scale = new_scale / old_scale
                                self.eff_gain_scale = new_scale
                                eff_cpd_x = counts_per_deg_x / self.eff_gain_scale
                                eff_cpd_y = counts_per_deg_y / self.eff_gain_scale
                                for m in uncommitted_pre:
                                    m.dx_deg *= rel_scale
                                    m.dy_deg *= rel_scale
                                self.camera_angle_x *= rel_scale
                                self.camera_angle_y *= rel_scale
                                self._vel_samples.clear()
                                self.vel_x_deg_s *= 0.2
                                self.vel_y_deg_s *= 0.2
                                self._undershoot_streak = 0
                                self._overshoot_streak = 0
                                self._last_overcross_at = None
                                self._starve_frames = 0
                                self._under_exp_x = 0.0
                                self._under_obs_x = 0.0
                                self._under_frames_x = 0
                                self._under_exp_y = 0.0
                                self._under_obs_y = 0.0
                                self._under_frames_y = 0
                        else:
                            self._overshoot_streak = 0
                            ready_k = default_k + retired_count
                            ready_dx = def_dx + retired_dx
                            ready_dy = def_dy + retired_dy
                            if (
                                self.eff_gain_scale > 1.02
                                and ready_k > 0
                                and math.hypot(self.vel_x_deg_s, self.vel_y_deg_s) < 28.0
                            ):
                                high_lag_regime = self.est_lag_s >= 0.036
                                min_rdy = 0.42 if (high_lag_regime or self.eff_gain_scale >= 1.45) else 0.72
                                max_under_r = 0.72 if high_lag_regime else 0.64
                                need_u_streak = 3
                                down_mult = 0.82 if high_lag_regime else 0.85
                                under = False
                                fast_under = False
                                for prev_a, cur_a, obs_d, rdy_d in (
                                    (self._prev_angle_x, angle_x, obs_dx, ready_dx),
                                    (self._prev_angle_y, angle_y, obs_dy, ready_dy),
                                ):
                                    if (
                                        abs(rdy_d) >= min_rdy
                                        and prev_a * cur_a > 0.0
                                        and prev_a * rdy_d > 0.0
                                    ):
                                        ratio_u = obs_d / rdy_d
                                        if ratio_u < max_under_r:
                                            under = True
                                            if ratio_u < 0.45:
                                                fast_under = True
                                            break
                                if under:
                                    self._undershoot_streak += 1
                                    req_streak = 3 if (fast_under or high_lag_regime) else need_u_streak
                                    if self._undershoot_streak >= req_streak:
                                        old_scale = self.eff_gain_scale
                                        self.eff_gain_scale = max(1.0, old_scale * down_mult)
                                        rel_scale = self.eff_gain_scale / old_scale
                                        for m in uncommitted_pre:
                                            m.dx_deg *= rel_scale
                                            m.dy_deg *= rel_scale
                                        self.camera_angle_x *= rel_scale
                                        self.camera_angle_y *= rel_scale
                                        eff_cpd_x = counts_per_deg_x / self.eff_gain_scale
                                        eff_cpd_y = counts_per_deg_y / self.eff_gain_scale
                                        self._undershoot_streak = 0
                                        undershot_rescaled = True
                                else:
                                    self._undershoot_streak = 0

                    base_lag_s = self.params.input_lag_ms / 1000.0
                    lag_floor_s = max(0.004, 0.70 * base_lag_s)
                    max_commit_k = sum(1 for m in uncommitted_pre if (cap_time - m.t_sent) >= lag_floor_s)
                    best_k = min(default_k, max_commit_k)
                    best_adj = float("inf")
                    errs: list[float] = []
                    cum_x = 0.0
                    cum_y = 0.0
                    max_single_move = max(math.hypot(m.dx_deg, m.dy_deg) for m in uncommitted_pre)
                    for k in range(max_commit_k + 1):
                        wx_k = angle_x + self.cam_visible_x + cum_x
                        wy_k = angle_y + self.cam_visible_y + cum_y
                        err_k = math.hypot(wx_k - pred_wx, wy_k - pred_wy)
                        errs.append(err_k)
                        adj = err_k - 0.05 if k == default_k else err_k
                        if adj < best_adj:
                            best_adj = adj
                            best_k = k
                        if k < max_commit_k:
                            cum_x += uncommitted_pre[k].dx_deg
                            cum_y += uncommitted_pre[k].dy_deg

                    def_idx = min(default_k, len(errs) - 1)
                    default_err = errs[def_idx]
                    if self.eff_gain_scale <= 1.25:
                        # At 90-120 FPS normal tracking, 1-2px box jitter should not trip lag recalibration.
                        noise_floor = max(0.58, 3.1 * sigma_ang)
                        move_floor = max(1.05, 3.8 * sigma_ang)
                    else:
                        noise_floor = max(0.45, 2.8 * sigma_ang)
                        move_floor = max(0.80, 3.2 * sigma_ang)
                    if (
                        (not part_changed)
                        and (not overshot)
                        and (not undershot_rescaled)
                        and self._starve_cooldown <= 0
                        and max_single_move > move_floor
                        and (default_err - errs[best_k]) > noise_floor
                    ):
                        snap_uncertain = True
                        if best_k == 0:
                            head_ts = uncommitted_pre[0].t_sent
                            def_step_mag = math.hypot(def_dx, def_dy)
                            already_moving = (
                                self.eff_gain_scale > 1.25
                                and self._prev_angle_x is not None
                                and self._prev_angle_y is not None
                                and (
                                    (obs_dx * def_dx > 0.0 and abs(obs_dx) >= max(0.18, 2.0 * sigma_x))
                                    or (obs_dy * def_dy > 0.0 and abs(obs_dy) >= max(0.18, 2.0 * sigma_y))
                                )
                            )
                            if (
                                (not already_moving)
                                and default_k > 0
                                and def_step_mag >= 0.35
                                and (
                                    self._last_lag_bump_t_sent is None
                                    or abs(head_ts - self._last_lag_bump_t_sent) > 1e-6
                                )
                            ):
                                lb = cap_time - head_ts + 0.001
                                if lb > self.est_lag_s:
                                    self.est_lag_s = min(0.044, 0.72 * self.est_lag_s + 0.28 * lb)
                                    self._last_lag_bump_t_sent = head_ts
                        elif best_k == max_commit_k and max_commit_k > 0:
                            ub = max(lag_floor_s, cap_time - uncommitted_pre[max_commit_k - 1].t_sent - 0.0005)
                            if ub < self.est_lag_s:
                                cand_lag = 0.72 * self.est_lag_s + 0.28 * ub
                                self.est_lag_s = max(lag_floor_s, max(self.est_lag_s * 0.85, cand_lag))
                        elif 0 < best_k < len(uncommitted_pre):
                            mid = 0.5 * (
                                (cap_time - uncommitted_pre[best_k - 1].t_sent)
                                + (cap_time - uncommitted_pre[best_k].t_sent)
                            )
                            cand_lag = _clamp(0.65 * self.est_lag_s + 0.35 * mid, lag_floor_s, 0.044)
                            self.est_lag_s = max(lag_floor_s, max(self.est_lag_s * 0.85, cand_lag))
                        commit_count = best_k
                    else:
                        commit_count = default_k
                        # Calm settled tracking or early move landing: slowly bleed transient inflated lag
                        # back toward physical loop lag (~28-34ms) without disturbing low-lag tests.
                        if (
                            (not part_changed)
                            and (not overshot)
                            and (not undershot_rescaled)
                            and self.est_lag_s > max(0.026, base_lag_s + 0.006)
                        ):
                            relax_floor = max(lag_floor_s, base_lag_s + 0.006, 0.026)
                            if (
                                default_k == 0
                                and max_commit_k > 0
                                and best_k >= max_commit_k
                                and math.hypot(tot_dx, tot_dy) >= 0.35
                                and (errs[0] - errs[best_k]) > max(0.18, 1.8 * sigma_ang)
                            ):
                                ub_calm = max(relax_floor, cap_time - uncommitted_pre[best_k - 1].t_sent)
                                if ub_calm < self.est_lag_s:
                                    self.est_lag_s = max(relax_floor, 0.82 * self.est_lag_s + 0.18 * ub_calm)
                            elif (
                                default_k > 0
                                and self.est_lag_s > max(0.032, base_lag_s + 0.008)
                                and abs(angle_x) <= 0.85
                                and abs(angle_y) <= 0.85
                                and math.hypot(def_dx, def_dy) >= 0.12
                                and errs[def_idx] <= errs[0] + 0.02
                            ):
                                self.est_lag_s = max(max(0.030, base_lag_s + 0.008), self.est_lag_s * 0.992)

                    for m in uncommitted_pre[:commit_count]:
                        m.committed = True
                        cam_dx += m.dx_deg
                        cam_dy += m.dy_deg

                # Cumulative undershoot recovery breaks (high eff_gain_scale, high est_lag_s)
                # deadlocks while locking runtime sensitivity scale >= 1.0 so ADAD strafes & ADS
                # never trigger a runaway sub-1.0 oscillation.
                if (
                    not part_changed
                    and not overshot
                    and not undershot_rescaled
                    and self.eff_gain_scale > 1.02
                    and self._prev_angle_x is not None
                    and self._prev_angle_y is not None
                ):
                    obs_dx_tot = self._prev_angle_x - angle_x
                    obs_dy_tot = self._prev_angle_y - angle_y
                    err_floor = max(0.30, 2.5 * sigma_ang)
                    obs_floor = max(0.20, 2.2 * sigma_ang)

                    def _accum_axis(prev_a: float, cur_a: float, cam_d: float, obs_d: float, acc_exp: float, acc_obs: float, n: int):
                        if prev_a * cur_a <= 0.0 or abs(cur_a) <= err_floor:
                            return 0.0, 0.0, 0
                        if abs(cam_d) > 0.03 and prev_a * cam_d < 0.0:
                            return 0.0, 0.0, 0
                        sgn = 1.0 if prev_a > 0.0 else -1.0
                        if abs(cam_d) > 0.03:
                            return acc_exp + abs(cam_d), acc_obs + obs_d * sgn, n + 1
                        if acc_exp > 0.0:
                            # Keep telescoping screen error delta even on intermediate frames where cam_d == 0.
                            return acc_exp, acc_obs + obs_d * sgn, n
                        return 0.0, 0.0, 0

                    self._under_exp_x, self._under_obs_x, self._under_frames_x = _accum_axis(
                        self._prev_angle_x, angle_x, cam_dx, obs_dx_tot,
                        self._under_exp_x, self._under_obs_x, self._under_frames_x,
                    )
                    self._under_exp_y, self._under_obs_y, self._under_frames_y = _accum_axis(
                        self._prev_angle_y, angle_y, cam_dy, obs_dy_tot,
                        self._under_exp_y, self._under_obs_y, self._under_frames_y,
                    )

                    high_lag_cum = self.est_lag_s >= 0.040
                    ratio_cand = None
                    fast_ratio = False
                    for acc_exp, acc_obs, n_frames in (
                        (self._under_exp_x, self._under_obs_x, self._under_frames_x),
                        (self._under_exp_y, self._under_obs_y, self._under_frames_y),
                    ):
                        if ((n_frames >= 3 and acc_exp >= 1.40) or (n_frames >= 2 and acc_exp >= 2.40)) and acc_obs >= obs_floor:
                            r = acc_obs / acc_exp
                            if r < 0.45 and self.eff_gain_scale >= 1.50:
                                ratio_cand = r if ratio_cand is None else min(ratio_cand, r)
                                fast_ratio = True
                            elif high_lag_cum and r < 0.72:
                                ratio_cand = r if ratio_cand is None else min(ratio_cand, r)
                            elif (not high_lag_cum) and n_frames >= 4 and acc_exp >= 2.10 and r < 0.68:
                                ratio_cand = r if ratio_cand is None else min(ratio_cand, r)
                        elif (
                            self.eff_gain_scale >= 1.80
                            and n_frames >= 4
                            and acc_exp >= 0.28
                            and acc_obs >= 0.06
                        ):
                            r = acc_obs / acc_exp
                            if 0.0 < r < 0.52:
                                ratio_cand = r if ratio_cand is None else min(ratio_cand, r)
                                fast_ratio = True
                    if ratio_cand is not None:
                        old_scale = self.eff_gain_scale
                        min_fac = 0.55 if (high_lag_cum or fast_ratio) else 0.78
                        factor = _clamp(ratio_cand / 0.88, min_fac, 0.88)
                        new_scale = max(1.0, old_scale * factor)
                        rel_scale = new_scale / old_scale
                        self.eff_gain_scale = new_scale
                        eff_cpd_x = counts_per_deg_x / self.eff_gain_scale
                        eff_cpd_y = counts_per_deg_y / self.eff_gain_scale
                        for m in self._moves:
                            if not m.committed:
                                m.dx_deg *= rel_scale
                                m.dy_deg *= rel_scale
                        cam_dx *= rel_scale
                        cam_dy *= rel_scale
                        self.camera_angle_x *= rel_scale
                        self.camera_angle_y *= rel_scale
                        self._vel_samples.clear()
                        self.vel_x_deg_s *= 0.35
                        self.vel_y_deg_s *= 0.35
                        base_lag = self.params.input_lag_ms / 1000.0
                        if self.est_lag_s > base_lag:
                            self.est_lag_s = max(base_lag, self.est_lag_s * 0.75)
                        self._undershoot_streak = 0
                        self._under_exp_x = 0.0
                        self._under_obs_x = 0.0
                        self._under_frames_x = 0
                        self._under_exp_y = 0.0
                        self._under_obs_y = 0.0
                        self._under_frames_y = 0
                    elif self._under_exp_x >= 2.8 or self._under_exp_y >= 2.8:
                        if self._under_exp_x >= 2.8:
                            self._under_exp_x = 0.0
                            self._under_obs_x = 0.0
                            self._under_frames_x = 0
                        if self._under_exp_y >= 2.8:
                            self._under_exp_y = 0.0
                            self._under_obs_y = 0.0
                            self._under_frames_y = 0

                    # Sliding-window starvation deadlock breaker: only engage when trapped in
                    # elevated lag + high eff_gain_scale so calibrated combat scale at ~10ms lag stays steady.
                    if not undershot_rescaled and self.est_lag_s >= 0.036 and self.eff_gain_scale >= 2.2:
                        cur_err_m = math.hypot(angle_x, angle_y)
                        starve_floor = max(0.85, 4.0 * sigma_ang)
                        if cur_err_m < starve_floor:
                            self._starve_frames = 0
                            self._starve_anchor_err = 0.0
                        elif self._starve_frames == 0:
                            self._starve_anchor_err = cur_err_m
                            self._starve_frames = 1
                        elif cur_err_m < max(0.60, self._starve_anchor_err * 0.45):
                            self._starve_frames = 0
                            self._starve_anchor_err = 0.0
                        else:
                            if cur_err_m > self._starve_anchor_err * 1.15:
                                self._starve_anchor_err = cur_err_m
                            self._starve_frames += 1
                            if self._starve_frames >= 12:
                                old_scale = self.eff_gain_scale
                                new_scale = max(1.0, old_scale * 0.55)
                                rel_scale = new_scale / old_scale
                                self.eff_gain_scale = new_scale
                                eff_cpd_x = counts_per_deg_x / self.eff_gain_scale
                                eff_cpd_y = counts_per_deg_y / self.eff_gain_scale
                                for m in self._moves:
                                    if not m.committed:
                                        m.dx_deg *= rel_scale
                                        m.dy_deg *= rel_scale
                                cam_dx *= rel_scale
                                cam_dy *= rel_scale
                                self.camera_angle_x *= rel_scale
                                self.camera_angle_y *= rel_scale
                                base_lag = self.params.input_lag_ms / 1000.0
                                if self.est_lag_s > base_lag:
                                    self.est_lag_s = max(base_lag, self.est_lag_s * 0.55)
                                self._vel_samples.clear()
                                self.vel_x_deg_s *= 0.35
                                self.vel_y_deg_s *= 0.35
                                self._starve_frames = 0
                                self._starve_anchor_err = 0.0
                                self._starve_cooldown = 8
                                self._undershoot_streak = 0
                                undershot_rescaled = True
                    else:
                        self._starve_frames = 0
                        self._starve_anchor_err = 0.0
                    if self._starve_cooldown > 0:
                        self._starve_cooldown -= 1
                elif part_changed or overshot or undershot_rescaled or self.eff_gain_scale <= 1.02:
                    self._under_exp_x = 0.0
                    self._under_obs_x = 0.0
                    self._under_frames_x = 0
                    self._under_exp_y = 0.0
                    self._under_obs_y = 0.0
                    self._under_frames_y = 0
                    self._starve_frames = 0
                    self._starve_anchor_err = 0.0

                self.cam_visible_x += cam_dx
                self.cam_visible_y += cam_dy
                inflight_x = sum(m.dx_deg for m in self._moves if not m.committed)
                inflight_y = sum(m.dy_deg for m in self._moves if not m.committed)
            else:
                inflight_x = 0.0
                inflight_y = 0.0

            self.last_time = cap_time
            nominal_dt = _clamp(dt, 0.002, 0.04)
            dt_alpha = 0.25 if nominal_dt <= 1.65 * self.dt_ema else 0.05
            self.dt_ema += dt_alpha * (nominal_dt - self.dt_ema)
            dt_eff = self.dt_ema

            world_x = angle_x + self.cam_visible_x
            world_y = angle_y + self.cam_visible_y

            if part_changed:
                # Re-anchor on head/body bone transition without discarding in-flight camera moves
                # or turning the vertical bone jump into phantom target velocity.
                self.prev_world_x = world_x
                self.prev_world_y = world_y
                self._vel_samples.clear()
                self.vel_x_deg_s *= 0.35
                self.vel_y_deg_s *= 0.35
                self.filt_screen_x = angle_x
                self.filt_screen_y = angle_y
                coh_scale = 0.0
            else:
                raw_vx = (world_x - self.prev_world_x) / dt  # type: ignore[operator]
                raw_vy = (world_y - self.prev_world_y) / dt  # type: ignore[operator]
                self.prev_world_x = world_x
                self.prev_world_y = world_y

                last_move_mag = math.hypot(cam_dx, cam_dy)
                raw_spd = math.hypot(raw_vx, raw_vy)
                spd_cap = min(p.max_target_speed_deg_s, 240.0)
                unphys_spike = (
                    (last_move_mag > 0.25 or len(self._moves) > 0 or self._osc_cooldown_x > 0 or self._osc_cooldown_y > 0)
                    and raw_spd > spd_cap
                ) or (raw_spd > max(260.0, spd_cap * 1.35))
                if overshot or snap_uncertain or unphys_spike:
                    self._vel_samples.clear()
                    self.vel_x_deg_s *= 0.35 if unphys_spike else 0.5
                    self.vel_y_deg_s *= 0.35 if unphys_spike else 0.5
                    coh_scale = 0.0
                else:
                    self._vel_samples.append((cap_time, raw_vx, raw_vy))

                # Detect rapid fine-lock zero-crossing oscillation (screen shake) per axis at high lock strength.
                # Require symmetric ping-pong jumps (both sides >= min_amp) and >= 3 crossings in 0.25s
                # so smooth constant-velocity target settling never gets penalized with an 8-frame freeze.
                if (
                    p.lock_strength > 0.60
                    and (not part_changed)
                    and (not overshot)
                    and self._prev_angle_x is not None
                    and self._prev_angle_y is not None
                ):
                    osc_thresh = max(0.55, 3.6 * sigma_ang)
                    osc_amp = max(0.24, 1.5 * sigma_ang)
                    for prev_a, cur_a, flip_hist, attr_name, vel_attr in (
                        (self._prev_angle_x, angle_x, self._flip_hist_x, "_osc_cooldown_x", "vel_x_deg_s"),
                        (self._prev_angle_y, angle_y, self._flip_hist_y, "_osc_cooldown_y", "vel_y_deg_s"),
                    ):
                        if (
                            prev_a * cur_a < 0.0
                            and abs(cur_a) >= osc_amp
                            and abs(prev_a) >= osc_amp
                            and abs(cur_a) < 1.8
                            and abs(prev_a) < 1.8
                            and abs(cur_a - prev_a) >= osc_thresh
                        ):
                            flip_hist.append(cap_time)
                            if len(flip_hist) >= 3 and (cap_time - flip_hist[-3]) <= 0.25:
                                setattr(self, attr_name, 5)
                                setattr(self, vel_attr, getattr(self, vel_attr) * 0.45)
                                coh_scale = min(coh_scale, 0.40)
                            elif getattr(self, attr_name) > 0:
                                setattr(self, attr_name, getattr(self, attr_name) - 1)
                        elif getattr(self, attr_name) > 0:
                            setattr(self, attr_name, getattr(self, attr_name) - 1)
                else:
                    if self._osc_cooldown_x > 0:
                        self._osc_cooldown_x -= 1
                    if self._osc_cooldown_y > 0:
                        self._osc_cooldown_y -= 1

                win_s = _clamp(p.velocity_smoothing_ms / 1000.0 * 1.4 * vel_win_scale, 0.024, 0.095)
                recent = [s for s in self._vel_samples if cap_time - s[0] <= win_s]
                if len(recent) <= 1:
                    # A single frame-to-frame difference right after target acquisition has zero
                    # corroboration and can reflect unconfirmed camera lag or box jitter.
                    coh_scale = 0.0
                if recent:
                    num_x = 0.0
                    num_y = 0.0
                    spd_num = 0.0
                    den = 0.0
                    tau_w = max(0.016, win_s * 0.55)
                    for ts, svx, svy in recent:
                        wt = math.exp(-(cap_time - ts) / tau_w)
                        num_x += wt * svx
                        num_y += wt * svy
                        spd_num += wt * math.hypot(svx, svy)
                        den += wt
                    if den > 1e-6:
                        cand_vx = num_x / den
                        cand_vy = num_y / den
                        if len(recent) >= 2 and spd_num > 1e-6:
                            dir_coh = math.hypot(num_x, num_y) / spd_num
                            coh_floor = 0.48 if (p.lock_strength > 0.60 and len(recent) == 2) else 0.32
                            coh_scale = _clamp((dir_coh - coh_floor) / max(0.15, 0.72 - coh_floor), 0.0, 1.0)
                        if cand_vx * self.vel_x_deg_s < 0.0 and abs(cand_vx) > 4.0:
                            self.vel_x_deg_s = 0.25 * self.vel_x_deg_s + 0.75 * cand_vx
                        else:
                            self.vel_x_deg_s = cand_vx
                        if cand_vy * self.vel_y_deg_s < 0.0 and abs(cand_vy) > 4.0:
                            self.vel_y_deg_s = 0.25 * self.vel_y_deg_s + 0.75 * cand_vy
                        else:
                            self.vel_y_deg_s = cand_vy

                spd = math.hypot(self.vel_x_deg_s, self.vel_y_deg_s)
                if spd > p.max_target_speed_deg_s and spd > 0.0:
                    s = p.max_target_speed_deg_s / spd
                    self.vel_x_deg_s *= s
                    self.vel_y_deg_s *= s

                if overshot:
                    self.filt_screen_x = angle_x
                    self.filt_screen_y = angle_y
                else:
                    self.filt_screen_x = self._filter_screen(
                        angle_x,
                        self.filt_screen_x,  # type: ignore[arg-type]
                        self.vel_x_deg_s * coh_scale,
                        dt,
                        sigma_x,
                        cam_dx,
                        alpha_min=alpha_min,
                        alpha_max=alpha_max,
                        r_high=r_high,
                    )
                    self.filt_screen_y = self._filter_screen(
                        angle_y,
                        self.filt_screen_y,  # type: ignore[arg-type]
                        self.vel_y_deg_s * coh_scale,
                        dt,
                        sigma_y,
                        cam_dy,
                        alpha_min=alpha_min,
                        alpha_max=alpha_max,
                        r_high=r_high,
                    )

            # Same-sign Smith subtraction prevents overshoot; when gain is calibrated, smoothly damp
            # opposing-sign amplification in the fine zone so stale reverse moves never explode a tiny
            # residual error into a ping-pong flick (while preserving full braking on large mismatches).
            inflight_eff_x = inflight_x
            inflight_eff_y = inflight_y
            if self.eff_gain_scale < 1.35:
                if self.filt_screen_x * inflight_x < 0.0 and abs(self.filt_screen_x) < 1.50:
                    bx = _clamp((abs(self.filt_screen_x) - 1.05) / 0.45, 0.0, 1.0)
                    inflight_eff_x = inflight_x * (0.20 + 0.80 * bx)
                if self.filt_screen_y * inflight_y < 0.0 and abs(self.filt_screen_y) < 1.50:
                    by = _clamp((abs(self.filt_screen_y) - 1.05) / 0.45, 0.0, 1.0)
                    inflight_eff_y = inflight_y * (0.20 + 0.80 * by)
            eff_err_x = self.filt_screen_x - inflight_eff_x
            eff_err_y = self.filt_screen_y - inflight_eff_y
            if abs(angle_x) > anti_rev_floor and angle_x * eff_err_x < 0.0:
                eff_err_x = 0.0
            if abs(angle_y) > anti_rev_floor and angle_y * eff_err_y < 0.0:
                eff_err_y = 0.0

            frame_age = _clamp(now - cap_time, 0.0, 0.08)
            if p.prediction_enabled and (p.prediction_frames > 0.0 or frame_age > 0.0):
                ff_dt = dt_eff * p.prediction_scale * ff_boost if p.prediction_frames > 0.0 else 0.0
                extra_frames = max(0.0, p.prediction_frames - 1.0)
                ff_half = 0.5 * ff_dt
                lead_bias_s = max(0.0, frame_age + min(self.est_lag_s, 0.045) - ff_half)
                horizon_s = min(
                    lead_bias_s + self.dt_ema * extra_frames * p.prediction_scale * ff_boost * 0.15,
                    p.prediction_max_ms / 1000.0,
                )
            else:
                horizon_s = 0.0
                ff_dt = 0.0
            self._coh_scale = coh_scale

        # Noise-aware soft velocity gate: stationary YOLO box jitter never drifts.
        v_noise = 2.8 * sigma_ang / max(0.045, p.velocity_smoothing_ms / 1000.0 * 1.2)
        v_floor = max(2.8, v_noise)
        spd = math.hypot(self.vel_x_deg_s, self.vel_y_deg_s)
        coh = 1.0 if (target_changed or gap_reset) else self._coh_scale
        if not p.prediction_enabled or spd <= v_floor:
            vel_scale = 0.0
        elif spd < 2.2 * v_floor:
            vel_scale = ((spd - v_floor) / (1.2 * v_floor)) * coh
        else:
            vel_scale = coh

        vx_eff = self.vel_x_deg_s * vel_scale
        vy_eff = self.vel_y_deg_s * vel_scale
        if firing and p.recoil_y_damp > 0.0 and vy_eff > 0.0:
            # Weapon recoil lifts camera upward, appearing as downward (+Y) target motion;
            # damp downward Y feedforward while firing so recoil bursts never yank aim at feet.
            vy_eff *= max(0.10, 1.0 - p.recoil_y_damp)

        lead_x = vx_eff * horizon_s
        lead_y = vy_eff * horizon_s
        lead_mag = math.hypot(lead_x, lead_y)
        if lead_mag > p.prediction_max_offset_deg and lead_mag > 0.0:
            s = p.prediction_max_offset_deg / lead_mag
            lead_x *= s
            lead_y *= s

        pred_x = eff_err_x + lead_x
        pred_y = eff_err_y + lead_y
        if abs(angle_x) > anti_rev_floor and angle_x * pred_x < 0.0:
            pred_x = 0.0
        if abs(angle_y) > anti_rev_floor and angle_y * pred_y < 0.0:
            pred_y = 0.0

        error_counts_x = pred_x * eff_cpd_x
        error_counts_y = pred_y * eff_cpd_y

        err_ang = math.hypot(pred_x, pred_y)
        speed_scale = self._speed_scale(err_ang)
        base_gain = eff_smoothing * speed_scale
        if base_gain >= 0.999:
            gain = 1.0
        else:
            dt_clamp = _clamp(dt_eff, 0.002, 0.035)
            dt_exp = 0.72 if dt_clamp < (1.0 / 60.0) else 0.45
            ratio_dt = (dt_clamp / (1.0 / 60.0)) ** dt_exp
            gain = 1.0 - (1.0 - base_gain) ** ratio_dt

        total_delay_s = self.est_lag_s + _clamp(now - cap_time, 0.0, 0.08)
        high_frame_lag = (
            self.eff_gain_scale < 1.35
            and total_delay_s > max(0.018, 1.55 * dt_eff)
            and len(self._moves) > 0
        )
        if (not target_changed) and (not gap_reset) and (p.lock_strength > 0.60 or high_frame_lag):
            # Large flicks & undershoot-recovery bursts keep full gain;
            # fine settle (<1.70 deg) enforces Nyquist-safe damping across loop transport delay.
            fine_t = _clamp((err_ang - 0.55) / 1.15, 0.0, 1.0)
            if p.lock_strength > 0.60:
                fine_cap = 0.68 + (1.0 - 0.68) * fine_t
                gain = min(gain, fine_cap)
            if total_delay_s > 0.015 and not (len(self._moves) == 0 and err_ang > 1.2):
                lag_frames = _clamp((total_delay_s + 0.5 * dt_eff) / max(dt_eff, 0.008), 1.0, 3.2)
                nyquist_floor = _clamp(max(p.smoothing * 0.78, 1.15 / lag_frames), 0.44, 0.88)
                top_cap = 0.82 if (self.eff_gain_scale < 1.35 and lag_frames >= 1.85 and len(self._moves) >= 1) else 1.0
                nyquist_cap = nyquist_floor + (top_cap - nyquist_floor) * fine_t
                gain = min(gain, nyquist_cap)

        gain_x = gain * 0.65 if self._osc_cooldown_x > 0 else gain
        gain_y = gain * 0.65 if self._osc_cooldown_y > 0 else gain
        y_step_cap: Optional[float] = None
        if self._part_blend_frames > 0:
            step_idx = 4 - self._part_blend_frames
            gain_y *= 0.50 + 0.125 * step_idx
            if p.max_counts_per_frame > 0.0:
                y_step_cap = max(6.0, p.max_counts_per_frame * (0.45 + 0.14 * step_idx))
            self._part_blend_frames -= 1
        vx_cmd = vx_eff * (0.45 if self._osc_cooldown_x > 0 else 1.0)
        vy_cmd = vy_eff * (0.45 if self._osc_cooldown_y > 0 else 1.0)
        if self._osc_cooldown_x > 0:
            pred_x = eff_err_x
        if self._osc_cooldown_y > 0:
            pred_y = eff_err_y

        cmd_cnt_x = (pred_x * gain_x + vx_cmd * ff_dt) * eff_cpd_x
        cmd_cnt_y = (pred_y * gain_y + vy_cmd * ff_dt) * eff_cpd_y
        if y_step_cap is not None and abs(cmd_cnt_y) > y_step_cap:
            cmd_cnt_y = math.copysign(y_step_cap, cmd_cnt_y)
        fine_rev_floor = max(0.12, eff_dz_deg * 1.5)
        if abs(angle_x) > anti_rev_floor and angle_x * cmd_cnt_x < 0.0:
            cmd_cnt_x = 0.0
        elif abs(angle_x) > fine_rev_floor and angle_x * cmd_cnt_x < 0.0 and abs(vx_cmd) < 22.0:
            cmd_cnt_x = 0.0
        if abs(angle_y) > anti_rev_floor and angle_y * cmd_cnt_y < 0.0:
            cmd_cnt_y = 0.0
        elif abs(angle_y) > fine_rev_floor and angle_y * cmd_cnt_y < 0.0 and abs(vy_cmd) < 22.0:
            cmd_cnt_y = 0.0

        reaction_waiting = (
            not bypass_humanize
            and p.humanize
            and p.reaction_delay_ms > 0.0
            and self._target_acquired_time is not None
            and (cap_time - self._target_acquired_time) < (p.reaction_delay_ms / 1000.0)
        )
        if not bypass_humanize and p.humanize and p.humanize_jitter > 0.0 and not reaction_waiting:
            self._humanize_phase += dt_eff * 11.0
            mag_cnt = math.hypot(cmd_cnt_x, cmd_cnt_y)
            if mag_cnt > 1.5 and err_ang > 0.35:
                fade = _clamp((err_ang - 0.35) / 1.5, 0.0, 1.0)
                perp_amp = min(mag_cnt * 0.14, 1.6 * p.humanize_jitter) * fade
                nx = -cmd_cnt_y / mag_cnt
                ny = cmd_cnt_x / mag_cnt
                curve = math.sin(self._humanize_phase) * perp_amp
                micro = math.cos(self._humanize_phase * 2.3) * (0.25 * p.humanize_jitter * fade)
                cmd_cnt_x += nx * curve + micro
                cmd_cnt_y += ny * curve - micro

        dz_x = max(eff_dz_counts, eff_dz_deg * eff_cpd_x) * (1.6 if self._osc_cooldown_x > 0 else 1.0)
        dz_y = max(eff_dz_counts, eff_dz_deg * eff_cpd_y) * (1.6 if self._osc_cooldown_y > 0 else 1.0)
        self._pre_step_pending_x = self.pending_x
        self._pre_step_pending_y = self.pending_y

        if reaction_waiting:
            self.pending_x = 0.0
            self.pending_y = 0.0
            move_x = 0
            move_y = 0
        else:
            if abs(error_counts_x) < dz_x and abs(vx_eff * ff_dt * eff_cpd_x) < 0.35:
                self.pending_x = 0.0
                move_x = 0
            else:
                if self.pending_x * cmd_cnt_x < 0.0:
                    self.pending_x = 0.0
                self.pending_x += cmd_cnt_x
                move_x = int(math.trunc(self.pending_x))
                self.pending_x = _clamp(self.pending_x - move_x, -0.9999, 0.9999)

            if abs(error_counts_y) < dz_y and abs(vy_eff * ff_dt * eff_cpd_y) < 0.35:
                self.pending_y = 0.0
                move_y = 0
            else:
                if self.pending_y * cmd_cnt_y < 0.0:
                    self.pending_y = 0.0
                self.pending_y += cmd_cnt_y
                move_y = int(math.trunc(self.pending_y))
                self.pending_y = _clamp(self.pending_y - move_y, -0.9999, 0.9999)

            if p.max_counts_per_frame > 0.0:
                limit = int(p.max_counts_per_frame)
                peak = max(abs(move_x), abs(move_y))
                if peak > limit > 0:
                    scale = limit / float(peak)
                    move_x = max(-limit, min(limit, int(round(move_x * scale))))
                    move_y = max(-limit, min(limit, int(round(move_y * scale))))
                    self.pending_x = 0.0
                    self.pending_y = 0.0

        aim_move_x = move_x
        aim_move_y = move_y
        dx_deg = aim_move_x / eff_cpd_x
        dy_deg = aim_move_y / eff_cpd_y
        self.camera_angle_x += dx_deg
        self.camera_angle_y += dy_deg
        if aim_move_x != 0 or aim_move_y != 0:
            self._moves.append(_MoveEntry(now, dx_deg, dy_deg, False))
        self._prev_angle_x = angle_x
        self._prev_angle_y = angle_y

        rec_x, rec_y = self._compute_recoil_counts(
            cap_time,
            firing=firing,
            active=active,
            eff_cpd_x=eff_cpd_x,
            eff_cpd_y=eff_cpd_y,
            angle_x_err=angle_x,
            angle_y_err=angle_y,
            allow_learn=(not target_changed) and (not gap_reset) and (not part_changed) and (self.eff_gain_scale < 1.50),
        )
        if p.max_counts_per_frame > 0.0:
            limit = int(p.max_counts_per_frame)
            if limit > 0:
                move_x = max(-limit, min(limit, aim_move_x + rec_x))
                move_y = max(-limit, min(limit, aim_move_y + rec_y))
                rec_x = move_x - aim_move_x
                rec_y = move_y - aim_move_y
            else:
                move_x = aim_move_x + rec_x
                move_y = aim_move_y + rec_y
        else:
            move_x = aim_move_x + rec_x
            move_y = aim_move_y + rec_y
        self._last_recoil_move_x = rec_x
        self._last_recoil_move_y = rec_y

        # Visualization uses the un-lagged screen position + lead so debug lines
        # match what the user sees on the captured frame.
        vis_x = (self.filt_screen_x if self.filt_screen_x is not None else angle_x) + lead_x
        vis_y = (self.filt_screen_y if self.filt_screen_y is not None else angle_y) + lead_y
        pixel_dx, pixel_dy = self.angle_to_pixel_offset(vis_x, vis_y)
        output = AimOutput(
            move_x=move_x,
            move_y=move_y,
            predicted_x=p.capture_width / 2.0 + pixel_dx,
            predicted_y=p.capture_height / 2.0 + pixel_dy,
            error_x_counts=error_counts_x,
            error_y_counts=error_counts_y,
            error_x_deg=pred_x,
            error_y_deg=pred_y,
            velocity_x_deg_s=self.vel_x_deg_s,
            velocity_y_deg_s=self.vel_y_deg_s,
            horizon_ms=(horizon_s + ff_dt) * 1000.0,
            gain=gain,
            dt_ms=dt_ms,
            target_changed=target_changed,
        )
        self.last_output = output
        return output

    def _compute_recoil_counts(
        self,
        ts: float,
        *,
        firing: bool,
        active: bool,
        eff_cpd_x: float,
        eff_cpd_y: float,
        angle_x_err: Optional[float] = None,
        angle_y_err: Optional[float] = None,
        allow_learn: bool = False,
    ) -> tuple[int, int]:
        """Compute recoil pull-down counts strictly isolated from Smith camera_angle."""
        p = self.params
        if (not active) or (not p.auto_recoil) or (not firing):
            self._fire_started_at = None
            self._last_recoil_ts = None
            self._recoil_pend_x = 0.0
            self._recoil_pend_y = 0.0
            if not p.auto_recoil:
                self._learned_recoil_y_deg_s = 0.0
            else:
                self._learned_recoil_y_deg_s *= 0.85
            return (0, 0)

        if self._fire_started_at is None:
            self._fire_started_at = ts
            self._last_recoil_ts = ts
            self._recoil_pend_x = 0.0
            self._recoil_pend_y = 0.0
            return (0, 0)

        elapsed_ms = max(0.0, (ts - self._fire_started_at) * 1000.0)
        if elapsed_ms < p.recoil_delay_ms:
            self._last_recoil_ts = ts
            return (0, 0)
        if p.recoil_max_time_ms > 0.0 and elapsed_ms > p.recoil_max_time_ms:
            self._last_recoil_ts = ts
            self._recoil_pend_x = 0.0
            self._recoil_pend_y = 0.0
            return (0, 0)

        prev_ts = self._last_recoil_ts if self._last_recoil_ts is not None else ts
        rec_dt = ts - prev_ts
        self._last_recoil_ts = ts
        if rec_dt <= 0.0 or rec_dt > 0.25:
            return (0, 0)

        if (
            p.recoil_adaptive
            and allow_learn
            and elapsed_ms >= (p.recoil_delay_ms + 35.0)
            and angle_y_err is not None
            and (angle_x_err is None or abs(angle_x_err) < 4.0)
        ):
            y_dead = max(0.12, p.deadzone_deg * 2.0)
            if angle_y_err > y_dead or angle_y_err < -(y_dead * 1.4):
                err_sig = _clamp(angle_y_err, -2.5, 2.5)
                learn_step = err_sig * min(0.05, rec_dt * 1.8) * 18.0
                max_pos = max(16.0, abs(p.recoil_pitch_deg_s) * 2.0)
                min_neg = -abs(p.recoil_pitch_deg_s) * 0.75
                self._learned_recoil_y_deg_s = _clamp(
                    self._learned_recoil_y_deg_s + learn_step, min_neg, max_pos
                )

        eff_pitch = p.recoil_pitch_deg_s + (self._learned_recoil_y_deg_s if p.recoil_adaptive else 0.0)
        if p.recoil_pitch_deg_s >= 0.0:
            eff_pitch = max(0.0, eff_pitch)
        eff_yaw = p.recoil_yaw_deg_s

        cmd_rx = eff_yaw * rec_dt * eff_cpd_x
        cmd_ry = eff_pitch * rec_dt * eff_cpd_y
        if self._recoil_pend_x * cmd_rx < 0.0:
            self._recoil_pend_x = 0.0
        if self._recoil_pend_y * cmd_ry < 0.0:
            self._recoil_pend_y = 0.0
        self._recoil_pend_x += cmd_rx
        self._recoil_pend_y += cmd_ry
        rx = int(math.trunc(self._recoil_pend_x))
        ry = int(math.trunc(self._recoil_pend_y))
        self._recoil_pend_x = _clamp(self._recoil_pend_x - rx, -0.9999, 0.9999)
        self._recoil_pend_y = _clamp(self._recoil_pend_y - ry, -0.9999, 0.9999)
        return (rx, ry)

    def step_recoil_only(
        self,
        timestamp: Optional[float] = None,
        *,
        firing: bool = False,
        active: bool = True,
        ads_active: bool = False,
    ) -> AimOutput:
        """Apply pure recoil pull-down while firing without a visual target."""
        p = self.params
        cap_time = time.perf_counter() if timestamp is None else float(timestamp)
        ads_mult = p.ads_scale if (ads_active and p.ads_scale > 0.0) else 1.0
        eff_cpd_x = (self._counts_per_deg_x / max(self.eff_gain_scale, 1e-6)) * ads_mult
        eff_cpd_y = (self._counts_per_deg_y / max(self.eff_gain_scale, 1e-6)) * ads_mult
        self._last_eff_cpd_x = eff_cpd_x
        self._last_eff_cpd_y = eff_cpd_y

        prev_ts = self._last_recoil_ts
        rec_x, rec_y = self._compute_recoil_counts(
            cap_time,
            firing=firing,
            active=active,
            eff_cpd_x=eff_cpd_x,
            eff_cpd_y=eff_cpd_y,
            allow_learn=False,
        )
        if p.max_counts_per_frame > 0.0:
            limit = int(p.max_counts_per_frame)
            if limit > 0:
                rec_x = max(-limit, min(limit, rec_x))
                rec_y = max(-limit, min(limit, rec_y))
        self._last_recoil_move_x = rec_x
        self._last_recoil_move_y = rec_y
        dt_ms = (cap_time - prev_ts) * 1000.0 if (prev_ts is not None and cap_time > prev_ts) else 0.0
        out = AimOutput(
            move_x=rec_x,
            move_y=rec_y,
            predicted_x=p.capture_width / 2.0,
            predicted_y=p.capture_height / 2.0,
            dt_ms=dt_ms,
            target_changed=False,
        )
        self.last_output = out
        return out

    def coast(
        self,
        timestamp: Optional[float] = None,
        sent_time: Optional[float] = None,
        active: bool = True,
        ads_active: bool = False,
        firing: bool = False,
    ) -> AimOutput:
        """Brief inertial dead-reckoning step when a moving target drops out for 1-3 frames."""
        p = self.params
        if (
            (not active)
            or p.coast_ms <= 0.0
            or self.target_key is None
            or self.last_time is None
            or self.eff_gain_scale >= 1.50
            or self._osc_cooldown_x > 0
            or self._osc_cooldown_y > 0
            or len(self._vel_samples) < 2
        ):
            self._last_recoil_move_x = 0
            self._last_recoil_move_y = 0
            return AimOutput()

        cap_time = time.perf_counter() if timestamp is None else float(timestamp)
        age_s = cap_time - self.last_time
        if age_s <= 0.0 or age_s * 1000.0 > p.coast_ms:
            self._last_recoil_move_x = 0
            self._last_recoil_move_y = 0
            return AimOutput()

        spd = math.hypot(self.vel_x_deg_s, self.vel_y_deg_s)
        if spd < 8.0:
            self._last_recoil_move_x = 0
            self._last_recoil_move_y = 0
            return AimOutput()

        prev_ts = self._last_coast_ts if self._last_coast_ts is not None else self.last_time
        coast_dt = cap_time - prev_ts
        if coast_dt <= 0.0 or coast_dt > 0.045:
            self._last_recoil_move_x = 0
            self._last_recoil_move_y = 0
            return AimOutput()
        self._last_coast_ts = cap_time

        ads_mult = p.ads_scale if (ads_active and p.ads_scale > 0.0) else 1.0
        eff_cpd_x = (self._counts_per_deg_x / self.eff_gain_scale) * ads_mult
        eff_cpd_y = (self._counts_per_deg_y / self.eff_gain_scale) * ads_mult
        self._last_eff_cpd_x = eff_cpd_x
        self._last_eff_cpd_y = eff_cpd_y

        decay = math.exp(-age_s / 0.045) * _clamp(self._coh_scale, 0.35, 1.0)
        vx_c = self.vel_x_deg_s * decay
        vy_c = self.vel_y_deg_s * decay
        cmd_cnt_x = vx_c * coast_dt * eff_cpd_x
        cmd_cnt_y = vy_c * coast_dt * eff_cpd_y

        self._pre_step_pending_x = self.pending_x
        self._pre_step_pending_y = self.pending_y
        if abs(cmd_cnt_x) < 0.10:
            move_x = 0
        else:
            if self.pending_x * cmd_cnt_x < 0.0:
                self.pending_x = 0.0
            self.pending_x += cmd_cnt_x
            move_x = int(math.trunc(self.pending_x))
            self.pending_x = _clamp(self.pending_x - move_x, -0.9999, 0.9999)

        if abs(cmd_cnt_y) < 0.10:
            move_y = 0
        else:
            if self.pending_y * cmd_cnt_y < 0.0:
                self.pending_y = 0.0
            self.pending_y += cmd_cnt_y
            move_y = int(math.trunc(self.pending_y))
            self.pending_y = _clamp(self.pending_y - move_y, -0.9999, 0.9999)

        if p.max_counts_per_frame > 0.0:
            limit = int(p.max_counts_per_frame)
            peak = max(abs(move_x), abs(move_y))
            if peak > limit > 0:
                scale = limit / float(peak)
                move_x = max(-limit, min(limit, int(round(move_x * scale))))
                move_y = max(-limit, min(limit, int(round(move_y * scale))))
                self.pending_x = 0.0
                self.pending_y = 0.0

        now = cap_time if sent_time is None else float(sent_time)
        aim_move_x = move_x
        aim_move_y = move_y
        dx_deg = aim_move_x / eff_cpd_x
        dy_deg = aim_move_y / eff_cpd_y
        self.camera_angle_x += dx_deg
        self.camera_angle_y += dy_deg
        if aim_move_x != 0 or aim_move_y != 0:
            self._moves.append(_MoveEntry(now, dx_deg, dy_deg, False))

        rec_x, rec_y = self._compute_recoil_counts(
            cap_time,
            firing=firing,
            active=active,
            eff_cpd_x=eff_cpd_x,
            eff_cpd_y=eff_cpd_y,
            allow_learn=False,
        )
        if p.max_counts_per_frame > 0.0:
            limit = int(p.max_counts_per_frame)
            if limit > 0:
                move_x = max(-limit, min(limit, aim_move_x + rec_x))
                move_y = max(-limit, min(limit, aim_move_y + rec_y))
                rec_x = move_x - aim_move_x
                rec_y = move_y - aim_move_y
            else:
                move_x = aim_move_x + rec_x
                move_y = aim_move_y + rec_y
        else:
            move_x = aim_move_x + rec_x
            move_y = aim_move_y + rec_y
        self._last_recoil_move_x = rec_x
        self._last_recoil_move_y = rec_y

        out = AimOutput(
            move_x=move_x,
            move_y=move_y,
            predicted_x=p.capture_width / 2.0,
            predicted_y=p.capture_height / 2.0,
            velocity_x_deg_s=vx_c,
            velocity_y_deg_s=vy_c,
            dt_ms=coast_dt * 1000.0,
            target_changed=False,
        )
        self.last_output = out
        return out
