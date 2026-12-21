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


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _finite(value: float, fallback: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if math.isfinite(value) else fallback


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
        self.reset()

    # ------------------------------------------------------------------ config
    def update_parameters(self, params: AimParameters) -> bool:
        new_params = params.sanitized()
        if new_params != self.params:
            lag_changed = abs(new_params.input_lag_ms - self.params.input_lag_ms) > 1e-6
            self.params = new_params
            if lag_changed:
                self.est_lag_s = new_params.input_lag_ms / 1000.0
            self.reset(keep_lag=not lag_changed)
            return True
        return False

    def reset(self, keep_lag: bool = False) -> None:
        if not keep_lag:
            self.est_lag_s = self.params.input_lag_ms / 1000.0
        self.target_key = None
        self.last_time: Optional[float] = None
        self.prev_world_x: Optional[float] = None
        self.prev_world_y: Optional[float] = None
        self.filt_screen_x: Optional[float] = None
        self.filt_screen_y: Optional[float] = None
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
        self.last_output = AimOutput()

    def clear_target(self) -> None:
        """Reset transient tracking state while keeping learned input lag."""
        self.reset(keep_lag=True)

    def rollback_camera(self, move_x: int, move_y: int) -> None:
        """Undo the camera estimate for counts a backend did not deliver."""
        if move_x == 0 and move_y == 0:
            return
        dx_deg = move_x / self._counts_per_deg_x
        dy_deg = move_y / self._counts_per_deg_y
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

    def _speed_scale(self, error_deg: float) -> float:
        p = self.params
        low = min(p.min_speed_multiplier, p.max_speed_multiplier)
        high = max(p.min_speed_multiplier, p.max_speed_multiplier)
        # Angular scale (2.5 deg = fast flick, <0.5 deg = fine settle) makes
        # response identical regardless of capture_width/height.
        norm_dist = _clamp(abs(error_deg) / 2.5, 0.0, 1.0)
        base = low + (high - low) * norm_dist
        denominator = max(high, 1.0)
        return _clamp(base / denominator, 0.35, 1.0)

    @staticmethod
    def _filter_screen(meas: float, prev_filt: float, vel: float, dt: float, sigma: float, cam_delta: float) -> float:
        expected = prev_filt - cam_delta + vel * dt
        resid = meas - expected
        r = abs(resid) / max(sigma, 1e-4)
        if r <= 1.2:
            alpha = 0.38
        elif r >= 3.0:
            alpha = 0.96
        else:
            alpha = 0.38 + 0.58 * ((r - 1.2) / 1.8)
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

        sx, sy = self.pixel_offset_to_angle(p.meas_noise_px, p.meas_noise_px)
        sigma_x = max(1e-4, abs(sx))
        sigma_y = max(1e-4, abs(sy))

        target_changed = target_key != self.target_key or self.last_time is None
        dt = 0.0 if self.last_time is None else (cap_time - self.last_time)

        if not target_changed and dt <= 0.0:
            # Duplicate or out-of-order timestamp: emit zero move cleanly.
            out = AimOutput(
                move_x=0,
                move_y=0,
                predicted_x=aim_x,
                predicted_y=aim_y,
                error_x_counts=angle_x * counts_per_deg_x,
                error_y_counts=angle_y * counts_per_deg_y,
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

        gap_reset = (not target_changed) and (dt * 1000.0 > p.reset_gap_ms)
        if target_changed or gap_reset:
            self.target_key = target_key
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
            dt_ms = dt * 1000.0
            cam_dx = 0.0
            cam_dy = 0.0
            snap_uncertain = False

            if p.compensate_self_motion:
                uncommitted_pre = [m for m in self._moves if not m.committed and m.t_sent < cap_time]
                if uncommitted_pre:
                    pred_wx = self.prev_world_x + self.vel_x_deg_s * dt  # type: ignore[operator]
                    pred_wy = self.prev_world_y + self.vel_y_deg_s * dt  # type: ignore[operator]
                    default_k = sum(1 for m in uncommitted_pre if cap_time - m.t_sent >= self.est_lag_s)
                    best_k = default_k
                    best_adj = float("inf")
                    errs: list[float] = []
                    cum_x = 0.0
                    cum_y = 0.0
                    max_single_move = max(math.hypot(m.dx_deg, m.dy_deg) for m in uncommitted_pre)
                    for k in range(len(uncommitted_pre) + 1):
                        wx_k = angle_x + self.cam_visible_x + cum_x
                        wy_k = angle_y + self.cam_visible_y + cum_y
                        err_k = math.hypot(wx_k - pred_wx, wy_k - pred_wy)
                        errs.append(err_k)
                        adj = err_k - 0.05 if k == default_k else err_k
                        if adj < best_adj:
                            best_adj = adj
                            best_k = k
                        if k < len(uncommitted_pre):
                            cum_x += uncommitted_pre[k].dx_deg
                            cum_y += uncommitted_pre[k].dy_deg

                    default_err = errs[default_k]
                    if max_single_move > 0.70 and (default_err - errs[best_k]) > 0.45:
                        snap_uncertain = True
                        if best_k == 0:
                            lb = cap_time - uncommitted_pre[0].t_sent + 0.001
                            if lb > self.est_lag_s:
                                self.est_lag_s = min(0.035, 0.4 * self.est_lag_s + 0.6 * lb)
                        elif best_k == len(uncommitted_pre):
                            ub = max(0.0, cap_time - uncommitted_pre[-1].t_sent - 0.0005)
                            if ub < self.est_lag_s:
                                self.est_lag_s = max(0.0, 0.4 * self.est_lag_s + 0.6 * ub)
                        else:
                            mid = 0.5 * (
                                (cap_time - uncommitted_pre[best_k - 1].t_sent)
                                + (cap_time - uncommitted_pre[best_k].t_sent)
                            )
                            self.est_lag_s = _clamp(0.4 * self.est_lag_s + 0.6 * mid, 0.0, 0.035)
                        commit_count = best_k
                    else:
                        commit_count = default_k

                    for m in uncommitted_pre[:commit_count]:
                        m.committed = True
                        cam_dx += m.dx_deg
                        cam_dy += m.dy_deg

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

            raw_vx = (world_x - self.prev_world_x) / dt  # type: ignore[operator]
            raw_vy = (world_y - self.prev_world_y) / dt  # type: ignore[operator]
            self.prev_world_x = world_x
            self.prev_world_y = world_y

            last_move_mag = math.hypot(cam_dx, cam_dy)
            raw_spd = math.hypot(raw_vx, raw_vy)
            if snap_uncertain or (last_move_mag > 1.2 and raw_spd > 85.0):
                self._vel_samples.clear()
                self.vel_x_deg_s *= 0.5
                self.vel_y_deg_s *= 0.5
            else:
                self._vel_samples.append((cap_time, raw_vx, raw_vy))

            win_s = _clamp(p.velocity_smoothing_ms / 1000.0 * 1.2, 0.025, 0.060)
            recent = [s for s in self._vel_samples if cap_time - s[0] <= win_s]
            if recent:
                num_x = 0.0
                num_y = 0.0
                den = 0.0
                tau_w = max(0.012, win_s * 0.45)
                for ts, svx, svy in recent:
                    wt = math.exp(-(cap_time - ts) / tau_w)
                    num_x += wt * svx
                    num_y += wt * svy
                    den += wt
                if den > 1e-6:
                    cand_vx = num_x / den
                    cand_vy = num_y / den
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

            self.filt_screen_x = self._filter_screen(
                angle_x, self.filt_screen_x, self.vel_x_deg_s, dt, sigma_x, cam_dx  # type: ignore[arg-type]
            )
            self.filt_screen_y = self._filter_screen(
                angle_y, self.filt_screen_y, self.vel_y_deg_s, dt, sigma_y, cam_dy  # type: ignore[arg-type]
            )

            eff_err_x = self.filt_screen_x - inflight_x
            eff_err_y = self.filt_screen_y - inflight_y

            frame_age = _clamp(now - cap_time, 0.0, 0.08)
            if p.prediction_enabled and (p.prediction_frames > 0.0 or frame_age > 0.0):
                ff_dt = dt_eff * p.prediction_scale if p.prediction_frames > 0.0 else 0.0
                extra_frames = max(0.0, p.prediction_frames - 1.0)
                ff_half = 0.5 * ff_dt
                lead_bias_s = max(0.0, frame_age + self.est_lag_s - ff_half)
                horizon_s = min(
                    lead_bias_s + self.dt_ema * extra_frames * p.prediction_scale * 0.15,
                    p.prediction_max_ms / 1000.0,
                )
            else:
                horizon_s = 0.0
                ff_dt = 0.0

        # Noise-aware soft velocity gate: stationary YOLO box jitter never drifts.
        v_noise = 2.8 * math.hypot(sigma_x, sigma_y) / max(0.045, p.velocity_smoothing_ms / 1000.0 * 1.2)
        v_floor = max(2.8, v_noise)
        spd = math.hypot(self.vel_x_deg_s, self.vel_y_deg_s)
        if not p.prediction_enabled or spd <= v_floor:
            vel_scale = 0.0
        elif spd < 2.2 * v_floor:
            vel_scale = (spd - v_floor) / (1.2 * v_floor)
        else:
            vel_scale = 1.0

        vx_eff = self.vel_x_deg_s * vel_scale
        vy_eff = self.vel_y_deg_s * vel_scale

        lead_x = vx_eff * horizon_s
        lead_y = vy_eff * horizon_s
        lead_mag = math.hypot(lead_x, lead_y)
        if lead_mag > p.prediction_max_offset_deg and lead_mag > 0.0:
            s = p.prediction_max_offset_deg / lead_mag
            lead_x *= s
            lead_y *= s

        pred_x = eff_err_x + lead_x
        pred_y = eff_err_y + lead_y

        error_counts_x = pred_x * counts_per_deg_x
        error_counts_y = pred_y * counts_per_deg_y

        err_ang = math.hypot(pred_x, pred_y)
        speed_scale = self._speed_scale(err_ang)
        base_gain = p.smoothing * speed_scale
        if base_gain >= 0.999:
            gain = 1.0
        else:
            ratio_dt = (_clamp(dt_eff, 0.002, 0.035) / (1.0 / 60.0)) ** 0.45
            gain = 1.0 - (1.0 - base_gain) ** ratio_dt

        cmd_cnt_x = (pred_x * gain + vx_eff * ff_dt) * counts_per_deg_x
        cmd_cnt_y = (pred_y * gain + vy_eff * ff_dt) * counts_per_deg_y

        reaction_waiting = (
            p.humanize
            and p.reaction_delay_ms > 0.0
            and self._target_acquired_time is not None
            and (cap_time - self._target_acquired_time) < (p.reaction_delay_ms / 1000.0)
        )
        if p.humanize and p.humanize_jitter > 0.0 and not reaction_waiting:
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

        dz_x = max(p.deadzone_counts, p.deadzone_deg * counts_per_deg_x)
        dz_y = max(p.deadzone_counts, p.deadzone_deg * counts_per_deg_y)
        self._pre_step_pending_x = self.pending_x
        self._pre_step_pending_y = self.pending_y

        if reaction_waiting:
            self.pending_x = 0.0
            self.pending_y = 0.0
            move_x = 0
            move_y = 0
        else:
            if abs(error_counts_x) < dz_x and abs(vx_eff * ff_dt * counts_per_deg_x) < 0.35:
                self.pending_x = 0.0
                move_x = 0
            else:
                if self.pending_x * cmd_cnt_x < 0.0:
                    self.pending_x = 0.0
                self.pending_x += cmd_cnt_x
                move_x = int(math.trunc(self.pending_x))
                if p.max_counts_per_frame > 0.0 and abs(move_x) > int(p.max_counts_per_frame):
                    limit = int(p.max_counts_per_frame)
                    move_x = max(-limit, min(limit, move_x))
                    self.pending_x = 0.0
                else:
                    self.pending_x = _clamp(self.pending_x - move_x, -0.9999, 0.9999)

            if abs(error_counts_y) < dz_y and abs(vy_eff * ff_dt * counts_per_deg_y) < 0.35:
                self.pending_y = 0.0
                move_y = 0
            else:
                if self.pending_y * cmd_cnt_y < 0.0:
                    self.pending_y = 0.0
                self.pending_y += cmd_cnt_y
                move_y = int(math.trunc(self.pending_y))
                if p.max_counts_per_frame > 0.0 and abs(move_y) > int(p.max_counts_per_frame):
                    limit = int(p.max_counts_per_frame)
                    move_y = max(-limit, min(limit, move_y))
                    self.pending_y = 0.0
                else:
                    self.pending_y = _clamp(self.pending_y - move_y, -0.9999, 0.9999)

        dx_deg = move_x / counts_per_deg_x
        dy_deg = move_y / counts_per_deg_y
        self.camera_angle_x += dx_deg
        self.camera_angle_y += dy_deg
        if move_x != 0 or move_y != 0:
            self._moves.append(_MoveEntry(now, dx_deg, dy_deg, False))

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
