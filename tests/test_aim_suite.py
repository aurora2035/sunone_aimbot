"""Offline regression and closed-loop verification suite for sunone_aimbot."""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest

import numpy as np

from logic.aim_engine import AimController, AimParameters
from logic.aim_profile import build_parameters, effective_values
from logic.config_schema import OPTION_SPECS, cast_value
from logic.config_watcher import Config
from logic.game_profiles import match_game_from_window, profile_overrides, resolve_profile, resolve_team_filter
from logic.makcu import (
    CH343_PID,
    CH343_VID,
    MAKCU_DEFAULT_BAUD,
    MAKCU_FALLBACK_BAUD,
    MAKCU_LEGACY_4M_FRAME,
    MakcuConfig,
    MakcuMouse,
    list_candidate_ports,
)
from logic.pipeline import AimPipeline
from logic.target_selector import Candidate, SelectorConfig, TargetSelector
from logic.team_filter import classify_ow2_box, filter_ally_and_viewmodel_indices
from logic.tracking import SimpleTracker


def _run_closed_loop(
    params: AimParameters,
    world_fn,
    fps: float = 60.0,
    duration_s: float = 1.0,
    infer_ms: float = 0.0,
    game_lag_ms: float = 0.0,
    jitter_px: float = 0.0,
    seed: int = 7,
):
    rng = np.random.default_rng(seed)
    ctrl = AimController(params)
    dt = 1.0 / fps
    infer_s = infer_ms / 1000.0
    lag_s = game_lag_ms / 1000.0
    pending: list[tuple[float, float, float]] = []
    cam_x = 0.0
    cam_y = 0.0
    errors: list[float] = []
    peak_err = 0.0
    first_settled_frame: int | None = None

    n = int(duration_s * fps)
    for i in range(n):
        t_cap = i * dt
        still = []
        for vt, dx, dy in pending:
            if vt <= t_cap:
                cam_x += dx
                cam_y += dy
            else:
                still.append((vt, dx, dy))
        pending = still

        wx, wy = world_fn(t_cap)
        rel_x = wx - cam_x
        rel_y = wy - cam_y
        err = math.hypot(rel_x, rel_y)
        errors.append(err)
        if i >= 1:
            peak_err = max(peak_err, err)
        if err < 0.05:
            if first_settled_frame is None:
                first_settled_frame = i
        else:
            first_settled_frame = None

        ox, oy = ctrl.angle_to_pixel_offset(rel_x, rel_y)
        px = params.capture_width / 2.0 + ox + (rng.normal(0.0, jitter_px) if jitter_px > 0 else 0.0)
        py = params.capture_height / 2.0 + oy + (rng.normal(0.0, jitter_px) if jitter_px > 0 else 0.0)

        t_sent = t_cap + infer_s
        out = ctrl.process(px, py, 1, timestamp=t_cap, sent_time=t_sent, active=True)
        pending.append((t_sent + lag_s, out.move_x / ctrl._counts_per_deg_x, out.move_y / ctrl._counts_per_deg_y))

    return errors, first_settled_frame, peak_err


class TestAimEngine(unittest.TestCase):
    def test_cs2_and_ow2_angular_equivalence(self):
        cs2 = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.022, sensitivity=1.0,
            horizontal_fov_deg=106.26, monitor_width=2560, monitor_height=1440,
            capture_width=320, capture_height=320,
        ))
        ow2 = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=3.333333,
            horizontal_fov_deg=106.26, monitor_width=2560, monitor_height=1440,
            capture_width=320, capture_height=320,
        ))
        o1 = cs2.process(240.0, 140.0, 1, timestamp=0.0)
        o2 = ow2.process(240.0, 140.0, 1, timestamp=0.0)
        self.assertAlmostEqual(o1.error_x_deg, o2.error_x_deg, places=5)
        self.assertLessEqual(abs(o1.move_x - o2.move_x), 1)
        self.assertLessEqual(abs(o1.move_y - o2.move_y), 1)

    def test_cs2_4_3_stretched_projection_roundtrip(self):
        ctrl = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.022, sensitivity=1.0,
            horizontal_fov_deg=90.0, aspect_ratio=4.0 / 3.0,
            monitor_width=2560, monitor_height=1440,
            capture_width=320, capture_height=320,
        ))
        # Edge of full 2560x1440 monitor should equal half of 90 deg X and half of 73.74 deg Y.
        ax, ay = ctrl.pixel_offset_to_angle(1280.0, 720.0)
        self.assertAlmostEqual(ax, 45.0, places=3)
        self.assertAlmostEqual(ay, 36.8698976, places=3)
        dx, dy = ctrl.angle_to_pixel_offset(ax, ay)
        self.assertAlmostEqual(dx, 1280.0, places=3)
        self.assertAlmostEqual(dy, 720.0, places=3)

    def test_static_step_convergence_zero_and_high_lag(self):
        cases = [
            ("cs2_6deg_zero_lag", 0.022, 1.0, 106.26, 6.0, 60.0, 0.0, 0.0),
            ("ow2_6deg_zero_lag", 0.0066, 3.0, 103.0, 6.0, 60.0, 0.0, 0.0),
            ("cs2_20deg_zero_lag", 0.022, 1.0, 106.26, 20.0, 60.0, 0.0, 0.0),
            ("ow2_6deg_12ms_lag", 0.0066, 3.0, 103.0, 6.0, 60.0, 6.0, 12.0),
            ("ow2_144hz_18ms_lag", 0.0066, 3.0, 103.0, 6.0, 144.0, 6.0, 18.0),
        ]
        for name, yaw, sens, hfov, deg, fps, infer_ms, lag_ms in cases:
            with self.subTest(name=name):
                p = AimParameters(
                    mode="angular", yaw_deg_per_count=yaw, sensitivity=sens,
                    horizontal_fov_deg=hfov, monitor_width=2560, monitor_height=1440,
                    capture_width=320, capture_height=320,
                )
                errs, settled, _ = _run_closed_loop(
                    p, lambda _t, d=deg: (d, -1.0), fps=fps, duration_s=1.2,
                    infer_ms=infer_ms, game_lag_ms=lag_ms,
                )
                self.assertLess(errs[-1], 0.04, msg=f"{name} final error {errs[-1]:.4f}")
                self.assertIsNotNone(settled, msg=f"{name} never settled < 0.05 deg")

    def test_constant_velocity_and_adad_tracking(self):
        for game, yaw, sens, hfov in [
            ("cs2", 0.022, 1.0, 106.26),
            ("ow2", 0.0066, 3.3333, 103.0),
        ]:
            p = AimParameters(
                mode="angular", yaw_deg_per_count=yaw, sensitivity=sens,
                horizontal_fov_deg=hfov, monitor_width=2560, monitor_height=1440,
                capture_width=320, capture_height=320,
            )
            errs, _, _ = _run_closed_loop(
                p, lambda t: (-2.0 + 22.0 * t, 0.0),
                fps=60.0, duration_s=1.2, infer_ms=5.0, game_lag_ms=6.0, jitter_px=1.2,
            )
            rms = float(np.sqrt(np.mean(np.square(errs[15:]))))
            self.assertLess(rms, 0.50, msg=f"{game} const-vel RMS too high: {rms:.4f}")

        # OW2 ADAD strafe must stay controlled and well below 0.85 deg RMS.
        p_ow = AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=4.0,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=320, capture_height=320,
        )
        def adad(t: float):
            phase = t % 0.44
            x = (-2.64 + 24.0 * phase) if phase < 0.22 else (2.64 - 24.0 * (phase - 0.22))
            return x, 0.3 * math.sin(6.0 * t)

        errs, _, _ = _run_closed_loop(
            p_ow, adad, fps=60.0, duration_s=2.0, infer_ms=6.0, game_lag_ms=8.0, jitter_px=1.2,
        )
        rms = float(np.sqrt(np.mean(np.square(errs[15:]))))
        self.assertLess(rms, 0.75)

    def test_idle_inactive_prevents_pending_windup_and_stale_velocity(self):
        ctrl = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.022, sensitivity=1.0,
            horizontal_fov_deg=106.26, monitor_width=1920, monitor_height=1080,
            capture_width=320, capture_height=320,
        ))
        # Simulate user manually flicking mouse past a target for 15 frames while NOT pressing hotkey.
        for i in range(15):
            out = ctrl.process(260.0 - i * 8.0, 160.0, 1, timestamp=i / 60.0, active=False)
            self.assertEqual((out.move_x, out.move_y), (0, 0))
            self.assertEqual(ctrl.pending_x, 0.0)
            self.assertEqual(ctrl.vel_x_deg_s, 0.0)

        # The instant hotkey is engaged, first move must match raw error with 0 bogus velocity.
        first = ctrl.process(220.0, 160.0, 1, timestamp=15 / 60.0, active=True)
        self.assertEqual(first.velocity_x_deg_s, 0.0)
        self.assertGreater(first.move_x, 0)
        self.assertLess(first.move_x, int(first.error_x_counts) + 1)

    def test_prediction_max_offset_clamps_lead_not_stationary_angle(self):
        ctrl = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.022, sensitivity=1.0,
            horizontal_fov_deg=106.26, monitor_width=1920, monitor_height=1080,
            capture_width=640, capture_height=640,
            prediction_max_offset_deg=3.0, compensate_self_motion=False,
        ))
        # Target at dx=220 px -> ~15 deg. Prediction offset cap 3 deg must NOT clamp the 15 deg target!
        out1 = ctrl.process(540.0, 320.0, 1, timestamp=0.0, active=True)
        self.assertGreater(out1.error_x_deg, 10.0)
        out2 = ctrl.process(540.0, 320.0, 1, timestamp=1.0 / 60.0, active=True)
        self.assertGreater(out2.error_x_deg, 10.0)

    def test_max_counts_per_frame_has_no_integrator_windup(self):
        p = AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=1.0,
            horizontal_fov_deg=103.0, monitor_width=1920, monitor_height=1080,
            capture_width=320, capture_height=320,
            max_counts_per_frame=30.0,
        )
        ctrl = AimController(p)
        cam_x = 0.0
        target_deg = 4.0  # ~606 counts; clipped at 30 counts/frame for >20 frames!
        overshoot_deg = 0.0
        for i in range(45):
            rel = target_deg - cam_x
            ox, _ = ctrl.angle_to_pixel_offset(rel, 0.0)
            out = ctrl.process(160.0 + ox, 160.0, 1, timestamp=i / 60.0, active=True)
            self.assertLessEqual(abs(out.move_x), 30)
            self.assertLess(abs(ctrl.pending_x), 1.0)
            cam_x += out.move_x / ctrl._counts_per_deg_x
            if cam_x > target_deg:
                overshoot_deg = max(overshoot_deg, cam_x - target_deg)
        self.assertLess(abs(target_deg - cam_x), 0.05)
        self.assertLess(overshoot_deg, 0.08)

    def test_rollback_camera_undoes_failed_backend(self):
        ctrl = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.022, sensitivity=1.0,
            horizontal_fov_deg=106.26, monitor_width=1920, monitor_height=1080,
            capture_width=320, capture_height=320,
        ))
        out = ctrl.process(240.0, 160.0, 1, timestamp=0.0, active=True)
        self.assertGreater(out.move_x, 0)
        self.assertEqual(len(ctrl._moves), 1)
        ctrl.rollback_camera(out.move_x, out.move_y)
        self.assertEqual(len(ctrl._moves), 0)
        self.assertAlmostEqual(ctrl.camera_angle_x, 0.0, places=6)


class TestTrackerAndSelector(unittest.TestCase):
    def test_tracker_preserves_id_on_fast_strafe_and_small_head(self):
        tracker = SimpleTracker()
        # Small 14x14 head box jumping 16px per frame (zero overlap!) still stays track 1.
        ids = []
        for i in range(5):
            x = 100.0 + i * 16.0
            res = tracker.update(np.array([[x, 80.0, x + 14.0, 94.0]]), [1], [0.8], i / 60.0)
            ids.append(res[0])
        self.assertEqual(ids, [1, 1, 1, 1, 1])

    def test_selector_prefers_higher_confidence_not_lower(self):
        sel = TargetSelector(SelectorConfig(center_x=160.0, center_y=160.0, capture_width=320, capture_height=320))
        low_conf = Candidate(0, x=200.0, y=160.0, w=30, h=60, cls=0, confidence=0.21, xyxy=(185, 130, 215, 190))
        high_conf = Candidate(1, x=120.0, y=160.0, w=30, h=60, cls=0, confidence=0.92, xyxy=(105, 130, 135, 190))
        chosen = sel.select([low_conf, high_conf], now=1.0)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.index, 1)

    def test_selector_head_anchor_prevents_chest_drop_flicker(self):
        sel = TargetSelector(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
            head_hold_ms=180.0,
        ))
        body = Candidate(0, x=180.0, y=180.0, w=40, h=100, cls=0, confidence=0.9, track_id=7, xyxy=(160, 130, 200, 230))
        head = Candidate(1, x=180.0, y=140.0, w=16, h=16, cls=1, confidence=0.85, track_id=8, xyxy=(172, 132, 188, 148))
        c1 = sel.select([body, head], now=1.0)
        self.assertEqual(c1.aim_part, "head")
        self.assertAlmostEqual(c1.y, 140.0)

        # Next frame: head detector drops out for 1 frame, body shifts slightly right.
        body2 = Candidate(0, x=184.0, y=180.0, w=40, h=100, cls=0, confidence=0.9, track_id=7, xyxy=(164, 130, 204, 230))
        c2 = sel.select([body2], now=1.016)
        self.assertEqual(c2.aim_part, "head")
        self.assertAlmostEqual(c2.x, 184.0, places=1)
        self.assertAlmostEqual(c2.y, 140.0, places=1)

        # After hold window expires, gracefully falls back to body aim.
        c3 = sel.select([body2], now=1.300)
        self.assertEqual(c3.aim_part, "body")

    def test_selector_no_floating_head_steal_and_lock_target(self):
        sel = TargetSelector(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
            lock_target=True,
        ))
        body_a = Candidate(0, x=165.0, y=170.0, w=40, h=90, cls=0, confidence=0.9, track_id=1, xyxy=(145, 125, 185, 215))
        head_a = Candidate(1, x=165.0, y=135.0, w=14, h=14, cls=1, confidence=0.85, track_id=2, xyxy=(158, 128, 172, 142))
        c1 = sel.select([body_a, head_a], now=1.0, aim_active=True)
        self.assertEqual(c1.track_id, 1)

        # A second target crosses closer to crosshair while aim_active & lock_target=True.
        body_b = Candidate(2, x=160.0, y=160.0, w=40, h=90, cls=0, confidence=0.95, track_id=3, xyxy=(140, 115, 180, 205))
        head_b = Candidate(3, x=160.0, y=125.0, w=14, h=14, cls=1, confidence=0.95, track_id=4, xyxy=(153, 118, 167, 132))
        body_a2 = Candidate(0, x=210.0, y=170.0, w=40, h=90, cls=0, confidence=0.9, track_id=1, xyxy=(190, 125, 230, 215))
        c2 = sel.select([body_a2, body_b, head_b], now=1.016, aim_active=True)
        self.assertEqual(c2.track_id, 1)

    def test_pipeline_wires_tracker_required_and_max_gap(self):
        pipe = AimPipeline()
        cfg = SimpleNamespace(
            disable_headshot=False, hideout_targets=False, body_y_offset=0.1,
            AI_conf=0.2, aim_visibility_mode="off", aim_visibility_iou=0.15,
            aim_tracker_required=True, aim_track_max_gap_ms=90.0,
            mouse_lock_target=False, aim_head_hold_ms=180.0, disable_tracker=False,
        )
        # Frame 1: single unconfirmed detection (hits=1) -> rejected when tracker_required=True.
        r1 = pipe.process_detections([[150, 150, 180, 210]], [0], [0.9], 1.0, cfg, 160, 160, 320, 320)
        self.assertIsNone(r1.target)
        # Frame 2: same box -> hits=2 -> accepted!
        r2 = pipe.process_detections([[152, 150, 182, 210]], [0], [0.9], 1.016, cfg, 160, 160, 320, 320)
        self.assertIsNotNone(r2.target)
        self.assertEqual(r2.target.track_id, 1)
        self.assertEqual(pipe.tracker.max_age_ms, 90.0)


class TestProfilesAndSchema(unittest.TestCase):
    def test_window_detection_authoritative_exe_and_localized_fallback(self):
        self.assertEqual(match_game_from_window("Counter-Strike 2", r"C:\Games\cs2.exe"), "cs2")
        self.assertEqual(match_game_from_window("Overwatch", r"D:\Games\Overwatch\_retail_\Overwatch.exe"), "ow2")
        # Browser tab titled Overwatch must NOT trigger ow2 when exe is chrome.exe.
        self.assertIsNone(match_game_from_window("Overwatch 2 Guide - Google Chrome", r"C:\Program Files\Google\Chrome\chrome.exe"))
        # Elevated process blocks exe query -> title fallback supports Chinese & English.
        self.assertEqual(match_game_from_window("守望先锋", ""), "ow2")
        self.assertEqual(match_game_from_window("反恐精英：全球攻势", ""), "cs2")

    def test_cs2_4_3_profile_override_and_schema(self):
        cfg = SimpleNamespace(
            aim_mode="angular", aim_game_profile="auto",
            mouse_sensitivity=2.0, aim_cs2_sensitivity=1.1,
            aim_cs2_horizontal_fov=106.26, aim_cs2_vertical_fov=0.0,
            aim_cs2_aspect="4:3", aim_cs2_vertical_scale=1.0, aim_cs2_counts_scale=1.0,
            aim_ow2_sensitivity=4.0, aim_ow2_horizontal_fov=103.0,
            aim_ow2_vertical_fov=0.0, aim_ow2_vertical_scale=1.0, aim_ow2_counts_scale=1.0,
        )
        p_cs2 = build_parameters(cfg, 2560, 1440, detected_game="cs2")
        self.assertAlmostEqual(p_cs2.horizontal_fov_deg, 90.0)
        self.assertAlmostEqual(p_cs2.aspect_ratio, 4.0 / 3.0)
        self.assertAlmostEqual(p_cs2.sensitivity, 1.1)

        p_ow2 = build_parameters(cfg, 2560, 1440, detected_game="ow2")
        self.assertAlmostEqual(p_ow2.yaw_deg_per_count, 0.0066)
        self.assertAlmostEqual(p_ow2.sensitivity, 4.0)
        self.assertEqual(effective_values(p_ow2)["monitor"], "2560x1440")

        self.assertEqual(cast_value("int", "320.0"), 320)
        self.assertTrue(len(OPTION_SPECS) > 40)

    def test_config_preserves_existing_values_and_ui_fields_exist(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            tmp_cfg = pathlib.Path(td) / "config.ini"
            shutil.copy(root / "config.ini", tmp_cfg)
            c = Config(path=tmp_cfg, window_names_path=root / "window_names.txt")
            self.assertEqual(c.mouse_dpi, 1100)
            self.assertAlmostEqual(c.mouse_sensitivity, 3.0)
            self.assertTrue(c.hideout_targets)
            self.assertEqual(c.aim_mode, "angular")
            self.assertEqual(c.aim_game_profile, "auto")

        spec_keys = {opt.lower() for _, opt, _, _ in OPTION_SPECS}
        spec_keys |= {"capture_method", "hotkey_targeting", "detection_size_preset"}
        jsx = (root / "helper_ui" / "src" / "App.jsx").read_text(encoding="utf-8")
        m = re.search(r"const sections = useMemo\(\(\) => \{(.*?)\}, \[", jsx, re.S)
        self.assertIsNotNone(m)
        keys = re.findall(r'key:\s*"([a-z0-9_]+)"', m.group(1))
        missing = [k for k in keys if k not in spec_keys]
        self.assertEqual(missing, [])


class TestDropGraceAndMultiTarget(unittest.TestCase):
    def test_lost_grace_holds_track_and_protects_velocity_loop(self):
        sel = TargetSelector(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
            lost_grace_ms=80.0, switch_delay_ms=120.0, switch_max_radius=0.0,
        ))
        a1 = Candidate(0, x=165.0, y=150.0, w=36, h=80, cls=0, confidence=0.9, track_id=1, xyxy=(147, 110, 183, 190))
        b = Candidate(1, x=250.0, y=150.0, w=36, h=80, cls=0, confidence=0.95, track_id=2, xyxy=(232, 110, 268, 190))
        c1 = sel.select([a1, b], now=1.000, aim_active=True)
        self.assertEqual(c1.track_id, 1)

        # Target 1 drops out for 2 frames (33ms <= 80ms grace): selector holds rather than snapping to distant target 2.
        c_drop = sel.select([b], now=1.033, aim_active=True)
        self.assertIsNone(c_drop)
        self.assertEqual(sel.last_track_id, 1)

        # Target 1 returns within grace window -> stays locked on 1 without losing track ID.
        a2 = Candidate(0, x=170.0, y=150.0, w=36, h=80, cls=0, confidence=0.9, track_id=1, xyxy=(152, 110, 188, 190))
        c_back = sel.select([a2, b], now=1.050, aim_active=True)
        self.assertIsNotNone(c_back)
        self.assertEqual(c_back.track_id, 1)

        # Closed-loop controller retention check under ~10% drops at 60Hz (with realistic lag):
        # Preserving state across <=80ms dropouts avoids velocity wipeout and shrinks mid-frame tracking error.
        params = AimParameters(
            mode="angular", sensitivity=3.0, yaw_deg_per_count=0.0066,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=320, capture_height=320, smoothing=0.65, input_lag_ms=8.0,
        )
        def sim(grace_clear: bool, wfn) -> tuple[float, float]:
            rng = np.random.default_rng(11)
            ctrl = AimController(params)
            cam_x = 0.0
            pending: list[tuple[float, float]] = []
            last_seen = 0.0
            hit_errs = []
            mid_errs = []
            infer_s = 0.004
            lag_s = 0.008
            dt = 1.0 / 60.0
            for i in range(180):
                t = i * dt + float(rng.uniform(-0.0015, 0.0015))
                t_send = t + infer_s
                t_hit = t_send + lag_s
                still = []
                for vt, ddx in pending:
                    if vt <= t:
                        cam_x += ddx
                    else:
                        still.append((vt, ddx))
                pending = still
                wx = wfn(t)
                dropped = (i > 12) and (i % 9 == 0)
                if dropped:
                    if not grace_clear or (t - last_seen) > 0.08:
                        ctrl.clear_target()
                    cam_hit = cam_x + sum(ddx for _, ddx in pending)
                    if i >= 18:
                        hit_errs.append(abs(wfn(t_hit) - cam_hit))
                        mid_errs.append(abs(wfn(t_hit + 0.5 * dt) - cam_hit))
                    continue
                last_seen = t
                dx, _ = ctrl.angle_to_pixel_offset(wx - cam_x, 0.0)
                out = ctrl.process(160.0 + dx, 160.0, 1, timestamp=t, sent_time=t_send, active=True)
                pending.append((t_hit, out.move_x / ctrl._counts_per_deg_x))
                cam_hit = cam_x + sum(ddx for _, ddx in pending)
                if i >= 18:
                    hit_errs.append(abs(wfn(t_hit) - cam_hit))
                    mid_errs.append(abs(wfn(t_hit + 0.5 * dt) - cam_hit))
            return float(np.sqrt(np.mean(np.square(hit_errs)))), float(np.sqrt(np.mean(np.square(mid_errs))))

        c_grace_hit, c_grace_mid = sim(True, lambda t: 25.0 * t)
        c_wipe_hit, c_wipe_mid = sim(False, lambda t: 25.0 * t)
        self.assertLess(c_grace_hit, c_wipe_hit * 0.7)
        self.assertLess(c_grace_mid, c_wipe_mid * 0.5)

        a_grace_hit, a_grace_mid = sim(True, lambda t: 10.0 * math.sin(2.0 * math.pi * 0.9 * t))
        a_wipe_hit, a_wipe_mid = sim(False, lambda t: 10.0 * math.sin(2.0 * math.pi * 0.9 * t))
        self.assertLess(a_grace_hit, a_wipe_hit)
        self.assertLess(a_grace_mid, a_wipe_mid * 0.85)

    def test_sticky_pull_switch_and_hard_lock(self):
        sel = TargetSelector(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
            target_lock_mode="sticky",
        ))
        a = Candidate(0, x=175.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=1, xyxy=(160, 125, 190, 195))
        b = Candidate(1, x=230.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=2, xyxy=(215, 125, 245, 195))
        self.assertEqual(sel.select([a, b], now=1.0, aim_active=True).track_id, 1)

        # Target B passes closer (~0.10 dist) while A is at 0.14 dist -> sticky refuses flicker switch.
        a2 = Candidate(0, x=205.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=1, xyxy=(190, 125, 220, 195))
        b2 = Candidate(1, x=128.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=2, xyxy=(113, 125, 143, 195))
        self.assertEqual(sel.select([a2, b2], now=1.016, aim_active=True).track_id, 1)

        # Player pulls crosshair straight onto target B (dist < 0.085 and A far at > +0.14) -> switches cleanly!
        a3 = Candidate(0, x=235.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=1, xyxy=(220, 125, 250, 195))
        b3 = Candidate(1, x=166.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=2, xyxy=(151, 125, 181, 195))
        self.assertEqual(sel.select([a3, b3], now=1.033, aim_active=True).track_id, 2)

        # In hard mode, pulling onto A does not steal while B stays present.
        sel.update_config(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
            target_lock_mode="hard",
        ))
        b4 = Candidate(1, x=240.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=2, xyxy=(225, 125, 255, 195))
        a4 = Candidate(0, x=162.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=1, xyxy=(147, 125, 177, 195))
        self.assertEqual(sel.select([a4, b4], now=1.050, aim_active=True).track_id, 2)

    def test_post_kill_switch_delay_and_radius_guard(self):
        sel = TargetSelector(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
            lost_grace_ms=40.0, switch_delay_ms=120.0, switch_max_radius=0.30,
        ))
        a = Candidate(0, x=164.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=1, xyxy=(149, 125, 179, 195))
        self.assertEqual(sel.select([a], now=1.000, aim_active=True).track_id, 1)

        # A is eliminated; far enemy B (dist ~0.43 > 0.30) is visible.
        b_far = Candidate(1, x=300.0, y=160.0, w=30, h=70, cls=0, confidence=0.95, track_id=2, xyxy=(285, 125, 315, 195))
        # At +60ms (past grace 40ms, still inside 120ms switch cooldown) -> suppressed.
        self.assertIsNone(sel.select([b_far], now=1.060, aim_active=True))
        # At +150ms (past cooldown), B is still outside switch_max_radius=0.30 -> does not snap across screen.
        self.assertIsNone(sel.select([b_far], now=1.150, aim_active=True))

        # Near enemy C inside radius 0.30 acquires after cooldown.
        c_near = Candidate(2, x=205.0, y=160.0, w=30, h=70, cls=0, confidence=0.9, track_id=3, xyxy=(190, 125, 220, 195))
        chosen = sel.select([b_far, c_near], now=1.166, aim_active=True)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.track_id, 3)


class TestTeamColorAndBoneModes(unittest.TestCase):
    def test_ow2_team_color_filter_handles_blue_clothing_and_suppresses_ally_head(self):
        img = np.full((320, 320, 3), 25, dtype=np.uint8)
        # Enemy at (40, 100, 90, 200): blue torso clothing inside, red outline & overhead red bar.
        img[120:180, 50:80] = (200, 80, 30)  # BGR blue clothes inside torso
        img[100:200, 40:44] = (20, 20, 235)  # Red left outline
        img[100:200, 86:90] = (20, 20, 235)  # Red right outline
        img[84:92, 42:88] = (15, 20, 240)    # Red overhead HP bar

        # Ally at (180, 100, 230, 200): cyan/blue outline & overhead blue tag.
        img[100:200, 180:184] = (240, 190, 25)
        img[100:200, 226:230] = (240, 190, 25)
        img[84:92, 182:228] = (245, 200, 20)

        self.assertEqual(classify_ow2_box(img, [40, 100, 90, 200], "ow2_enemy_red"), "enemy")
        self.assertEqual(classify_ow2_box(img, [180, 100, 230, 200], "ow2_enemy_red"), "ally")

        boxes = [
            [40, 100, 90, 200],    # Enemy body
            [56, 105, 74, 123],    # Enemy head
            [180, 100, 230, 200],  # Ally body
            [196, 105, 214, 123],  # Ally head
        ]
        classes = [0, 1, 0, 1]
        suppressed = filter_ally_and_viewmodel_indices(
            boxes, classes, img, mode="ow2_enemy_red", filter_viewmodel=False
        )
        self.assertEqual(suppressed, {2, 3})

        # Colorblind purple mode
        img_p = np.full((320, 320, 3), 25, dtype=np.uint8)
        img_p[84:92, 42:88] = (230, 25, 220)   # Magenta/purple BGR
        img_p[84:92, 182:228] = (245, 200, 20) # Cyan ally
        self.assertEqual(classify_ow2_box(img_p, [40, 100, 90, 200], "ow2_enemy_purple"), "enemy")
        self.assertEqual(classify_ow2_box(img_p, [180, 100, 230, 200], "ow2_enemy_purple"), "ally")

    def test_cs2_ally_overhead_sky_guard_and_viewmodel_suppression(self):
        img = np.full((320, 320, 3), 30, dtype=np.uint8)
        # Ally at (60, 120, 100, 210) with small cyan-green overhead chevron.
        img[96:108, 72:88] = (210, 235, 30)
        # Enemy in bright uniform blue sky at (200, 120, 240, 210): entire upper sky is uniform saturated blue.
        img[80:130, 180:260] = (235, 160, 20)
        # Bottom-right viewmodel box has no attached head and hugs bottom corner.
        boxes = [
            [60, 120, 100, 210],    # 0: CS2 ally
            [72, 124, 88, 140],     # 1: Ally head
            [200, 120, 240, 210],   # 2: Enemy against blue sky (ratio > 0.65 -> sky guard keeps!)
            [170, 210, 319, 319],   # 3: First-person weapon viewmodel
        ]
        classes = [0, 1, 0, 0]
        suppressed = filter_ally_and_viewmodel_indices(
            boxes, classes, img, mode="cs2_ally_overhead", filter_viewmodel=True
        )
        self.assertEqual(suppressed, {0, 1, 3})

        cfg = SimpleNamespace(aim_game_profile="auto", aim_team_filter="auto")
        self.assertEqual(resolve_team_filter(cfg, "ow2"), "ow2_enemy_red")
        self.assertEqual(resolve_team_filter(cfg, "cs2"), "cs2_ally_overhead")

    def test_bone_modes_head_only_upper_body_and_anchor_width_guard(self):
        # 1. head_only shifts into brow via head_y_offset and estimates head top when head box disappears.
        sel = TargetSelector(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
            bone_mode="head_only", head_y_offset=0.10, head_fallback_y_offset=0.38,
            body_y_offset=0.15, head_hold_ms=180.0,
        ))
        body = Candidate(0, x=180.0, y=180.0, w=40, h=100, cls=0, confidence=0.9, track_id=5, xyxy=(160, 130, 200, 230))
        head = Candidate(1, x=180.0, y=140.0, w=20, h=20, cls=1, confidence=0.9, track_id=6, xyxy=(170, 130, 190, 150))
        c_head = sel.select([body, head], now=1.0)
        self.assertEqual(c_head.aim_part, "head")
        self.assertAlmostEqual(c_head.y, 142.0)  # 140 + 0.10 * 20

        # Sudden weapon arm flare doubles body.w while head drops out -> anchor stabilizes hx near 180.
        body_flared = Candidate(0, x=180.0, y=180.0, w=90, h=100, cls=0, confidence=0.9, track_id=5, xyxy=(135, 130, 225, 230))
        c_anchor = sel.select([body_flared], now=1.02)
        self.assertEqual(c_anchor.aim_part, "head")
        self.assertLess(abs(c_anchor.x - 180.0), 2.0)

        # Fresh body with no head and no anchor -> head_only estimates upper head height (180 - 0.38*100 = 142).
        body_fresh = Candidate(2, x=210.0, y=180.0, w=40, h=100, cls=0, confidence=0.9, track_id=9, xyxy=(190, 130, 230, 230))
        c_est = sel.select([body_fresh], now=2.0)
        self.assertEqual(c_est.aim_part, "head")
        self.assertAlmostEqual(c_est.y, 142.0)

        # 2. upper_body ignores head boxes and exposes true box_y for bScope.
        sel_body = TargetSelector(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
            bone_mode="upper_body", body_y_offset=0.22,
        ))
        c_ub = sel_body.select([body, head], now=1.0)
        self.assertEqual(c_ub.aim_part, "body")
        self.assertAlmostEqual(c_ub.y, 180.0 - 22.0)
        self.assertAlmostEqual(c_ub.box_y, 180.0)


class TestHumanizeAndMouseIntegration(unittest.TestCase):
    def test_humanize_reaction_delay_and_curvature(self):
        params = AimParameters(
            mode="angular", sensitivity=1.5, yaw_deg_per_count=0.022,
            horizontal_fov_deg=106.26, monitor_width=1920, monitor_height=1080,
            capture_width=320, capture_height=320,
            humanize=True, reaction_delay_ms=45.0, humanize_jitter=0.20,
        )
        ctrl = AimController(params)
        # Frames at t=0ms, 16ms, 33ms are within 45ms reaction delay -> 0 counts sent.
        o0 = ctrl.process(240.0, 160.0, 1, timestamp=0.000, active=True)
        o1 = ctrl.process(242.0, 160.0, 1, timestamp=0.016, active=True)
        self.assertEqual((o0.move_x, o0.move_y), (0, 0))
        self.assertEqual((o1.move_x, o1.move_y), (0, 0))
        # At t=50ms (>=45ms), aim engages smoothly with slight non-zero lateral arc.
        o2 = ctrl.process(244.0, 160.0, 1, timestamp=0.050, active=True)
        self.assertGreater(o2.move_x, 0)

    def test_mouse_grace_and_bscope_box_alignment(self):
        # Stub out CV/Win32 heavy runtime modules cleanly for headless integration check.
        saved = {k: sys.modules.get(k) for k in ("logic.visual", "logic.shooting", "logic.platform", "logic.ghub")}
        try:
            fake_visual_mod = ModuleType("logic.visual")
            fake_visual_mod.visuals = SimpleNamespace(
                draw_target_line=lambda *a, **k: None,
                draw_predicted_position=lambda *a, **k: None,
                draw_history_point_add_point=lambda *a, **k: None,
                draw_bScope=lambda *a, **k: None,
            )
            fake_shooting_mod = ModuleType("logic.shooting")
            fake_shooting_mod.shooting = SimpleNamespace(submit=lambda *a, **k: None)
            fake_platform_mod = ModuleType("logic.platform")
            fake_platform_mod.input_backend = SimpleNamespace(
                move_mouse=lambda *a, **k: True,
                is_pressed=lambda *a, **k: False,
            )
            sys.modules["logic.visual"] = fake_visual_mod
            sys.modules["logic.shooting"] = fake_shooting_mod
            sys.modules["logic.platform"] = fake_platform_mod
            sys.modules.pop("logic.mouse", None)

            import logic.mouse as mouse_mod
            from logic.config_watcher import cfg

            m = mouse_mod.MouseThread()
            m.get_shooting_key_state = lambda: True  # simulate held right-click
            orig_auto_shoot = cfg.auto_shoot
            orig_bscope_mult = cfg.bScope_multiplier
            cfg.auto_shoot = True
            cfg.bScope_multiplier = 1.0
            try:
                # Target body centre at crosshair, height=60, aim_y shifted up by 24px (body_y_offset=0.4).
                # Geometric box spans +-20px x +-30px around crosshair -> inside bScope even when aim_y is shifted up!
                cx, cy = m.center_x, m.center_y
                m.process_data({
                    "x": cx, "y": cy - 24.0, "box_x": cx, "box_y": cy,
                    "w": 40.0, "h": 60.0, "cls": 0, "track_id": 1, "timestamp": 10.0,
                })
                self.assertTrue(m.bScope)
                self.assertEqual(m.controller.target_key, 1)

                # Within 80ms grace window: notify_no_target MUST keep controller velocity/target memory intact.
                m.notify_no_target(10.030, grace_ms=80.0)
                self.assertEqual(m.controller.target_key, 1)

                # Beyond grace window: resets cleanly.
                m.notify_no_target(10.120, grace_ms=80.0)
                self.assertIsNone(m.controller.target_key)
            finally:
                cfg.auto_shoot = orig_auto_shoot
                cfg.bScope_multiplier = orig_bscope_mult
        finally:
            sys.modules.pop("logic.mouse", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class _FakeSerial:
    """In-memory mock pyserial stream modeling MAKCU V4 and V1-V3 firmware."""

    def __init__(self, port, baudrate, mode="v4_4m", **_kwargs):
        self.port = port
        self.baudrate = int(baudrate)
        self.mode = mode  # "v4_4m" | "v4_115200" | "legacy_115200" | "quiet" | "broken"
        self.device_baud = MAKCU_DEFAULT_BAUD if mode == "v4_4m" else MAKCU_FALLBACK_BAUD
        self.is_open = True
        self.timeout = 0
        self._rx = bytearray()
        self.sent: list[tuple[int, bytes]] = []
        self.fail_on_move = False

    @property
    def in_waiting(self) -> int:
        return len(self._rx)

    def read(self, n: int = 1) -> bytes:
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False

    def write(self, data: bytes) -> int:
        if self.fail_on_move and data.startswith(b"km.move"):
            raise OSError("Simulated USB disconnect")
        self.sent.append((self.baudrate, bytes(data)))
        if self.mode == "quiet":
            return len(data)

        if self.baudrate != self.device_baud:
            return len(data)

        if data == MAKCU_LEGACY_4M_FRAME and self.mode == "legacy_115200":
            self.device_baud = MAKCU_DEFAULT_BAUD
            return len(data)

        text = data.decode("ascii", errors="ignore").strip()
        if text == "km.version()":
            self._rx.extend(b"km.MAKCU\r\n>>> ")
        elif text == "km.baud(4000000)" and self.mode in {"v4_4m", "v4_115200"}:
            self.device_baud = MAKCU_DEFAULT_BAUD
            self._rx.extend(b">>> ")
        elif text == "km.baud(115200)" and self.mode in {"v4_4m", "v4_115200"}:
            self.device_baud = MAKCU_FALLBACK_BAUD
            self._rx.extend(b">>> ")
        elif text.startswith("km."):
            self._rx.extend(b">>> ")
        return len(data)


class TestMakcuDriverAndIntegration(unittest.TestCase):
    def test_port_scoring_prefers_ch343_and_ignores_bluetooth(self):
        ports = [
            SimpleNamespace(device="COM1", description="Standard Serial over Bluetooth link", hwid="BTHENUM", vid=None, pid=None),
            SimpleNamespace(device="COM4", description="USB-SERIAL CH340", hwid="USB\\VID_1A86&PID_7523", vid=0x1A86, pid=0x7523),
            SimpleNamespace(device="COM7", description="USB-Enhanced-SERIAL CH343", hwid="USB\\VID_1A86&PID_55D3", vid=CH343_VID, pid=CH343_PID),
        ]
        ranked = list_candidate_ports(lambda: ports)
        self.assertEqual([info.device for _, info in ranked], ["COM7", "COM4"])

    def test_baud_negotiation_v4_115200_upgrade_and_legacy_binary_frame(self):
        # 1. Native V4 running at 4,000,000 bps connects immediately.
        ports = [SimpleNamespace(device="COM5", description="CH343", hwid="VID_1A86&PID_55D3", vid=CH343_VID, pid=CH343_PID)]
        dev_v4 = MakcuMouse(
            MakcuConfig(port="auto", baudrate=MAKCU_DEFAULT_BAUD),
            serial_factory=lambda **kw: _FakeSerial(mode="v4_4m", **kw),
            port_lister=lambda: ports,
            auto_connect=True,
        )
        self.assertTrue(dev_v4.is_connected)
        self.assertEqual(dev_v4.connected_port, "COM5")
        self.assertEqual(dev_v4.active_baudrate, MAKCU_DEFAULT_BAUD)
        self.assertIn("MAKCU", dev_v4.firmware_version)

        # 2. V4 starting at 115200 gets probed at 115200 and upgraded cleanly via km.baud(4000000).
        dev_up = MakcuMouse(
            MakcuConfig(port="COM5", baudrate=MAKCU_DEFAULT_BAUD, auto_baud=True),
            serial_factory=lambda **kw: _FakeSerial(mode="v4_115200", **kw),
            auto_connect=True,
        )
        self.assertTrue(dev_up.is_connected)
        self.assertEqual(dev_up.active_baudrate, MAKCU_DEFAULT_BAUD)

        # 3. Legacy V1-V3 firmware ignoring km.baud() switches to 4M via 0xDE 0xAD binary frame.
        dev_leg = MakcuMouse(
            MakcuConfig(port="COM5", baudrate=MAKCU_DEFAULT_BAUD, auto_baud=True),
            serial_factory=lambda **kw: _FakeSerial(mode="legacy_115200", **kw),
            auto_connect=True,
        )
        self.assertTrue(dev_leg.is_connected)
        self.assertEqual(dev_leg.active_baudrate, MAKCU_DEFAULT_BAUD)
        self.assertTrue(any(payload == MAKCU_LEGACY_4M_FRAME for _, payload in dev_leg._serial.sent))

    def test_commands_bit16_vs_8bit_split_and_disconnect_safety(self):
        fake_holder: list[_FakeSerial] = []

        def make_serial(**kw):
            s = _FakeSerial(mode="v4_4m", **kw)
            fake_holder.append(s)
            return s

        dev = MakcuMouse(
            MakcuConfig(port="COM3", baudrate=MAKCU_DEFAULT_BAUD, bit16_move=True),
            serial_factory=make_serial,
            auto_connect=True,
        )
        fake = fake_holder[-1]
        fake.sent.clear()

        self.assertTrue(dev.move(0, 0))
        self.assertEqual(fake.sent, [])

        self.assertTrue(dev.move(280, -190))
        self.assertTrue(dev.press("left"))
        self.assertTrue(dev.release("left"))
        self.assertEqual(
            [p for _, p in fake.sent],
            [b"km.move(280,-190)\r\n", b"km.left(1)\r\n", b"km.left(0)\r\n"],
        )

        # Legacy 8-bit chunking splits deltas > 127 cleanly.
        dev.update_config(MakcuConfig(port="COM3", baudrate=MAKCU_DEFAULT_BAUD, bit16_move=False))
        dev.connect(force=True)
        fake = fake_holder[-1]
        fake.sent.clear()
        self.assertTrue(dev.move(300, -10))
        self.assertEqual(
            [p for _, p in fake.sent],
            [b"km.move(127,-10)\r\n", b"km.move(127,0)\r\n", b"km.move(46,0)\r\n"],
        )

        # Simulated disconnect fails safely instead of raising unhandled error.
        fake.fail_on_move = True
        self.assertFalse(dev.move(10, 5))
        self.assertFalse(dev.is_connected)

    def test_mouse_thread_routes_makcu_and_never_falls_back_to_sendinput(self):
        saved = {k: sys.modules.get(k) for k in ("logic.visual", "logic.shooting", "logic.platform", "logic.ghub")}
        try:
            fallback_moves: list[tuple[int, int]] = []
            fake_visual_mod = ModuleType("logic.visual")
            fake_visual_mod.visuals = SimpleNamespace(
                draw_target_line=lambda *a, **k: None,
                draw_predicted_position=lambda *a, **k: None,
                draw_history_point_add_point=lambda *a, **k: None,
                draw_bScope=lambda *a, **k: None,
            )
            fake_shooting_mod = ModuleType("logic.shooting")
            fake_shooting_mod.shooting = SimpleNamespace(submit=lambda *a, **k: None)
            fake_platform_mod = ModuleType("logic.platform")
            fake_platform_mod.input_backend = SimpleNamespace(
                move_mouse=lambda dx, dy: fallback_moves.append((dx, dy)) or True,
                is_pressed=lambda *a, **k: False,
            )
            sys.modules["logic.visual"] = fake_visual_mod
            sys.modules["logic.shooting"] = fake_shooting_mod
            sys.modules["logic.platform"] = fake_platform_mod
            sys.modules.pop("logic.mouse", None)

            import logic.mouse as mouse_mod
            from logic.config_watcher import cfg

            m = mouse_mod.MouseThread()
            m.get_shooting_key_state = lambda: True

            fake_ser = _FakeSerial(port="COM6", baudrate=MAKCU_DEFAULT_BAUD, mode="v4_4m")
            fake_dev = MakcuMouse(
                MakcuConfig(port="COM6", baudrate=MAKCU_DEFAULT_BAUD, reconnect=False),
                serial_factory=lambda **kw: fake_ser,
                auto_connect=True,
            )
            fake_ser.sent.clear()

            orig_flags = (cfg.makcu_move, cfg.mouse_ghub, cfg.arduino_move, cfg.mouse_rzr)
            cfg.makcu_move = True
            cfg.mouse_ghub = False
            cfg.arduino_move = False
            cfg.mouse_rzr = False
            m.makcu = fake_dev
            try:
                cx, cy = m.center_x, m.center_y
                out = m.process_data({
                    "x": cx + 50.0, "y": cy, "box_x": cx + 50.0, "box_y": cy,
                    "w": 40.0, "h": 60.0, "cls": 0, "track_id": 1, "timestamp": 20.0,
                })
                self.assertGreater(out.move_x, 0)
                self.assertEqual(fallback_moves, [])
                self.assertTrue(any(p.startswith(b"km.move(") for _, p in fake_ser.sent))

                # If MAKCU disconnects mid-match, MouseThread MUST NOT fall back to Win32 SendInput
                # and must rollback camera angle.
                fake_ser.fail_on_move = True
                prev_cam_x = m.controller.camera_angle_x
                out2 = m.process_data({
                    "x": cx + 60.0, "y": cy, "box_x": cx + 60.0, "box_y": cy,
                    "w": 40.0, "h": 60.0, "cls": 0, "track_id": 1, "timestamp": 20.016,
                })
                self.assertGreater(out2.move_x, 0)
                self.assertEqual(fallback_moves, [])
                self.assertAlmostEqual(m.controller.camera_angle_x, prev_cam_x, places=6)
            finally:
                cfg.makcu_move, cfg.mouse_ghub, cfg.arduino_move, cfg.mouse_rzr = orig_flags
        finally:
            sys.modules.pop("logic.mouse", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class _StrictEolSerial(_FakeSerial):
    def __init__(self, required_eol=b"\r", short_write_bytes=None, **kw):
        super().__init__(**kw)
        self.required_eol = required_eol
        self.short_write_bytes = short_write_bytes

    def write(self, data: bytes) -> int:
        if self.short_write_bytes is not None and data.startswith(b"km.move"):
            return self.short_write_bytes
        self.sent.append((self.baudrate, bytes(data)))
        if self.mode == "quiet" or not data.endswith(self.required_eol):
            return len(data)
        text = data.decode("ascii", errors="ignore").strip()
        if text == "km.version()":
            self._rx.extend(b"km.MAKCU\r\n>>> ")
        elif text.startswith("km."):
            self._rx.extend(b">>> ")
        return len(data)


class TestAuditRegressionFixes(unittest.TestCase):
    def test_makcu_auto_port_rejects_quiet_unverified_and_handles_short_write_eol_rx(self):
        ports = [SimpleNamespace(device="COM9", description="USB-SERIAL CH340", hwid="VID_1A86&PID_7523", vid=0x1A86, pid=0x7523)]

        # 1. port='auto' must refuse silent/unresponsive CH340 devices instead of false-connecting.
        dev_auto = MakcuMouse(
            MakcuConfig(port="auto", baudrate=MAKCU_DEFAULT_BAUD),
            serial_factory=lambda **kw: _FakeSerial(mode="quiet", **kw),
            port_lister=lambda: ports,
            auto_connect=True,
        )
        self.assertFalse(dev_auto.is_connected)
        self.assertIsNone(dev_auto.connected_port)

        # 2. Explicit COM port still allows custom quiet firmware fallback.
        dev_quiet = MakcuMouse(
            MakcuConfig(port="COM9", baudrate=MAKCU_DEFAULT_BAUD, auto_baud=False),
            serial_factory=lambda **kw: _FakeSerial(mode="quiet", **kw),
            auto_connect=True,
        )
        self.assertTrue(dev_quiet.is_connected)
        self.assertEqual(dev_quiet.connected_port, "COM9")
        dev_quiet.close()

        # 3. line_ending='auto' probes CR fallback when device rejects CRLF, and caches CR.
        holder: list[_StrictEolSerial] = []
        dev_eol = MakcuMouse(
            MakcuConfig(port="COM5", baudrate=MAKCU_DEFAULT_BAUD, auto_baud=False, line_ending="auto"),
            serial_factory=lambda **kw: (holder.append(_StrictEolSerial(required_eol=b"\r", mode="v4_4m", **kw)) or holder[-1]),
            auto_connect=True,
        )
        self.assertTrue(dev_eol.is_connected)
        ser = holder[-1]
        ser.sent.clear()
        self.assertTrue(dev_eol.move(5, -3))
        self.assertEqual([p for _, p in ser.sent], [b"km.move(5,-3)\r"])

        # 4. Updating line_ending resets cooldown so immediate reconnect succeeds cleanly.
        self.assertTrue(dev_eol.update_config(MakcuConfig(port="COM5", baudrate=MAKCU_DEFAULT_BAUD, auto_baud=False, line_ending="lf")))
        self.assertEqual(dev_eol._last_connect_attempt, 0.0)
        self.assertFalse(dev_eol.is_connected)

        # 5. Reconnect with normal firmware verifies periodic RX drain & short-write disconnection.
        holder2: list[_StrictEolSerial] = []
        dev_io = MakcuMouse(
            MakcuConfig(port="COM5", baudrate=MAKCU_DEFAULT_BAUD, auto_baud=False, line_ending="crlf"),
            serial_factory=lambda **kw: (holder2.append(_StrictEolSerial(required_eol=b"\r\n", mode="v4_4m", **kw)) or holder2[-1]),
            auto_connect=True,
        )
        ser2 = holder2[-1]
        for _ in range(28):
            self.assertTrue(dev_io.move(1, 0))
        self.assertLessEqual(ser2.in_waiting, 32)
        ser2.short_write_bytes = 4
        self.assertFalse(dev_io.move(10, 10))
        self.assertFalse(dev_io.is_connected)

    def test_shooting_tracks_backend_and_press_failure(self):
        saved = {k: sys.modules.get(k) for k in ("logic.platform", "logic.makcu", "logic.ghub", "logic.arduino", "logic.shooting")}
        try:
            events: list[str] = []
            fake_makcu = SimpleNamespace(
                is_connected=True,
                _allow_press=False,
                press=lambda btn="left": (events.append(f"makcu_press:{btn}") or fake_makcu._allow_press) if fake_makcu._allow_press else (events.append("makcu_press_fail") and False),
                release=lambda btn="left": (events.append(f"makcu_release:{btn}") or True),
            )
            fake_platform_mod = ModuleType("logic.platform")
            fake_platform_mod.input_backend = SimpleNamespace(
                left_down=lambda: (events.append("native_press") or True),
                left_up=lambda: (events.append("native_release") or True),
            )
            fake_makcu_mod = ModuleType("logic.makcu")
            fake_makcu_mod.get_makcu = lambda *a, **k: fake_makcu

            sys.modules["logic.platform"] = fake_platform_mod
            sys.modules["logic.makcu"] = fake_makcu_mod
            sys.modules.pop("logic.shooting", None)

            from logic.config_watcher import cfg
            orig = (cfg.mouse_auto_aim, cfg.auto_shoot, cfg.triggerbot, cfg.makcu_shoot, cfg.mouse_ghub, cfg.mouse_rzr, cfg.arduino_shoot)
            cfg.mouse_auto_aim = False
            cfg.auto_shoot = True
            cfg.triggerbot = True
            cfg.makcu_shoot = True
            cfg.mouse_ghub = False
            cfg.mouse_rzr = False
            cfg.arduino_shoot = False

            import logic.shooting as shooting_mod
            sh = shooting_mod.shooting
            try:
                # 1. Failed MAKCU press must not lock button_pressed=True.
                sh.shoot(True, True)
                self.assertFalse(sh.button_pressed)
                self.assertIn("makcu_press_fail", events)

                # 2. Once MAKCU succeeds, press succeeds and remembers makcu backend.
                fake_makcu._allow_press = True
                sh.shoot(True, True)
                self.assertTrue(sh.button_pressed)
                self.assertEqual(sh._pressed_backend, "makcu")

                # 3. Switching config off MAKCU before stopping must STILL release MAKCU, not native!
                cfg.makcu_shoot = False
                sh.shoot(False, False)
                self.assertFalse(sh.button_pressed)
                self.assertEqual(events[-1], "makcu_release:left")
                self.assertNotIn("native_release", events)

                # 4. stop() releases held button on exit.
                sh.shoot(True, True)
                self.assertTrue(sh.button_pressed)
                sh.stop()
                self.assertEqual(events[-1], "native_release")
            finally:
                sh.stop()
                cfg.mouse_auto_aim, cfg.auto_shoot, cfg.triggerbot, cfg.makcu_shoot, cfg.mouse_ghub, cfg.mouse_rzr, cfg.arduino_shoot = orig
        finally:
            sys.modules.pop("logic.shooting", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_rollback_camera_preserves_subpixel_pending_remainder(self):
        ctrl = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.022, sensitivity=1.0,
            horizontal_fov_deg=106.26, monitor_width=1920, monitor_height=1080,
            capture_width=320, capture_height=320,
        ))
        # Frame 1 establishes track_id=1.
        out1 = ctrl.process(175.0, 160.0, 1, timestamp=0.0, active=True)
        self.assertGreater(out1.move_x, 0)
        # Frame 2 starts with accumulated fractional remainder; backend send fails on large step.
        ctrl.pending_x = 0.2047
        ctrl.pending_y = -0.15
        prev_cam_x = ctrl.camera_angle_x
        out2 = ctrl.process(260.0, 160.0, 1, timestamp=1.0 / 60.0, active=True)
        self.assertGreater(out2.move_x, 20)
        ctrl.rollback_camera(out2.move_x, out2.move_y)
        self.assertAlmostEqual(ctrl.pending_x, 0.2047, places=6)
        self.assertAlmostEqual(ctrl.pending_y, -0.15, places=6)
        self.assertAlmostEqual(ctrl.camera_angle_x, prev_cam_x, places=6)

    def test_selector_keeps_isolated_peeking_head_even_when_distant_body_exists(self):
        sel = TargetSelector(SelectorConfig(center_x=160.0, center_y=160.0, capture_width=320, capture_height=320))
        far_body = Candidate(0, x=280.0, y=160.0, w=36, h=90, cls=0, confidence=0.92, track_id=1, xyxy=(262, 115, 298, 205))
        peeking_head = Candidate(1, x=160.0, y=150.0, w=16, h=16, cls=1, confidence=0.88, track_id=2, xyxy=(152, 142, 168, 158))
        chosen = sel.select([far_body, peeking_head], now=1.0)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.index, 1)
        self.assertEqual(chosen.aim_part, "head")

    def test_team_filter_upper_edge_head_and_isolated_ally_head(self):
        img = np.full((320, 320, 3), 30, dtype=np.uint8)
        # Ally 1: cyan overhead above chest-cropped body whose head centre hcy=118 is above by1=120.
        img[90:104, 150:170] = (210, 235, 30)
        # Ally 2: isolated head at (60, 120, 76, 136) with no body detection, cyan overhead chevron above.
        img[92:106, 56:80] = (210, 235, 30)
        # Isolated enemy head against neutral background at (250, 120, 266, 136).
        boxes = [
            [140, 120, 180, 220],  # 0: Ally body cropped at neck
            [152, 110, 168, 126],  # 1: Ally head slightly above by1
            [60, 120, 76, 136],    # 2: Isolated ally head
            [250, 120, 266, 136],  # 3: Isolated neutral/enemy peeking head
        ]
        classes = [0, 1, 1, 1]
        suppressed = filter_ally_and_viewmodel_indices(
            boxes, classes, img, mode="cs2_ally_overhead", filter_viewmodel=False
        )
        self.assertEqual(suppressed, {0, 1, 2})

    def test_pipeline_disable_tracker_keeps_stable_fallback_id_across_box_reorder(self):
        pipe = AimPipeline()
        cfg_nt = SimpleNamespace(
            disable_headshot=False, hideout_targets=False, body_y_offset=0.1,
            AI_conf=0.2, aim_visibility_mode="off", aim_visibility_iou=0.15,
            aim_tracker_required=False, aim_track_max_gap_ms=150.0,
            mouse_lock_target=False, aim_head_hold_ms=180.0, disable_tracker=True,
        )
        # Frame 1: target A is index 0, decoy B is index 1.
        r1 = pipe.process_detections([[152, 140, 180, 200], [260, 140, 290, 200]], [0, 0], [0.9, 0.85], 1.0, cfg_nt, 160, 160, 320, 320)
        # Frame 2: detector shuffles output order so A moves from index 0 to index 1.
        r2 = pipe.process_detections([[260, 140, 290, 200], [154, 140, 182, 200]], [0, 0], [0.85, 0.9], 1.016, cfg_nt, 160, 160, 320, 320)
        self.assertIsNotNone(r1.target)
        self.assertIsNotNone(r2.target)
        self.assertEqual(r1.target.track_id, r2.target.track_id)

    def test_checks_rejects_conflicting_shoot_backends_and_capture_queue_preserves_timestamp(self):
        import queue
        import threading
        import time

        # 1. checks.Warnings() flags simultaneous arduino_shoot + makcu_shoot.
        saved = {k: sys.modules.get(k) for k in ("torch", "logic.checks", "cv2", "mss", "screeninfo", "logic.capture")}
        try:
            fake_torch = ModuleType("torch")
            fake_torch.cuda = SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
            fake_torch.version = SimpleNamespace(cuda=None)
            sys.modules["torch"] = fake_torch
            sys.modules.pop("logic.checks", None)

            import logic.checks as checks_mod
            from logic.config_watcher import cfg

            orig = (
                cfg.arduino_shoot, cfg.makcu_shoot, cfg.arduino_move, cfg.makcu_move,
                cfg.mouse_ghub, cfg.mouse_rzr, cfg.capture_fps, cfg.show_window,
            )
            try:
                cfg.arduino_move = False
                cfg.makcu_move = False
                cfg.mouse_ghub = False
                cfg.mouse_rzr = False
                cfg.arduino_shoot = True
                cfg.makcu_shoot = True
                cfg.capture_fps = 60
                cfg.show_window = False
                with self.assertRaises(ValueError):
                    checks_mod.Warnings()
            finally:
                (
                    cfg.arduino_shoot, cfg.makcu_shoot, cfg.arduino_move, cfg.makcu_move,
                    cfg.mouse_ghub, cfg.mouse_rzr, cfg.capture_fps, cfg.show_window,
                ) = orig

            # 2. Capture queue mode preserves original publish timestamp instead of dequeue time.
            sys.modules["cv2"] = ModuleType("cv2")
            sys.modules["mss"] = ModuleType("mss")
            fake_screeninfo = ModuleType("screeninfo")
            fake_screeninfo.get_monitors = lambda: []
            sys.modules["screeninfo"] = fake_screeninfo
            fake_cap = ModuleType("logic.capture")

            cap_spec = (pathlib.Path(__file__).resolve().parent.parent / "logic" / "capture.py").read_text(encoding="utf-8")
            # Evaluate Capture class cleanly by stubbing top-level singleton instantiation lines.
            ns: dict = {}
            head = cap_spec.split("\ncapture = Capture()")[0]
            exec(compile(head, "logic/capture.py", "exec"), ns)
            CaptureCls = ns["Capture"]

            c = object.__new__(CaptureCls)
            c.running = True
            c._publish_mode = "queue"
            c.frame_queue = queue.Queue(maxsize=2)
            c._frame_lock = threading.Lock()
            c._frame_cond = threading.Condition(c._frame_lock)
            c._latest_frame = None
            c._latest_frame_id = 0
            c._latest_frame_time = None
            c._latest_frame_shape = None
            c._last_frame_id = 0
            c._capture_times = []

            dummy_frame = np.zeros((16, 16, 3), dtype=np.uint8)
            before = time.perf_counter()
            c._publish_frame(dummy_frame)
            after_pub = time.perf_counter()
            time.sleep(0.03)
            out_frame, out_ts = c.get_frame_with_time()
            self.assertIsNotNone(out_frame)
            self.assertIsNotNone(out_ts)
            self.assertGreaterEqual(out_ts, before)
            self.assertLessEqual(out_ts, after_pub + 0.002)
        finally:
            sys.modules.pop("logic.checks", None)
            sys.modules.pop("logic.capture", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_ghub_detects_silent_ioctl_drop_and_falls_back_to_sendinput(self):
        saved = sys.modules.get("logic.ghub")
        try:
            sys.modules.pop("logic.ghub", None)
            ghub_path = pathlib.Path(__file__).resolve().parent.parent / "logic" / "ghub.py"
            ghub_spec = ghub_path.read_text(encoding="utf-8")
            ns: dict = {"__file__": str(ghub_path)}
            head = ghub_spec.split("\ngHub = GhubMouse()")[0]
            exec(compile(head, "logic/ghub.py", "exec"), ns)
            GhubMouseCls = ns["GhubMouse"]

            moves_sent: list[tuple[int, int]] = []
            closed_count = [0]

            class _FakeFunc:
                def __init__(self, fn):
                    self._fn = fn
                    self.argtypes = []
                    self.restype = None

                def __call__(self, *args):
                    return self._fn(*args)

            class _FakeDll:
                def __init__(self, cursor_moves: bool):
                    self._cursor_moves = cursor_moves
                    self._cur_x = 500
                    self.mouse_open = _FakeFunc(lambda: 1)
                    self.moveR = _FakeFunc(self._do_move)
                    self.press = _FakeFunc(lambda k: 1)
                    self.release = _FakeFunc(lambda: 1)
                    self.mouse_close = _FakeFunc(lambda: closed_count.__setitem__(0, closed_count[0] + 1) or 1)

                def _do_move(self, dx, dy):
                    moves_sent.append((int(dx), int(dy)))
                    if self._cursor_moves:
                        self._cur_x += int(dx)
                    return 1

            # Case A: LGHUB 2026.x returns mouse_open()=1 and moveR()=1, but cursor doesn't move -> fallback SendInput!
            fake_broken = _FakeDll(cursor_moves=False)
            ns["CDLL"] = lambda *_a, **_kw: fake_broken

            def _fake_get_cursor(pt_ptr):
                pt_obj = pt_ptr._obj
                pt_obj.x = fake_broken._cur_x
                pt_obj.y = 500
                return 1

            ns["windll"] = SimpleNamespace(user32=SimpleNamespace(GetCursorPos=_fake_get_cursor))
            dev_broken = GhubMouseCls(verify_move=True)
            self.assertEqual(dev_broken.gmok, 0)
            self.assertTrue(dev_broken.ioctl_dropped)
            self.assertEqual(closed_count[0], 1)

            # Case B: Legacy compatible LGHUB actually moves cursor -> stays gmok=1 and restores pointer!
            moves_sent.clear()
            fake_ok = _FakeDll(cursor_moves=True)
            ns["CDLL"] = lambda *_a, **_kw: fake_ok
            ns["windll"] = SimpleNamespace(user32=SimpleNamespace(GetCursorPos=lambda pt_ptr: (
                setattr(pt_ptr._obj, "x", fake_ok._cur_x) or setattr(pt_ptr._obj, "y", 500) or 1
            )))
            dev_ok = GhubMouseCls(verify_move=True)
            self.assertEqual(dev_ok.gmok, 1)
            self.assertFalse(dev_ok.ioctl_dropped)
            self.assertEqual(fake_ok._cur_x, 500)
            self.assertEqual(len(moves_sent), 2)
        finally:
            sys.modules.pop("logic.ghub", None)
            if saved is not None:
                sys.modules["logic.ghub"] = saved

    def test_window_title_and_exe_skips_self_pid_and_uses_sendmessagetimeout_fallback(self):
        import ctypes
        import os
        from unittest.mock import patch
        import logic.game_profiles as gp

        class _FakeFn:
            def __init__(self, fn):
                self._fn = fn
                self.argtypes = []
                self.restype = None

            def __call__(self, *args):
                return self._fn(*args)

        target_pid = [os.getpid()]
        open_calls = []
        close_calls = []
        smt_calls = []
        fake_exe = [""]

        def _get_tid_pid(hwnd, pid_ptr):
            pid_ptr._obj.value = target_pid[0]
            return 1

        def _open_proc(access, inherit, pid):
            open_calls.append(pid)
            return 42 if fake_exe[0] else 0

        def _query_img(handle, flags, buf, size_ptr):
            buf.value = fake_exe[0]
            return 1 if fake_exe[0] else 0

        def _close_handle(handle):
            close_calls.append(handle)
            return 1

        def _send_msg_timeout(hwnd, msg, wparam, buf, flags, timeout_ms, out_ptr):
            smt_calls.append((hwnd, msg, flags, timeout_ms))
            buf.value = "Counter-Strike 2"
            out_ptr._obj.value = len("Counter-Strike 2")
            return 1

        fake_windll = SimpleNamespace(
            user32=SimpleNamespace(
                GetForegroundWindow=_FakeFn(lambda: 1234),
                GetWindowThreadProcessId=_FakeFn(_get_tid_pid),
                SendMessageTimeoutW=_FakeFn(_send_msg_timeout),
            ),
            kernel32=SimpleNamespace(
                OpenProcess=_FakeFn(_open_proc),
                QueryFullProcessImageNameW=_FakeFn(_query_img),
                CloseHandle=_FakeFn(_close_handle),
            ),
        )

        with patch.object(gp.platform, "system", return_value="Windows"), patch.object(
            gp.ctypes, "windll", fake_windll, create=True
        ):
            # Case A: Self PID -> immediate skip, zero OpenProcess / SendMessageTimeoutW calls
            target_pid[0] = os.getpid()
            self.assertEqual(gp._window_title_and_exe(), ("", ""))
            self.assertEqual(open_calls, [])
            self.assertEqual(smt_calls, [])

            # Case B: Foreign elevated PID (OpenProcess=0) -> non-blocking SendMessageTimeoutW fallback
            target_pid[0] = os.getpid() + 9999
            fake_exe[0] = ""
            title, exe = gp._window_title_and_exe()
            self.assertEqual((title, exe), ("Counter-Strike 2", ""))
            self.assertEqual(len(smt_calls), 1)
            self.assertEqual(smt_calls[0][1:], (0x000D, 0x0002, 40))
            self.assertEqual(gp.match_game_from_window(title, exe), "cs2")

            # Case C: Foreign readable PID -> exe resolved, Handle closed, SendMessageTimeoutW skipped
            fake_exe[0] = r"C:\Games\Overwatch.exe"
            title, exe = gp._window_title_and_exe()
            self.assertEqual((title, exe), ("", r"C:\Games\Overwatch.exe"))
            self.assertEqual(close_calls, [42])
            self.assertEqual(len(smt_calls), 1)
            self.assertEqual(gp.match_game_from_window(title, exe), "ow2")

    def test_aim_controller_survives_sensitivity_mismatch_high_lag_and_box_jitter(self):
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.022,
            sensitivity=3.0,
            horizontal_fov_deg=106.26,
            monitor_width=2560,
            monitor_height=1440,
            capture_width=320,
            capture_height=320,
            smoothing=0.65,
            input_lag_ms=8.0,
        )
        # 1. 2.0x sensitivity/ADS zoom mismatch + 28ms real pipeline lag: must self-attenuate and settle < 0.25 deg.
        for ratio, lag_ms in ((1.5, 28.0), (2.0, 28.0), (3.33, 28.0), (1.0, 40.0), (0.5, 28.0)):
            ctrl = AimController(p)
            dt = 1.0 / 60.0
            cam_hist = [(0.0, 0.0)]
            cam_true = 0.0
            errs = []
            for f in range(90):
                t_cap = f * dt
                t_sent = t_cap + 0.012
                vis_cam = 0.0
                for ts, c in cam_hist:
                    if t_cap - ts >= lag_ms / 1000.0:
                        vis_cam = c
                err = 4.0 - vis_cam
                ox, _ = ctrl.angle_to_pixel_offset(err, 0.0)
                out = ctrl.process(160.0 + ox, 160.0, 1, timestamp=t_cap, sent_time=t_sent, active=True)
                cam_true += (out.move_x / ctrl._counts_per_deg_x) * ratio
                cam_hist.append((t_sent, cam_true))
                errs.append(abs(err))
            self.assertLess(errs[-1], 0.25, msg=f"Failed to settle for ratio={ratio} lag={lag_ms}: errs={errs[-5:]}")
            if ratio >= 1.5:
                self.assertGreater(ctrl.eff_gain_scale, 1.15)

        # 2. Stationary target with 2.5px YOLO box noise under 28ms lag must stay calm near center.
        rng = np.random.default_rng(123)
        ctrl = AimController(p)
        cam_hist = [(0.0, 0.0)]
        cam_true = 0.0
        late_errs = []
        for f in range(90):
            t_cap = f / 60.0
            t_sent = t_cap + 0.012
            vis_cam = 0.0
            for ts, c in cam_hist:
                if t_cap - ts >= 0.028:
                    vis_cam = c
            err = 4.0 - vis_cam
            ox, _ = ctrl.angle_to_pixel_offset(err, 0.0)
            out = ctrl.process(160.0 + ox + float(rng.normal(0.0, 2.5)), 160.0, 1, timestamp=t_cap, sent_time=t_sent, active=True)
            cam_true += out.move_x / ctrl._counts_per_deg_x
            cam_hist.append((t_sent, cam_true))
            if f >= 50:
                late_errs.append(abs(err))
        self.assertLess(max(late_errs), 0.35)

    def test_selector_bridges_body_head_dropouts_without_stall(self):
        sel = TargetSelector(SelectorConfig(
            center_x=160.0,
            center_y=160.0,
            capture_width=320,
            capture_height=320,
            lost_grace_ms=80.0,
            switch_delay_ms=120.0,
            head_hold_ms=180.0,
        ))
        body = Candidate(0, x=180.0, y=180.0, w=40, h=100, cls=0, confidence=0.9, track_id=10, xyxy=(160, 130, 200, 230))
        head = Candidate(1, x=180.0, y=140.0, w=16, h=16, cls=1, confidence=0.9, track_id=20, xyxy=(172, 132, 188, 148))
        c1 = sel.select([body, head], now=1.000, aim_active=True)
        self.assertIsNotNone(c1)
        self.assertEqual(c1.track_id, 10)

        # Body flickers out leaving only the already-attached head (track_id=20): must keep locking immediately!
        c2 = sel.select([head], now=1.016, aim_active=True)
        self.assertIsNotNone(c2)
        self.assertEqual(c2.track_id, 20)

        # Body returns even with head flickering out (using head anchor): still stays locked cleanly!
        c3 = sel.select([body], now=1.033, aim_active=True)
        self.assertIsNotNone(c3)
        self.assertEqual(c3.track_id, 10)

    def test_cs2_green_overhead_top_clip_and_small_distant_ally(self):
        from logic.team_filter import filter_ally_and_viewmodel_with_reasons

        img = np.full((320, 320, 3), 25, dtype=np.uint8)
        # 0: Distant CS2 teammate (bh=46) with small 5-pixel bright-green chevron (hue~125)
        img[85:86, 56:61] = (30, 240, 45)
        # 1: Close CS2 teammate clipped at top capture boundary y1=2 with chest HUD icon inside upper torso
        img[14:22, 145:160] = (30, 245, 70)
        # 2: Enemy wearing muted olive/camo green jacket -> low saturation diff/maxc must NOT be flagged as ally!
        img[120:190, 230:270] = (42, 74, 46)

        boxes = [
            [50.0, 95.0, 68.0, 141.0],
            [120.0, 2.0, 185.0, 150.0],
            [230.0, 120.0, 270.0, 200.0],
        ]
        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, [0, 0, 0], img, mode="cs2_ally_overhead", filter_viewmodel=False
        )
        self.assertEqual(reasons, {0: "ally", 1: "ally"})

    def test_ow2_noise_tolerance_and_generic_ally_auto_fallback(self):
        from logic.team_filter import filter_ally_and_viewmodel_with_reasons

        # Even uncalibrated foreground window resolves auto -> generic_ally (never silently disables protection).
        cfg_auto = SimpleNamespace(aim_game_profile="auto", aim_team_filter="auto")
        self.assertEqual(resolve_team_filter(cfg_auto, None), "generic_ally")

        img = np.full((320, 320, 3), 25, dtype=np.uint8)
        # Ally with strong cyan overhead healthbar + noisy red edge sparks at feet (e_edge=12 > old veto 4!)
        img[82:90, 45:85] = (245, 200, 20)
        img[185:189, 44:47] = (20, 20, 240)
        # Neutral training dummy (grey/white) should remain untouched in generic_ally mode.
        img[110:190, 200:240] = (180, 180, 180)

        boxes = [
            [42.0, 96.0, 88.0, 192.0],
            [200.0, 110.0, 240.0, 190.0],
        ]
        self.assertEqual(classify_ow2_box(img, boxes[0], "ow2_enemy_red"), "ally")
        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, [0, 0], img, mode="generic_ally", filter_viewmodel=False
        )
        self.assertEqual(reasons, {0: "ally"})

    def test_ally_fragment_adjacent_head_owner_and_occlusion_guard(self):
        from logic.team_filter import filter_ally_and_viewmodel_with_reasons

        img = np.full((320, 320, 3), 25, dtype=np.uint8)
        # Left: Foreground large ally (40, 50, 130, 230) with cyan overhead nameplate
        img[34:44, 50:120] = (245, 200, 20)
        # Right adjacent enemy (132, 95, 172, 205) with red overhead HP bar
        img[78:86, 136:168] = (20, 20, 245)

        boxes = [
            [40.0, 50.0, 130.0, 230.0],   # 0: Large ally body
            [74.0, 56.0, 96.0, 78.0],     # 1: Ally head
            [48.0, 135.0, 108.0, 222.0],  # 2: Nested lower-torso split fragment inside ally (headless/no top tag)
            [78.0, 106.0, 104.0, 168.0],  # 3: Small red-tinted enemy completely blocked behind ally torso (no exposed head)
            [132.0, 95.0, 172.0, 205.0],  # 4: Adjacent real enemy body
            [144.0, 100.0, 160.0, 116.0], # 5: Adjacent real enemy head (must stay!)
        ]
        # Give box 3 slight red tint right above box 3 (y=96..102, clear of box 2's top y=135)
        img[96:102, 82:100] = (20, 20, 245)
        classes = [0, 1, 0, 0, 0, 1]
        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, classes, img, mode="ow2_enemy_red", filter_viewmodel=False, ignore_ally_occluded=True
        )
        self.assertEqual(reasons, {0: "ally", 1: "ally", 2: "ally_fragment", 3: "ally_occluded"})

        # If a partially occluded enemy exposes a head outside the foreground ally torso, keep it!
        img_peek = img.copy()
        img_peek[38:46, 114:146] = (20, 20, 245)
        boxes_peek = boxes + [
            [102.0, 54.0, 144.0, 180.0],  # 6: Partially behind ally right shoulder, right half exposed
            [122.0, 56.0, 138.0, 72.0],   # 7: Exposed enemy head outside ally x2=130 (Wait: center=130; push to 128..142)
        ]
        boxes_peek[-1] = [128.0, 56.0, 144.0, 72.0]  # center=136 > ally x2=130
        reasons_peek = filter_ally_and_viewmodel_with_reasons(
            boxes_peek, classes + [0, 1], img_peek, mode="ow2_enemy_red", filter_viewmodel=False, ignore_ally_occluded=True
        )
        self.assertNotIn(6, reasons_peek)
        self.assertNotIn(7, reasons_peek)

    def test_pipeline_ally_memory_suppresses_blink_and_yields_to_enemy_color(self):
        pipe = AimPipeline()
        cfg_ow = SimpleNamespace(
            disable_headshot=False, hideout_targets=False, body_y_offset=0.1,
            AI_conf=0.2, aim_visibility_mode="off", aim_visibility_iou=0.15,
            aim_tracker_required=False, aim_track_max_gap_ms=150.0,
            mouse_lock_target=False, aim_head_hold_ms=180.0, disable_tracker=False,
            aim_game_profile="ow2", aim_team_filter="auto", aim_filter_viewmodel=False,
            aim_ignore_ally_occluded=True,
        )

        # Frame 1 & 2: Teammate moves right with clear cyan overhead bar -> suppressed, never enters tracker.
        img1 = np.full((320, 320, 3), 25, dtype=np.uint8)
        img1[84:92, 94:136] = (245, 200, 20)
        r1 = pipe.process_detections([[90, 98, 140, 200]], [0], [0.9], 1.000, cfg_ow, 160, 160, 320, 320, image_bgr=img1, detected_game="ow2")
        self.assertIsNone(r1.target)
        self.assertEqual(len(r1.boxes_xyxy), 0)
        self.assertEqual(r1.suppressed_reasons, ["ally"])
        self.assertEqual(pipe.tracker.tracks, [])

        img2 = np.full((320, 320, 3), 25, dtype=np.uint8)
        img2[84:92, 102:144] = (245, 200, 20)
        r2 = pipe.process_detections([[98, 98, 148, 200]], [0], [0.9], 1.016, cfg_ow, 160, 160, 320, 320, image_bgr=img2, detected_game="ow2")
        self.assertIsNone(r2.target)
        self.assertEqual(r2.suppressed_reasons, ["ally"])

        # Frame 3: Overhead cyan tag blinks out completely (neutral gray) -> AllyMemory suppresses cleanly!
        img_blink = np.full((320, 320, 3), 25, dtype=np.uint8)
        r3 = pipe.process_detections([[106, 98, 156, 200]], [0], [0.9], 1.033, cfg_ow, 160, 160, 320, 320, image_bgr=img_blink, detected_game="ow2")
        self.assertIsNone(r3.target)
        self.assertEqual(len(r3.boxes_xyxy), 0)
        self.assertEqual(r3.suppressed_reasons, ["ally_memory"])

        # Frame 4: An actual red-outlined enemy now appears at that spot -> immediately evicts memory & targets enemy!
        img_enemy = np.full((320, 320, 3), 25, dtype=np.uint8)
        img_enemy[84:92, 110:152] = (20, 20, 245)
        r4 = pipe.process_detections([[106, 98, 156, 200]], [0], [0.9], 1.050, cfg_ow, 160, 160, 320, 320, image_bgr=img_enemy, detected_game="ow2")
        self.assertIsNotNone(r4.target)
        self.assertEqual(len(r4.boxes_xyxy), 1)
        self.assertEqual(r4.suppressed_reasons, [])

    def test_poll_game_profile_keeps_active_game_when_debug_window_focused(self):
        from unittest.mock import patch

        saved = {k: sys.modules.get(k) for k in ("logic.visual", "logic.shooting", "logic.platform", "logic.ghub")}
        try:
            fake_visual_mod = ModuleType("logic.visual")
            fake_visual_mod.visuals = SimpleNamespace(
                draw_target_line=lambda *a, **k: None,
                draw_predicted_position=lambda *a, **k: None,
                draw_history_point_add_point=lambda *a, **k: None,
                draw_bScope=lambda *a, **k: None,
            )
            fake_shooting_mod = ModuleType("logic.shooting")
            fake_shooting_mod.shooting = SimpleNamespace(submit=lambda *a, **k: None)
            fake_platform_mod = ModuleType("logic.platform")
            fake_platform_mod.input_backend = SimpleNamespace(
                move_mouse=lambda *a, **k: True,
                is_pressed=lambda *a, **k: False,
            )
            sys.modules["logic.visual"] = fake_visual_mod
            sys.modules["logic.shooting"] = fake_shooting_mod
            sys.modules["logic.platform"] = fake_platform_mod
            sys.modules.pop("logic.mouse", None)

            import logic.mouse as mouse_mod
            from logic.config_watcher import cfg

            orig_profile = cfg.aim_game_profile
            cfg.aim_game_profile = "auto"
            try:
                with patch.object(mouse_mod, "detect_foreground_game", return_value="cs2"), patch.object(
                    mouse_mod, "detect_foreground_game_state", return_value=(None, True)
                ):
                    m = mouse_mod.MouseThread()
                    self.assertEqual(m.detected_game, "cs2")
                    m.poll_game_profile(force=True)
                    # Focusing our own debug window must NOT drop active CS2 ally filter!
                    self.assertEqual(m.detected_game, "cs2")

                with patch.object(mouse_mod, "detect_foreground_game_state", return_value=("ow2", False)):
                    m.poll_game_profile(force=True)
                    self.assertEqual(m.detected_game, "ow2")
            finally:
                cfg.aim_game_profile = orig_profile
        finally:
            sys.modules.pop("logic.mouse", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_strict_hold_lock_tracks_single_enemy_without_jumping_and_releases(self):
        sel = TargetSelector(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
            target_lock_mode="sticky", lost_grace_ms=40.0, head_hold_ms=180.0,
        ))

        # 1. Press CapsLock with Enemy A (track_id=1) closest to crosshair, Enemy B (track_id=2) nearby.
        a1 = Candidate(0, x=172.0, y=160.0, w=34, h=80, cls=0, confidence=0.92, track_id=1, xyxy=(155, 120, 189, 200))
        a1_head = Candidate(1, x=172.0, y=132.0, w=14, h=14, cls=1, confidence=0.90, track_id=11, xyxy=(165, 125, 179, 139))
        b1 = Candidate(2, x=232.0, y=160.0, w=34, h=80, cls=0, confidence=0.95, track_id=2, xyxy=(215, 120, 249, 200))
        c1 = sel.select([a1, a1_head, b1], now=1.000, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c1)
        self.assertEqual(c1.track_id, 1)
        lock_id = c1.lock_id
        self.assertIsNotNone(lock_id)

        # 2. Enemy B crosses right onto the crosshair while Enemy A moves aside -> strict hold stays on Enemy A!
        a2 = Candidate(0, x=250.0, y=160.0, w=34, h=80, cls=0, confidence=0.88, track_id=1, xyxy=(233, 120, 267, 200))
        b2 = Candidate(1, x=160.0, y=160.0, w=34, h=80, cls=0, confidence=0.98, track_id=2, xyxy=(143, 120, 177, 200))
        c2 = sel.select([a2, b2], now=1.020, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c2)
        self.assertEqual(c2.track_id, 1)
        self.assertEqual(c2.lock_id, lock_id)

        # 3. Enemy A vanishes for 180ms (>40ms lost_grace_ms) while B is centered -> MUST return None, never snap to B.
        self.assertIsNone(sel.select([b2], now=1.200, aim_active=True, strict_lock=True))

        # 4. Enemy A reappears nearby with a brand-new tracker ID=99 while B sits on crosshair -> spatial re-acquire recovers A!
        a4 = Candidate(0, x=255.0, y=160.0, w=34, h=80, cls=0, confidence=0.90, track_id=99, xyxy=(238, 120, 272, 200))
        c4 = sel.select([a4, b2], now=1.220, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c4)
        self.assertEqual(c4.track_id, 99)
        self.assertEqual(c4.lock_id, lock_id)

        # 5. Even if forbidden Enemy B walks right near A's old anchor while A is absent, B is blocked cleanly.
        b_hijack = Candidate(0, x=255.0, y=160.0, w=34, h=80, cls=0, confidence=0.95, track_id=2, xyxy=(238, 120, 272, 200))
        self.assertIsNone(sel.select([b_hijack], now=1.240, aim_active=True, strict_lock=True))

        # 6. Release hold key -> lock state clears completely; next hold acquires closest target cleanly (Enemy B).
        sel.select([a4, b2], now=1.260, aim_active=False, strict_lock=False)
        c6 = sel.select([b2], now=1.280, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c6)
        self.assertEqual(c6.track_id, 2)

        # 7. Also holds single enemy cleanly when tracker is disabled (track_id=None) during continuous motion.
        sel_no_tr = TargetSelector(SelectorConfig(
            center_x=160.0, center_y=160.0, capture_width=320, capture_height=320,
        ))
        na1 = Candidate(0, x=170.0, y=160.0, w=32, h=76, cls=0, confidence=0.9, track_id=None, xyxy=(154, 122, 186, 198))
        nb1 = Candidate(1, x=116.0, y=160.0, w=32, h=76, cls=0, confidence=0.95, track_id=None, xyxy=(100, 122, 132, 198))
        pick1 = sel_no_tr.select([na1, nb1], now=2.000, aim_active=True, strict_lock=True)
        self.assertIsNotNone(pick1)
        self.assertAlmostEqual(pick1.x, 170.0, delta=1.0)
        # Next frames: A moves right while B walks straight onto the crosshair center (160, 160).
        na2 = Candidate(0, x=182.0, y=160.0, w=32, h=76, cls=0, confidence=0.9, track_id=None, xyxy=(166, 122, 198, 198))
        nb2 = Candidate(1, x=138.0, y=160.0, w=32, h=76, cls=0, confidence=0.96, track_id=None, xyxy=(122, 122, 154, 198))
        pick2 = sel_no_tr.select([na2, nb2], now=2.016, aim_active=True, strict_lock=True)
        self.assertIsNotNone(pick2)
        self.assertAlmostEqual(pick2.x, 182.0, delta=1.0)

        na3 = Candidate(0, x=194.0, y=160.0, w=32, h=76, cls=0, confidence=0.9, track_id=None, xyxy=(178, 122, 210, 198))
        nb3 = Candidate(1, x=160.0, y=160.0, w=32, h=76, cls=0, confidence=0.99, track_id=None, xyxy=(144, 122, 176, 198))
        pick3 = sel_no_tr.select([na3, nb3], now=2.032, aim_active=True, strict_lock=True)
        self.assertIsNotNone(pick3)
        self.assertAlmostEqual(pick3.x, 194.0, delta=1.0)
        # A disappears leaving only B -> holds None.
        self.assertIsNone(sel_no_tr.select([nb3], now=2.048, aim_active=True, strict_lock=True))

    def test_hotkey_lock_track_capslock_activates_aim_and_releases_cleanly(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        root = pathlib.Path(__file__).resolve().parent.parent
        c_real = Config(path=root / "config.ini", window_names_path=root / "window_names.txt")
        self.assertTrue(c_real.mouse_auto_aim)
        self.assertTrue(getattr(c_real, "aim_always_lock_track", True))
        self.assertNotIn(str(c_real.hotkey_lock_track or ""), ("", "None"))
        self.assertGreaterEqual(len(c_real.hotkey_lock_track_list), 1)
        self.assertIn(c_real.hotkey_lock_track, c_real.hotkey_lock_track_list)
        self.assertNotIn(str(getattr(c_real, "hotkey_switch_target", "") or ""), ("", "None"))
        self.assertGreaterEqual(len(getattr(c_real, "hotkey_switch_target_list", [])), 1)
        self.assertIn(c_real.hotkey_switch_target, c_real.hotkey_switch_target_list)
        self.assertEqual(c_real.hotkey_targeting, "None")
        self.assertEqual(c_real.hotkey_targeting_list, [])
        self.assertAlmostEqual(c_real.aim_ow2_sensitivity, 15.0)

        saved = {
            k: sys.modules.get(k)
            for k in (
                "logic.visual", "logic.shooting", "logic.platform",
                "logic.ghub", "logic.mouse", "logic.hotkeys_watcher", "logic.frame_parser",
            )
        }
        try:
            pressed_keys: set[str] = set()
            moves: list[tuple[int, int]] = []
            shoot_calls: list[tuple[bool, bool]] = []

            fake_visual_mod = ModuleType("logic.visual")
            fake_visual_mod.visuals = SimpleNamespace(
                draw_target_line=lambda *a, **k: None,
                draw_predicted_position=lambda *a, **k: None,
                draw_history_point_add_point=lambda *a, **k: None,
                draw_bScope=lambda *a, **k: None,
                draw_helpers=lambda *a, **k: None,
                clear=lambda *a, **k: None,
            )
            fake_shooting_mod = ModuleType("logic.shooting")
            fake_shooting_mod.shooting = SimpleNamespace(
                submit=lambda bscope, active: shoot_calls.append((bool(bscope), bool(active)))
            )
            fake_platform_mod = ModuleType("logic.platform")
            fake_platform_mod.input_backend = SimpleNamespace(
                move_mouse=lambda dx, dy: moves.append((int(dx), int(dy))) or True,
                is_pressed=lambda key_name: key_name in pressed_keys,
            )
            fake_hw_mod = ModuleType("logic.hotkeys_watcher")
            fake_hw_mod.hotkeys_watcher = SimpleNamespace(clss=[0, 1])

            sys.modules["logic.visual"] = fake_visual_mod
            sys.modules["logic.shooting"] = fake_shooting_mod
            sys.modules["logic.platform"] = fake_platform_mod
            sys.modules["logic.hotkeys_watcher"] = fake_hw_mod
            sys.modules.pop("logic.mouse", None)
            sys.modules.pop("logic.frame_parser", None)

            import logic.mouse as mouse_mod
            from logic.config_watcher import cfg
            import logic.frame_parser as fp_mod

            orig_vals = (
                cfg.hotkey_lock_track, list(getattr(cfg, "hotkey_lock_track_list", [])),
                cfg.hotkey_targeting, list(getattr(cfg, "hotkey_targeting_list", [])),
                cfg.mouse_auto_aim, cfg.mouse_ghub, cfg.makcu_move, cfg.arduino_move, cfg.mouse_rzr,
                cfg.auto_shoot, cfg.triggerbot, cfg.show_window, cfg.show_overlay,
                cfg.aim_game_profile, cfg.aim_tracker_required,
                cfg.detection_window_width, cfg.detection_window_height,
            )
            try:
                cfg.hotkey_lock_track = "CapsLock"
                cfg.hotkey_lock_track_list = ["CapsLock"]
                cfg.hotkey_targeting = "RightMouseButton"
                cfg.hotkey_targeting_list = ["RightMouseButton"]
                cfg.mouse_auto_aim = False
                cfg.mouse_ghub = False
                cfg.makcu_move = False
                cfg.arduino_move = False
                cfg.mouse_rzr = False
                cfg.auto_shoot = False
                cfg.triggerbot = False
                cfg.show_window = False
                cfg.show_overlay = False
                cfg.aim_game_profile = "off"
                cfg.aim_tracker_required = False
                cfg.detection_window_width = 320
                cfg.detection_window_height = 320

                with patch.object(mouse_mod, "detect_foreground_game_state", return_value=(None, False)):
                    m = mouse_mod.MouseThread()
                    m._capture_size = (320, 320)
                    m.update_settings()
                    mouse_mod.mouse = m
                    parser = fp_mod.FrameParser()

                    det_a = SimpleNamespace(xyxy=np.array([[185.0, 120.0, 225.0, 210.0], [245.0, 120.0, 285.0, 210.0]], dtype=np.float32),
                                            class_id=np.array([0, 0], dtype=np.int64),
                                            confidence=np.array([0.92, 0.95], dtype=np.float32))

                    # Idle (nothing held): must NOT move mouse.
                    parser.parse(det_a, timestamp=10.000)
                    self.assertFalse(m.is_lock_track_active())
                    self.assertFalse(m.is_aim_active())
                    self.assertEqual(moves, [])

                    # Hold CapsLock (RightMouseButton still released): activates lock-track movement without firing.
                    pressed_keys.add("CapsLock")
                    self.assertTrue(m.is_lock_track_active())
                    self.assertTrue(m.is_aim_active())
                    t1 = parser.parse(det_a, timestamp=10.016)
                    self.assertIsNotNone(t1)
                    first_lock_id = getattr(t1, "lock_id", None)
                    self.assertIsNotNone(first_lock_id)
                    self.assertGreater(len(moves), 0)
                    self.assertEqual(moves[-1][0] > 0, True)
                    self.assertEqual(shoot_calls[-1][1], False)

                    # Frame 2: Enemy B rushes dead-center (160, 165) while Enemy A shifts right to ~225 -> stays locked on A (+dx)!
                    moves.clear()
                    det_b_cross = SimpleNamespace(
                        xyxy=np.array([[205.0, 120.0, 245.0, 210.0], [140.0, 120.0, 180.0, 210.0]], dtype=np.float32),
                        class_id=np.array([0, 0], dtype=np.int64),
                        confidence=np.array([0.90, 0.99], dtype=np.float32),
                    )
                    t2 = parser.parse(det_b_cross, timestamp=10.032)
                    self.assertIsNotNone(t2)
                    self.assertEqual(t2.lock_id, first_lock_id)
                    self.assertGreater(t2.x, 200.0)
                    self.assertTrue(len(moves) > 0 and moves[-1][0] > 0)

                    # Frame 3: Locked Enemy A drops out, only Enemy B remains on crosshair while CapsLock still held -> holds still!
                    moves.clear()
                    det_only_b = SimpleNamespace(
                        xyxy=np.array([[140.0, 120.0, 180.0, 210.0]], dtype=np.float32),
                        class_id=np.array([0], dtype=np.int64),
                        confidence=np.array([0.99], dtype=np.float32),
                    )
                    t3 = parser.parse(det_only_b, timestamp=10.048)
                    self.assertIsNone(t3)
                    self.assertEqual(moves, [])

                    # Release CapsLock -> stops locking & resets lock immediately; next press picks current Enemy B!
                    pressed_keys.discard("CapsLock")
                    moves.clear()
                    t4 = parser.parse(det_only_b, timestamp=10.064)
                    self.assertEqual(moves, [])
                    self.assertIsNone(parser.pipeline.selector._hold_lock)
                    self.assertIsNone(m.controller.target_key)

                    pressed_keys.add("CapsLock")
                    t5 = parser.parse(det_only_b, timestamp=10.080)
                    self.assertIsNotNone(t5)
                    self.assertAlmostEqual(t5.x, 160.0, delta=5.0)
            finally:
                (
                    cfg.hotkey_lock_track, cfg.hotkey_lock_track_list,
                    cfg.hotkey_targeting, cfg.hotkey_targeting_list,
                    cfg.mouse_auto_aim, cfg.mouse_ghub, cfg.makcu_move, cfg.arduino_move, cfg.mouse_rzr,
                    cfg.auto_shoot, cfg.triggerbot, cfg.show_window, cfg.show_overlay,
                    cfg.aim_game_profile, cfg.aim_tracker_required,
                    cfg.detection_window_width, cfg.detection_window_height,
                ) = orig_vals
        finally:
            sys.modules.pop("logic.frame_parser", None)
            sys.modules.pop("logic.mouse", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        # Verify helper_api snapshot & save roundtrip on an isolated temporary config copy.
        import helper_api
        with tempfile.TemporaryDirectory() as td:
            tmp_cfg = pathlib.Path(td) / "config.ini"
            shutil.copy(root / "config.ini", tmp_cfg)
            with patch.object(helper_api, "CONFIG_PATH", tmp_cfg):
                snap1 = helper_api._snapshot_config()
                self.assertTrue(snap1["mouse_auto_aim"])
                self.assertEqual(snap1["hotkey_lock_track"], c_real.hotkey_lock_track_list)
                self.assertEqual(snap1["hotkey_switch_target"], c_real.hotkey_switch_target_list)
                self.assertEqual(snap1["hotkey_targeting"], [])
                helper_api._save_config_field("hotkey_lock_track", ["LeftAlt", "CapsLock"])
                helper_api._save_config_field("hotkey_switch_target", ["X2MouseButton", "Tab"])
                snap2 = helper_api._snapshot_config()
                self.assertEqual(snap2["hotkey_lock_track"], ["LeftAlt", "CapsLock"])
                self.assertEqual(snap2["hotkey_switch_target"], ["X2MouseButton", "Tab"])

    def test_session_diag_records_lock_track_events_and_screenshots_cleanly(self):
        import json
        from unittest.mock import patch

        from logic.session_diag import SessionDiagRecorder, session_diag

        self.assertFalse(session_diag.enabled)

        root = pathlib.Path(__file__).resolve().parent.parent
        pressed_keys = set()
        moves = []

        saved = {
            k: sys.modules.get(k)
            for k in (
                "logic.visual",
                "logic.shooting",
                "logic.platform",
                "logic.hotkeys_watcher",
                "logic.frame_parser",
                "logic.mouse",
            )
        }
        try:
            fake_visual_mod = ModuleType("logic.visual")
            fake_visual_mod.visuals = SimpleNamespace(
                draw_target_line=lambda *a, **kw: None,
                draw_predicted_position=lambda *a, **kw: None,
                draw_history_point_add_point=lambda *a, **kw: None,
                draw_bScope=lambda *a, **kw: None,
                draw_helpers=lambda *a, **kw: None,
                draw_speed=lambda *a, **kw: None,
                clear=lambda *a, **kw: None,
            )
            fake_shooting_mod = ModuleType("logic.shooting")
            fake_shooting_mod.shooting = SimpleNamespace(submit=lambda *a, **kw: None)
            fake_platform_mod = ModuleType("logic.platform")
            fake_platform_mod.IS_WINDOWS = False

            class _FakeInput:
                mode = "win32"
                last_dispatch_info = {}

                @staticmethod
                def move_mouse(dx, dy):
                    moves.append((int(dx), int(dy)))
                    _FakeInput.last_dispatch_info = {
                        "backend": "win32_mouse_event",
                        "x": int(dx),
                        "y": int(dy),
                        "dispatched": True,
                    }
                    return True

                @staticmethod
                def is_pressed(key_name):
                    return key_name in pressed_keys

            fake_platform_mod.input_backend = _FakeInput()
            fake_hw_mod = ModuleType("logic.hotkeys_watcher")
            fake_hw_mod.hotkeys_watcher = SimpleNamespace(clss=[0, 1])

            sys.modules["logic.visual"] = fake_visual_mod
            sys.modules["logic.shooting"] = fake_shooting_mod
            sys.modules["logic.platform"] = fake_platform_mod
            sys.modules["logic.hotkeys_watcher"] = fake_hw_mod
            sys.modules.pop("logic.mouse", None)
            sys.modules.pop("logic.frame_parser", None)

            import logic.mouse as mouse_mod
            from logic.config_watcher import cfg
            import logic.frame_parser as fp_mod

            orig_vals = (
                cfg.hotkey_lock_track,
                list(getattr(cfg, "hotkey_lock_track_list", [])),
                cfg.hotkey_targeting,
                list(getattr(cfg, "hotkey_targeting_list", [])),
                cfg.mouse_auto_aim,
                cfg.mouse_ghub,
                cfg.makcu_move,
                cfg.arduino_move,
                cfg.mouse_rzr,
                cfg.auto_shoot,
                cfg.triggerbot,
                cfg.show_window,
                cfg.show_overlay,
                cfg.aim_game_profile,
                cfg.aim_tracker_required,
                cfg.circle_capture,
                cfg.detection_window_width,
                cfg.detection_window_height,
            )
            with tempfile.TemporaryDirectory() as td:
                try:
                    cfg.hotkey_lock_track = "CapsLock"
                    cfg.hotkey_lock_track_list = ["CapsLock"]
                    cfg.hotkey_targeting = "RightMouseButton"
                    cfg.hotkey_targeting_list = ["RightMouseButton"]
                    cfg.mouse_auto_aim = False
                    cfg.mouse_ghub = False
                    cfg.makcu_move = False
                    cfg.arduino_move = False
                    cfg.mouse_rzr = False
                    cfg.auto_shoot = False
                    cfg.triggerbot = False
                    cfg.show_window = False
                    cfg.show_overlay = False
                    cfg.aim_game_profile = "off"
                    cfg.aim_tracker_required = False
                    cfg.circle_capture = False
                    cfg.detection_window_width = 320
                    cfg.detection_window_height = 320

                    with (
                        patch.object(mouse_mod, "detect_foreground_game", return_value=None),
                        patch.object(mouse_mod, "detect_foreground_game_state", return_value=(None, False)),
                    ):
                        m = mouse_mod.MouseThread()
                        mouse_mod.mouse = m
                        parser = fp_mod.FrameParser()

                        img = np.zeros((320, 320, 3), dtype=np.uint8)
                        # Red enemy figure on the right, green ally figure on the left (BGR).
                        img[110:210, 200:240] = (30, 30, 220)
                        img[120:210, 30:70] = (40, 200, 40)

                        run_dir = session_diag.enable(base_dir=td, cfg=cfg, capture=None, mouse=m, max_shots=20)
                        self.assertIsNotNone(run_dir)
                        try:
                            det_right = SimpleNamespace(
                                xyxy=np.array([[200.0, 110.0, 240.0, 210.0]], dtype=np.float32),
                                class_id=np.array([0], dtype=np.int64),
                                confidence=np.array([0.92], dtype=np.float32),
                            )
                            det_ally_only = SimpleNamespace(
                                xyxy=np.array([[30.0, 120.0, 70.0, 210.0]], dtype=np.float32),
                                class_id=np.array([0], dtype=np.int64),
                                confidence=np.array([0.88], dtype=np.float32),
                            )

                            # Frame 1: pre-trigger frame before CapsLock
                            parser.parse(det_right, timestamp=20.000, image=img)

                            # Frame 2: hold CapsLock -> horizontal rightward movement & screenshot
                            pressed_keys.add("CapsLock")
                            parser.parse(det_right, timestamp=20.016, image=img)
                            self.assertTrue(len(moves) > 0 and moves[-1][0] > 0)

                            # Frame 3: enemy disappears and only ally remains while CapsLock held
                            parser.parse(det_ally_only, timestamp=20.032, image=img)

                            # Frame 4: release CapsLock -> finalizes segment + release shot
                            pressed_keys.discard("CapsLock")
                            parser.parse(det_ally_only, timestamp=20.048, image=img)
                        finally:
                            session_diag.stop(timeout=2.0)

                        self.assertFalse(session_diag.enabled)
                        self.assertTrue((run_dir / "session_info.json").is_file())
                        self.assertTrue((run_dir / "events.jsonl").is_file())
                        self.assertTrue((run_dir / "summary.txt").is_file())

                        summary_text = (run_dir / "summary.txt").read_text(encoding="utf-8")
                        self.assertIn("[seg_001]", summary_text)
                        self.assertIn("horiz_only=", summary_text)

                        events = [
                            json.loads(line)
                            for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
                            if line.strip()
                        ]
                        phases = [ev.get("phase") for ev in events]
                        self.assertIn("pre_trigger", phases)
                        self.assertIn("press_start", phases)
                        self.assertIn("active", phases)
                        self.assertIn("release", phases)
                        self.assertIn("seg_summary", phases)

                        active_ev = next(ev for ev in events if ev.get("phase") == "active")
                        self.assertIsNotNone(active_ev.get("controller"))
                        self.assertGreater(active_ev["controller"]["move_x"], 0)
                        self.assertEqual(active_ev["dispatch"]["backend"], "win32_mouse_event")
                        self.assertTrue(active_ev["dispatch"]["dispatched"])
                        sup_events = [ev for ev in events if ev.get("suppressed")]
                        self.assertTrue(len(sup_events) >= 1)
                        self.assertEqual(sup_events[0]["suppressed"][0]["reason"], "ally")

                        jpgs = sorted((run_dir / "frames").glob("*.jpg"))
                        names = [p.name for p in jpgs]
                        self.assertTrue(any(n.endswith("_start.jpg") for n in names), names)
                        self.assertTrue(any(n.endswith("_start_raw.jpg") for n in names), names)
                        self.assertTrue(any(n.endswith("_release.jpg") for n in names), names)

                        # Sanity check standalone recorder stays isolated
                        rec = SessionDiagRecorder()
                        self.assertFalse(rec.enabled)
                        self.assertTrue(root.joinpath("config.ini").is_file())
                finally:
                    session_diag.stop(timeout=1.0)
                    (
                        cfg.hotkey_lock_track,
                        cfg.hotkey_lock_track_list,
                        cfg.hotkey_targeting,
                        cfg.hotkey_targeting_list,
                        cfg.mouse_auto_aim,
                        cfg.mouse_ghub,
                        cfg.makcu_move,
                        cfg.arduino_move,
                        cfg.mouse_rzr,
                        cfg.auto_shoot,
                        cfg.triggerbot,
                        cfg.show_window,
                        cfg.show_overlay,
                        cfg.aim_game_profile,
                        cfg.aim_tracker_required,
                        cfg.circle_capture,
                        cfg.detection_window_width,
                        cfg.detection_window_height,
                    ) = orig_vals
        finally:
            sys.modules.pop("logic.frame_parser", None)
            sys.modules.pop("logic.mouse", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_ghub_v2_16bit_protocol_and_rejects_broken_v1_axis_wrap(self):
        import struct

        ghub_path = pathlib.Path(__file__).resolve().parent.parent / "logic" / "ghub.py"
        ghub_spec = ghub_path.read_text(encoding="utf-8")
        ns: dict = {"__file__": str(ghub_path)}
        head = ghub_spec.split("\ngHub = GhubMouse()")[0]
        exec(compile(head, "logic/ghub.py", "exec"), ns)
        GhubMouseCls = ns["GhubMouse"]

        # Case 1: LGHUB 2026.x 8-byte V2 IOCTL works on ROOT#SYSTEM#0002 with signed 16-bit dx, dy & buttons.
        cur = [600, 500]
        sent_packets: list[tuple[int, int, int, bytes]] = []
        closed_handles: list[int] = []

        def _create_file(path_w, *_args):
            return 777 if path_w.endswith("ROOT#SYSTEM#0002#{1abc05c0-c378-41b9-9cef-df1aba82b015}") else -1

        def _close_handle(h):
            closed_handles.append(int(h))
            return 1

        def _ioctl(h, _ev, _apc, _ctx, _iosb, code, buf, buf_len, _out, _out_len):
            raw = bytes(bytearray(buf))
            sent_packets.append((int(h), int(code), int(buf_len), raw))
            _btn, _r0, dx, dy, _wheel, _r1 = struct.unpack("<BBhhbb", raw)
            cur[0] += dx
            cur[1] += dy
            return 0

        def _get_cursor(pt_ptr):
            pt_ptr._obj.x = cur[0]
            pt_ptr._obj.y = cur[1]
            return 1

        def _mk_fn(fn):
            fn.argtypes = []
            fn.restype = None
            return fn

        ns["windll"] = SimpleNamespace(
            kernel32=SimpleNamespace(CreateFileW=_mk_fn(_create_file), CloseHandle=_mk_fn(_close_handle)),
            ntdll=SimpleNamespace(NtDeviceIoControlFile=_mk_fn(_ioctl)),
            user32=SimpleNamespace(GetCursorPos=_mk_fn(_get_cursor)),
        )
        ns["CDLL"] = lambda *_a, **_kw: self.fail("V1 DLL must not be needed when V2 IOCTL succeeds")

        dev_v2 = GhubMouseCls(verify_move=True)
        self.assertEqual(dev_v2.gmok, 1)
        self.assertEqual(dev_v2.protocol, "v2_16bit")
        self.assertFalse(dev_v2.ioctl_dropped)
        self.assertEqual(cur, [600, 500])  # 4-way probe returned cleanly

        sent_packets.clear()
        self.assertEqual(dev_v2.mouse_xy(-40, -16), 1)
        self.assertEqual(dev_v2.mouse_xy(300, -250), 1)
        self.assertEqual(dev_v2.mouse_down(1), 1)
        self.assertEqual(dev_v2.mouse_up(1), 1)

        p1 = struct.unpack("<BBhhbb", sent_packets[0][3])
        p2 = struct.unpack("<BBhhbb", sent_packets[1][3])
        p3 = struct.unpack("<BBhhbb", sent_packets[2][3])
        p4 = struct.unpack("<BBhhbb", sent_packets[3][3])
        self.assertEqual(p1, (0, 0, -40, -16, 0, 0))
        self.assertEqual(p2, (0, 0, 300, -250, 0, 0))
        self.assertEqual(p3, (1, 0, 0, 0, 0, 0))
        self.assertEqual(p4, (0, 0, 0, 0, 0, 0))
        dev_v2.mouse_close()
        self.assertIn(777, closed_handles)

        # Case 2: V2 absent + broken 5-byte DLL drops X and maps negative Y -> huge +X -> 4-way check rejects it!
        cur_v1 = [600, 500]
        v1_closed = [0]

        class _BrokenV1Dll:
            def __init__(self):
                self.mouse_open = _mk_fn(lambda: 1)
                self.moveR = _mk_fn(self._move_r)
                self.press = _mk_fn(lambda k: 1)
                self.release = _mk_fn(lambda: 1)
                self.mouse_close = _mk_fn(lambda: v1_closed.__setitem__(0, v1_closed[0] + 1) or 1)

            @staticmethod
            def _move_r(dx, dy):
                # Reproduces exact LGHUB 2026.8 5-byte wrap: dx ignored, dy treated as unsigned uint8 X!
                cur_v1[0] += (int(dy) & 0xFF)
                return 1

        ns["windll"] = SimpleNamespace(
            kernel32=SimpleNamespace(CreateFileW=_mk_fn(lambda *_a: -1), CloseHandle=_mk_fn(lambda *_a: 1)),
            ntdll=SimpleNamespace(NtDeviceIoControlFile=_mk_fn(lambda *_a: 0xC0000001)),
            user32=SimpleNamespace(GetCursorPos=_mk_fn(lambda p: (setattr(p._obj, "x", cur_v1[0]) or setattr(p._obj, "y", cur_v1[1]) or 1))),
        )
        ns["CDLL"] = lambda *_a, **_kw: _BrokenV1Dll()
        dev_bad_v1 = GhubMouseCls(verify_move=True)
        self.assertEqual(dev_bad_v1.gmok, 0)
        self.assertTrue(dev_bad_v1.ioctl_dropped)
        self.assertEqual(dev_bad_v1.protocol, "sendinput")
        self.assertEqual(v1_closed[0], 1)

    def test_aim_controller_preserves_inflight_moves_on_part_switch_and_blocks_frame2_reversal(self):
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.0066,
            sensitivity=3.0,
            horizontal_fov_deg=103.0,
            monitor_width=2560,
            monitor_height=1440,
            capture_width=320,
            capture_height=320,
            smoothing=0.65,
            input_lag_ms=8.0,
            max_counts_per_frame=40.0,
        )
        ctrl = AimController(p)

        # Frame 1 (S1F01 scenario): target body left of crosshair (-45 px) -> moves left (move_x < 0).
        o1 = ctrl.process(115.0, 169.0, 42, timestamp=10.000, sent_time=10.015, active=True, aim_part="body")
        self.assertLess(o1.move_x, 0)
        self.assertEqual(len(ctrl._moves), 1)

        # Frame 2 (S1F02 / S3F02 scenario): target STILL left of crosshair (-16 px), Frame 1 move still in flight ->
        # single differential delta must NOT trigger a phantom positive velocity flip into rightward movement!
        o2 = ctrl.process(144.0, 171.0, 42, timestamp=10.025, sent_time=10.040, active=True, aim_part="body")
        self.assertLessEqual(o2.move_x, 0)

        # Frame 3 (S1F02 -> S1F03 scenario): same entity tid=42 detects head and transitions body -> head.
        # In-flight moves must NOT be wiped, and sudden vertical bone jump must NOT become huge upward velocity.
        moves_before = len(ctrl._moves)
        o3 = ctrl.process(143.5, 127.0, 42, timestamp=10.043, sent_time=10.058, active=True, aim_part="head")
        self.assertFalse(o3.target_changed)
        self.assertGreaterEqual(len(ctrl._moves), moves_before)
        self.assertLessEqual(abs(o3.velocity_y_deg_s), 5.0)
        self.assertAlmostEqual(ctrl.eff_gain_scale, 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
