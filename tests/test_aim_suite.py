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
                # Target body centre at (160, 160), height=60, aim_y shifted to 136 (body_y_offset=0.4).
                # Geometric box spans y=[130..190], so crosshair (160, 160) IS inside bScope even though aim_y=136!
                m.process_data({
                    "x": 160.0, "y": 136.0, "box_x": 160.0, "box_y": 160.0,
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


if __name__ == "__main__":
    unittest.main()
