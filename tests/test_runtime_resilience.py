from __future__ import annotations

import json
import os
import pathlib
import queue
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from logic.aim_engine import (
    AimController,
    AimParameters,
    describe_lock_strength,
    step_lock_strength,
)
from logic.aim_profile import build_parameters
from logic.config_watcher import Config
from logic.session_diag import SessionDiagRecorder
from logic.target_selector import Candidate, SelectorConfig, TargetSelector


def _load_capture_class():
    """Compile Capture from logic/capture.py without spawning module-level thread."""
    root = pathlib.Path(__file__).resolve().parent.parent
    cap_spec = (root / "logic" / "capture.py").read_text(encoding="utf-8")
    head = cap_spec.split("\ncapture = Capture()")[0]
    ns: dict = {}
    exec(compile(head, "logic/capture.py", "exec"), ns)
    return ns["Capture"]


class TestCaptureCrashRecovery(unittest.TestCase):
    def test_mss_bitblt_screen_shot_error_resets_sct_and_recovers(self):
        fake_checks = ModuleType("logic.checks")
        fake_checks.Warnings = lambda *a, **kw: None
        prev_checks = sys.modules.get("logic.checks")
        sys.modules["logic.checks"] = fake_checks
        try:
            CaptureCls = _load_capture_class()
            cap_mod_globals = CaptureCls.capture_frame.__globals__

            class _FakeScreenShotError(Exception):
                pass

            class _Shot:
                def __init__(self, width: int, height: int):
                    self.width = width
                    self.height = height
                    arr = np.full((height, width, 4), 128, dtype=np.uint8)
                    self.bgra = arr.tobytes()

            state = {"grab_calls": 0, "new_sct_calls": 0, "close_calls": 0, "setup_calls": 0}

            class _FakeMSS:
                def grab(self, monitor):
                    state["grab_calls"] += 1
                    if state["grab_calls"] <= 2:
                        raise _FakeScreenShotError(
                            "Windows graphics function failed (no error provided): BitBlt"
                        )
                    return _Shot(monitor["width"], monitor["height"])

                def close(self):
                    state["close_calls"] += 1
                    raise RuntimeError("stale GDI DC on close")

            def _make_mss():
                state["new_sct_calls"] += 1
                return _FakeMSS()

            c = object.__new__(CaptureCls)
            c.running = True
            c._capture_backend = "mss"
            c._publish_mode = "latest"
            c._backend_lock = threading.Lock()
            c._frame_lock = threading.Lock()
            c._frame_cond = threading.Condition(c._frame_lock)
            c.frame_queue = queue.Queue(maxsize=2)
            c._latest_frame = None
            c._latest_frame_id = 0
            c._latest_frame_time = None
            c._latest_frame_shape = None
            c._last_frame_id = 0
            c._capture_times = []
            c.bc = None
            c.obs_camera = None
            c.sct = _make_mss()
            c.monitor = {"left": 0, "top": 0, "width": 64, "height": 64}
            c._capture_error_streak = 0
            c._last_capture_warn_at = 0.0

            def _setup_mss():
                state["setup_calls"] += 1
                if state["setup_calls"] == 1:
                    raise RuntimeError("transient get_monitors failure")
                c.monitor = {"left": 0, "top": 0, "width": 64, "height": 64}

            c.setup_mss = _setup_mss
            c._sleep_until_next_frame = lambda t: time.perf_counter()

            with patch.dict(cap_mod_globals, {"mss": SimpleNamespace(MSS=_make_mss, mss=_make_mss)}):
                worker = threading.Thread(target=c.run, daemon=True)
                worker.start()
                try:
                    deadline = time.perf_counter() + 3.0
                    recovered = None
                    while time.perf_counter() < deadline:
                        recovered = c.get_new_frame()
                        if recovered is not None:
                            break
                        time.sleep(0.01)
                    self.assertIsNotNone(recovered, "Capture thread should recover after BitBlt failures")
                    self.assertEqual(recovered.shape, (64, 64, 3))
                    self.assertGreaterEqual(state["grab_calls"], 3)
                    self.assertGreaterEqual(state["new_sct_calls"], 3)
                    self.assertGreaterEqual(state["close_calls"], 2)
                    self.assertEqual(c._capture_error_streak, 0)
                    self.assertTrue(worker.is_alive())
                finally:
                    c.running = False
                    worker.join(timeout=2.0)
                self.assertFalse(worker.is_alive())
        finally:
            if prev_checks is None:
                sys.modules.pop("logic.checks", None)
            else:
                sys.modules["logic.checks"] = prev_checks

    def test_release_backend_handles_broken_resources_safely(self):
        fake_checks = ModuleType("logic.checks")
        fake_checks.Warnings = lambda *a, **kw: None
        prev_checks = sys.modules.get("logic.checks")
        sys.modules["logic.checks"] = fake_checks
        try:
            CaptureCls = _load_capture_class()
            c = object.__new__(CaptureCls)

            class _BrokenBC:
                is_capturing = True

                def stop(self):
                    raise RuntimeError("bc stop error")

            class _BrokenOBS:
                def release(self):
                    raise RuntimeError("obs release error")

            class _BrokenSCT:
                def close(self):
                    raise RuntimeError("sct close error")

            c.bc = _BrokenBC()
            c.obs_camera = _BrokenOBS()
            c.sct = _BrokenSCT()
            c._release_backend()
            self.assertIsNone(c.bc)
            self.assertIsNone(c.obs_camera)
            self.assertIsNone(c.sct)
        finally:
            if prev_checks is None:
                sys.modules.pop("logic.checks", None)
            else:
                sys.modules["logic.checks"] = prev_checks


class TestSessionDiagDurability(unittest.TestCase):
    def test_events_jsonl_is_nonempty_on_disk_after_segment_flush_without_stop(self):
        rec = SessionDiagRecorder()
        with tempfile.TemporaryDirectory() as td:
            run_dir = rec.enable(base_dir=td, cfg=None, capture=None, mouse=None, max_shots=5)
            self.assertIsNotNone(run_dir)
            try:
                fake_cfg = SimpleNamespace(
                    aim_game_profile="off",
                    circle_capture=False,
                    mouse_auto_aim=False,
                )
                fake_mouse = SimpleNamespace(
                    detected_game=None,
                    center_x=160.0,
                    center_y=160.0,
                    capture_width=320,
                    capture_height=320,
                    monitor_width=1920,
                    monitor_height=1080,
                    last_dispatch_info={"backend": "ghub_v2_16bit", "dispatched": True},
                    controller=None,
                )
                img = np.zeros((320, 320, 3), dtype=np.uint8)
                det = SimpleNamespace(
                    target=SimpleNamespace(
                        cls=0, track_id=7, lock_id=7, aim_part="body",
                        x=180.0, y=160.0, box_x=180.0, box_y=160.0, w=40.0, h=80.0,
                    ),
                    boxes_xyxy=np.array([[160.0, 120.0, 200.0, 200.0]], dtype=np.float32),
                    classes=np.array([0], dtype=np.int64),
                    confidences=np.array([0.9], dtype=np.float32),
                    track_ids=[7],
                    suppressed_boxes=np.zeros((0, 4), dtype=np.float32),
                    suppressed_reasons=[],
                )
                # Hold CapsLock for one frame then release -> triggers segment summary & flush.
                rec.record_frame(
                    now=100.0,
                    cfg=fake_cfg,
                    mouse=fake_mouse,
                    selector=SimpleNamespace(),
                    raw_boxes_xyxy=det.boxes_xyxy,
                    raw_classes=det.classes,
                    raw_confidences=det.confidences,
                    result=det,
                    raw_image=img,
                    aim_active=True,
                    strict_lock=True,
                    shooting_state=False,
                    cam_shift_px=(0.0, 0.0),
                    aim_output=None,
                    dispatch_info={"backend": "ghub_v2_16bit", "dispatched": True},
                )
                rec.record_frame(
                    now=100.02,
                    cfg=fake_cfg,
                    mouse=fake_mouse,
                    selector=SimpleNamespace(),
                    raw_boxes_xyxy=det.boxes_xyxy,
                    raw_classes=det.classes,
                    raw_confidences=det.confidences,
                    result=det,
                    raw_image=img,
                    aim_active=False,
                    strict_lock=False,
                    shooting_state=False,
                    cam_shift_px=(0.0, 0.0),
                    aim_output=None,
                    dispatch_info={"backend": "inactive", "dispatched": False},
                )
                rec.flush(timeout=2.0)

                # Crucial assertion: events.jsonl is readable and non-zero BEFORE stop() is called.
                events_path = run_dir / "events.jsonl"
                self.assertTrue(events_path.is_file())
                self.assertGreater(os.stat(events_path).st_size, 0)
                phases = [
                    json.loads(line).get("phase")
                    for line in events_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertIn("press_start", phases)
                self.assertIn("active", phases)
                self.assertIn("release", phases)
                self.assertIn("seg_summary", phases)
                self.assertIsNone(rec._events_fp)
            finally:
                rec.stop(timeout=2.0)


class TestAimGainAndLagUnlock(unittest.TestCase):
    def test_controller_recovers_from_saturated_scale_and_70ms_lag_deadlock(self):
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.0066,
            sensitivity=3.0,
            horizontal_fov_deg=103.0,
            monitor_width=1920,
            monitor_height=1080,
            capture_width=320,
            capture_height=320,
            smoothing=0.65,
            input_lag_ms=8.0,
            max_counts_per_frame=40.0,
        )
        ctrl = AimController(p)
        # Inject exact trapped failure mode seen in seg_016 (scale stuck high, est_lag_s=70ms)
        # while actual sensitivity mismatch is only 5.0x (OW2 default 15 vs cfg 3.0) or 1.0x.
        for true_ratio in (5.0, 1.0):
            ctrl.reset()
            ctrl.eff_gain_scale = 8.0
            ctrl.est_lag_s = 0.070
            cam_hist = [(0.0, 0.0)]
            cam_true = 0.0
            dt = 1.0 / 60.0
            errs = []
            for f in range(80):
                t_cap = f * dt
                t_sent = t_cap + 0.010
                vis_cam = 0.0
                for ts, c in cam_hist:
                    if t_cap - ts >= 0.008:
                        vis_cam = c
                err = 3.0 - vis_cam
                ox, _ = ctrl.angle_to_pixel_offset(err, 0.0)
                out = ctrl.process(160.0 + ox, 160.0, 1, timestamp=t_cap, sent_time=t_sent, active=True)
                cam_true += (out.move_x / ctrl._counts_per_deg_x) * true_ratio
                cam_hist.append((t_sent, cam_true))
                errs.append(abs(err))

            self.assertLess(errs[-1], 0.25, msg=f"Failed unlock for true_ratio={true_ratio}: errs={errs[-5:]}")
            self.assertLess(ctrl.eff_gain_scale, max(true_ratio * 1.25, 1.8))
            self.assertLess(ctrl.est_lag_s, 0.055)

    def test_high_scale_does_not_run_away_on_single_small_move_disturbance(self):
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.0066,
            sensitivity=3.0,
            horizontal_fov_deg=103.0,
            monitor_width=1920,
            monitor_height=1080,
            capture_width=320,
            capture_height=320,
            smoothing=0.65,
            input_lag_ms=8.0,
            max_counts_per_frame=40.0,
        )
        ctrl = AimController(p)
        ctrl.eff_gain_scale = 5.0
        # Target sits slightly to the right; controller issues small steps, and a single-frame
        # external swipe/strafe crosses center by a small amount without massive controller command.
        ctrl.process(168.0, 160.0, 1, timestamp=0.000, sent_time=0.008, active=True)
        ctrl.process(151.0, 160.0, 1, timestamp=0.016, sent_time=0.024, active=True)
        self.assertLessEqual(ctrl.eff_gain_scale, 5.05)
        self.assertLessEqual(ctrl.eff_gain_scale, 8.0)


class TestLockStrengthAdjustmentAndSniperGlue(unittest.TestCase):
    def test_preset_stepping_and_labels(self):
        # Single-key cycle wraps 0.25 -> 0.50 -> 0.75 -> 0.90 -> 1.00 -> 0.25.
        cur = 0.25
        seq = []
        for _ in range(5):
            cur = step_lock_strength(cur, direction=1, wrap=True)
            seq.append(cur)
        self.assertEqual(seq, [0.50, 0.75, 0.90, 1.00, 0.25])

        # Two-key clamped stepping never wraps at bounds.
        self.assertEqual(step_lock_strength(1.00, direction=1, wrap=False), 1.00)
        self.assertEqual(step_lock_strength(0.25, direction=-1, wrap=False), 0.25)
        self.assertEqual(step_lock_strength(1.00, direction=-1, wrap=False), 0.90)

        lv, tag, zh = describe_lock_strength(1.00)
        self.assertEqual(lv, 5)
        self.assertIn("MAX", tag)
        self.assertIn("100%", zh)

    def test_max_glue_locks_sniper_head_faster_and_tighter_than_light_and_balanced(self):
        import math

        def sim_step_and_track(lock_strength: float):
            p = AimParameters(
                mode="angular",
                yaw_deg_per_count=0.0066,
                sensitivity=15.0,
                horizontal_fov_deg=103.0,
                monitor_width=1920,
                monitor_height=1080,
                capture_width=320,
                capture_height=320,
                smoothing=0.65,
                min_speed_multiplier=1.0,
                max_speed_multiplier=1.5,
                deadzone_counts=0.75,
                deadzone_deg=0.025,
                input_lag_ms=8.0,
                humanize=True,
                reaction_delay_ms=50.0,
                humanize_jitter=0.35,
                lock_strength=lock_strength,
            )
            ctrl = AimController(p)
            dt = 1.0 / 60.0
            # Phase 1: static step convergence (sniper flick onto head)
            cam = 0.0
            pending = []
            step_errs = []
            for i in range(30):
                t = i * dt
                still = []
                for vt, dx in pending:
                    if vt <= t:
                        cam += dx
                    else:
                        still.append((vt, dx))
                pending = still
                err = 2.0 - cam
                step_errs.append(abs(err))
                ox, _ = ctrl.angle_to_pixel_offset(err, 0.0)
                out = ctrl.process(160.0 + ox, 160.0, 1, timestamp=t, sent_time=t + 0.004, active=True)
                pending.append((t + 0.012, out.move_x / ctrl._counts_per_deg_x))

            # Phase 2: moving strafe target (head tracking adhesion)
            ctrl.reset()
            cam = 0.0
            pending = []
            track_errs = []
            for i in range(60):
                t = i * dt
                still = []
                for vt, dx in pending:
                    if vt <= t:
                        cam += dx
                    else:
                        still.append((vt, dx))
                pending = still
                wx = 1.8 * math.sin(2.0 * math.pi * 1.1 * t)
                err = wx - cam
                if i >= 10:
                    track_errs.append(abs(err))
                ox, _ = ctrl.angle_to_pixel_offset(err, 0.0)
                out = ctrl.process(160.0 + ox, 160.0, 1, timestamp=t, sent_time=t + 0.004, active=True)
                pending.append((t + 0.012, out.move_x / ctrl._counts_per_deg_x))

            rms = float(np.sqrt(np.mean(np.square(track_errs))))
            return step_errs, rms

        step_light, rms_light = sim_step_and_track(0.25)
        step_bal, rms_bal = sim_step_and_track(0.50)
        step_max, rms_max = sim_step_and_track(1.00)

        # MAX GLUE bypasses reaction delay, snaps immediately on frame 1, eliminates deadzone lag,
        # and stays tightly glued onto a moving target with much smaller tracking RMS.
        self.assertLess(step_max[1], 0.35)
        self.assertLess(step_max[-1], 0.04)
        self.assertLess(step_max[2], step_bal[2])
        self.assertLess(rms_max, rms_bal * 0.70)
        self.assertLess(rms_max, rms_light * 0.45)

    def test_hot_switching_lock_strength_preserves_calibration_and_updates_max_counts(self):
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.0066,
            sensitivity=3.0,
            horizontal_fov_deg=103.0,
            monitor_width=1920,
            monitor_height=1080,
            capture_width=320,
            capture_height=320,
            max_counts_per_frame=40.0,
            lock_strength=0.50,
        )
        ctrl = AimController(p)
        ctrl.eff_gain_scale = 4.95
        ctrl.est_lag_s = 0.022
        ctrl.process(200.0, 160.0, 7, timestamp=1.0, active=True)
        self.assertEqual(ctrl.target_key, 7)

        # Switching to MAX GLUE via set_lock_strength or update_parameters preserves gain/lag/track.
        ctrl.set_lock_strength(1.00, max_counts_per_frame=160.0)
        self.assertAlmostEqual(ctrl.eff_gain_scale, 4.95)
        self.assertAlmostEqual(ctrl.est_lag_s, 0.022)
        self.assertEqual(ctrl.target_key, 7)
        self.assertEqual(ctrl.params.max_counts_per_frame, 160.0)

        p2 = AimParameters(**{**p.__dict__, "lock_strength": 0.90, "max_counts_per_frame": 112.0})
        self.assertTrue(ctrl.update_parameters(p2))
        self.assertAlmostEqual(ctrl.eff_gain_scale, 4.95)
        self.assertEqual(ctrl.target_key, 7)

        # profile builder relaxes conservative 40-count cap automatically at sniper/max strength.
        cfg_max = SimpleNamespace(
            aim_mode="angular",
            aim_game_profile="ow2",
            aim_ow2_sensitivity=15.0,
            aim_max_counts_per_frame=40.0,
            aim_lock_strength=1.00,
        )
        built = build_parameters(cfg_max, 1920, 1080, detected_game="ow2")
        self.assertGreaterEqual(built.max_counts_per_frame, 70.0)
        self.assertLessEqual(built.max_counts_per_frame, 80.0)
        self.assertAlmostEqual(built.lock_strength, 1.00)

    def test_max_glue_selector_holds_hard_lock_without_flicker_steal(self):
        sel = TargetSelector(SelectorConfig(
            center_x=160.0,
            center_y=160.0,
            capture_width=320,
            capture_height=320,
            target_lock_mode="sticky",
            lock_strength=1.00,
        ))
        a1 = Candidate(0, x=175.0, y=160.0, w=34, h=80, cls=0, confidence=0.90, track_id=1, xyxy=(158, 120, 192, 200))
        b1 = Candidate(1, x=230.0, y=160.0, w=34, h=80, cls=0, confidence=0.95, track_id=2, xyxy=(213, 120, 247, 200))
        self.assertEqual(sel.select([a1, b1], now=1.0, aim_active=True).track_id, 1)

        # Even if Enemy B walks directly onto the crosshair center while Enemy A strafes aside,
        # MAX GLUE upgrades sticky -> hard while active and keeps Enemy A tightly locked.
        a2 = Candidate(0, x=240.0, y=160.0, w=34, h=80, cls=0, confidence=0.88, track_id=1, xyxy=(223, 120, 257, 200))
        b2 = Candidate(1, x=160.0, y=160.0, w=34, h=80, cls=0, confidence=0.99, track_id=2, xyxy=(143, 120, 177, 200))
        self.assertEqual(sel.select([a2, b2], now=1.016, aim_active=True).track_id, 1)

    def test_hotkey_lock_strength_cycles_persists_in_temp_config_without_retrigger(self):
        import shutil

        root = pathlib.Path(__file__).resolve().parent.parent
        saved = {
            k: sys.modules.get(k)
            for k in (
                "logic.config_watcher",
                "logic.visual",
                "logic.shooting",
                "logic.platform",
                "logic.ghub",
                "logic.mouse",
                "logic.hotkeys_watcher",
                "logic.capture",
            )
        }
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp_cfg_path = pathlib.Path(td) / "config.ini"
                shutil.copy(root / "config.ini", tmp_cfg_path)

                tmp_cfg = Config(path=tmp_cfg_path, window_names_path=root / "window_names.txt")
                tmp_cfg.aim_lock_strength = 0.75
                tmp_cfg.aim_lock_strength_beep = False
                tmp_cfg.hotkey_lock_strength = "F5"
                tmp_cfg.hotkey_lock_strength_list = ["F5"]
                tmp_cfg.hotkey_lock_strength_down = "None"
                tmp_cfg.hotkey_lock_strength_down_list = []

                fake_cw = ModuleType("logic.config_watcher")
                fake_cw.cfg = tmp_cfg

                pressed: set[str] = set()
                fake_platform = ModuleType("logic.platform")
                fake_platform.IS_WINDOWS = False
                fake_platform.input_backend = SimpleNamespace(
                    is_pressed=lambda k: k in pressed,
                    move_mouse=lambda *a, **k: True,
                )
                fake_visual = ModuleType("logic.visual")
                fake_visual.visuals = SimpleNamespace(
                    draw_target_line=lambda *a, **k: None,
                    draw_predicted_position=lambda *a, **k: None,
                    draw_history_point_add_point=lambda *a, **k: None,
                    draw_bScope=lambda *a, **k: None,
                    clear=lambda *a, **k: None,
                    stop=lambda *a, **k: None,
                )
                fake_shooting = ModuleType("logic.shooting")
                fake_shooting.shooting = SimpleNamespace(submit=lambda *a, **k: None, stop=lambda *a, **k: None)
                fake_capture = ModuleType("logic.capture")
                fake_capture.capture = SimpleNamespace(
                    get_primary_display_resolution=lambda: (1920, 1080),
                    frame_size=lambda: (320, 320),
                    restart=lambda: None,
                    Quit=lambda: None,
                )
                fake_ghub = ModuleType("logic.ghub")
                fake_ghub.gHub = SimpleNamespace(gmok=0, ioctl_dropped=False, protocol="sendinput")

                sys.modules["logic.config_watcher"] = fake_cw
                sys.modules["logic.platform"] = fake_platform
                sys.modules["logic.visual"] = fake_visual
                sys.modules["logic.shooting"] = fake_shooting
                sys.modules["logic.capture"] = fake_capture
                sys.modules["logic.ghub"] = fake_ghub
                sys.modules.pop("logic.mouse", None)
                sys.modules.pop("logic.hotkeys_watcher", None)

                with patch("logic.game_profiles.detect_foreground_game", return_value=None):
                    import logic.mouse as mouse_mod
                    with patch.object(threading.Thread, "start", lambda _self: None):
                        import logic.hotkeys_watcher as hw_mod

                m = mouse_mod.mouse
                hw = hw_mod.hotkeys_watcher
                m.controller.eff_gain_scale = 3.25

                # Press F5 -> 0.75 -> 0.90; holding F5 must not jump again.
                pressed.add("F5")
                hw.process_hotkeys(False)
                self.assertAlmostEqual(tmp_cfg.aim_lock_strength, 0.90)
                self.assertAlmostEqual(m.controller.params.lock_strength, 0.90)
                self.assertAlmostEqual(m.controller.eff_gain_scale, 3.25)

                hw.process_hotkeys(False)
                self.assertAlmostEqual(tmp_cfg.aim_lock_strength, 0.90)

                # Release and press again -> 0.90 -> 1.00 (MAX GLUE) and verify saved to temp config.ini
                # without falsely triggering external reload_if_changed().
                pressed.discard("F5")
                hw.process_hotkeys(False)
                pressed.add("F5")
                hw.process_hotkeys(False)
                self.assertAlmostEqual(tmp_cfg.aim_lock_strength, 1.00)
                self.assertAlmostEqual(m.controller.params.lock_strength, 1.00)
                self.assertGreaterEqual(m.controller.params.max_counts_per_frame, 70.0)
                self.assertFalse(tmp_cfg.reload_if_changed(verbose=False))
                reloaded = Config(path=tmp_cfg_path, window_names_path=root / "window_names.txt")
                self.assertAlmostEqual(reloaded.aim_lock_strength, 1.00)
        finally:
            for k in ("logic.hotkeys_watcher", "logic.mouse"):
                sys.modules.pop(k, None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_hold_lock_expires_and_reacquires_after_target_death_without_key_release(self):
        from logic.target_selector import Candidate, SelectorConfig, TargetSelector

        sel = TargetSelector(SelectorConfig(
            center_x=208.0,
            center_y=208.0,
            capture_width=416,
            capture_height=416,
            target_lock_mode="sticky",
            lost_grace_ms=80.0,
            lock_strength=1.00,
            hold_release_ms=460.0,
        ))
        a = Candidate(0, x=220.0, y=208.0, w=34, h=80, cls=0, confidence=0.92, track_id=1, xyxy=(203, 168, 237, 248))
        b = Candidate(1, x=300.0, y=208.0, w=34, h=80, cls=0, confidence=0.90, track_id=2, xyxy=(283, 168, 317, 248))
        c1 = sel.select([a, b], now=1.000, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c1)
        self.assertEqual(c1.track_id, 1)

        # Within hold_release_ms (e.g. +200ms), bystander B stays strictly blocked so brief drops do not flicker-steal.
        self.assertIsNone(sel.select([b], now=1.200, aim_active=True, strict_lock=True))

        # Past hold_release_ms (+500ms) while always-on strict lock stays active without key release,
        # stale HoldLock releases cleanly and acquires the active enemy B instead of stalling on NO TARGET forever.
        b_new = Candidate(0, x=290.0, y=208.0, w=34, h=80, cls=0, confidence=0.91, track_id=2, xyxy=(273, 168, 307, 248))
        c_reacq = sel.select([b_new], now=1.500, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c_reacq)
        self.assertEqual(c_reacq.track_id, 2)

        # Isolated target without bystanders releases even faster (>250ms) and acquires new enemy C cleanly.
        sel_iso = TargetSelector(SelectorConfig(
            center_x=208.0,
            center_y=208.0,
            capture_width=416,
            capture_height=416,
            hold_release_ms=460.0,
        ))
        solo = Candidate(0, x=215.0, y=208.0, w=34, h=80, cls=0, confidence=0.90, track_id=10, xyxy=(198, 168, 232, 248))
        self.assertEqual(sel_iso.select([solo], now=2.000, aim_active=True, strict_lock=True).track_id, 10)
        self.assertIsNone(sel_iso.select([], now=2.280, aim_active=True, strict_lock=True))
        c_iso = Candidate(0, x=150.0, y=208.0, w=34, h=80, cls=0, confidence=0.92, track_id=11, xyxy=(133, 168, 167, 248))
        re_iso = sel_iso.select([c_iso], now=2.300, aim_active=True, strict_lock=True)
        self.assertIsNotNone(re_iso)
        self.assertEqual(re_iso.track_id, 11)

    def test_inflight_anti_reversal_and_starvation_unlock(self):
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.0066,
            sensitivity=3.0,
            horizontal_fov_deg=103.0,
            monitor_width=1920,
            monitor_height=1080,
            capture_width=416,
            capture_height=416,
            smoothing=0.65,
            input_lag_ms=8.0,
            lock_strength=1.00,
        )
        ctrl = AimController(p)

        # Case A: Target clearly to the right (+110px) while inflated eff_gain_scale has a slightly larger
        # pending in-flight move; anti-reversal guard must never emit a backward leftward move_x < 0.
        out0 = ctrl.process(318.0, 208.0, 1, timestamp=1.000, sent_time=1.005, active=True)
        self.assertGreater(out0.move_x, 0)
        # Artificially inflate inflight_x past angle_x right before the next frame to reproduce pre-fix reversal.
        ctrl.eff_gain_scale = 5.0
        for m in ctrl._moves:
            m.dx_deg *= 2.0
        out1 = ctrl.process(318.0, 208.0, 1, timestamp=1.016, sent_time=1.020, active=True)
        self.assertGreaterEqual(out1.move_x, 0)

        # Case B: High (eff_gain_scale, est_lag_s) starvation unlocks cleanly within ~12 frames and converges.
        ctrl_s = AimController(p)
        ctrl_s.process(320.0, 208.0, 9, timestamp=2.000, sent_time=2.005, active=True)
        ctrl_s.eff_gain_scale = 5.5
        ctrl_s.est_lag_s = 0.068
        cam_hist = [(2.000, 0.0)]
        cam_true = 0.0
        target_deg = 5.0
        for i in range(1, 30):
            t_cap = 2.000 + i * (1.0 / 60.0)
            t_sent = t_cap + 0.005
            vis_cam = 0.0
            for ts, c in cam_hist:
                if t_cap - ts >= 0.018:
                    vis_cam = c
            err_deg = target_deg - vis_cam
            ox, _ = ctrl_s.angle_to_pixel_offset(err_deg, 0.0)
            out_s = ctrl_s.process(208.0 + ox, 208.0, 9, timestamp=t_cap, sent_time=t_sent, active=True)
            cam_true += out_s.move_x / ctrl_s._counts_per_deg_x
            cam_hist.append((t_sent, cam_true))
        self.assertLess(ctrl_s.eff_gain_scale, 4.5)
        self.assertLess(ctrl_s.est_lag_s, 0.055)
        self.assertLess(abs(target_deg - cam_true), 0.35)

    def test_auto_aim_always_lock_safety_pauses_on_own_window_and_never_fires(self):
        from logic.config_watcher import cfg

        root = pathlib.Path(__file__).resolve().parent.parent
        saved = {
            k: sys.modules.get(k)
            for k in ("logic.visual", "logic.shooting", "logic.platform", "logic.ghub", "logic.mouse", "logic.hotkeys_watcher", "logic.frame_parser")
        }
        orig_vals = (
            cfg.mouse_auto_aim,
            cfg.aim_always_lock_track,
            cfg.hotkey_targeting,
            list(getattr(cfg, "hotkey_targeting_list", [])),
            cfg.hotkey_lock_track,
            list(getattr(cfg, "hotkey_lock_track_list", [])),
            cfg.auto_shoot,
            cfg.triggerbot,
            cfg.force_click,
            cfg.mouse_ghub,
            cfg.makcu_move,
            cfg.arduino_move,
            cfg.mouse_rzr,
            cfg.show_window,
            cfg.show_overlay,
        )
        try:
            moves = []
            pressed_mouse_buttons = []
            fake_visual = ModuleType("logic.visual")
            fake_visual.visuals = SimpleNamespace(
                draw_target_line=lambda *a, **k: None,
                draw_predicted_position=lambda *a, **k: None,
                draw_history_point_add_point=lambda *a, **k: None,
                draw_bScope=lambda *a, **k: None,
                clear=lambda *a, **k: None,
            )
            fake_platform = ModuleType("logic.platform")
            fake_platform.IS_WINDOWS = False
            fake_platform.input_backend = SimpleNamespace(
                mode="win32",
                last_dispatch_info={"backend": "win32_mouse_event"},
                move_mouse=lambda dx, dy: moves.append((int(dx), int(dy))) or True,
                mouse_down=lambda btn=1: pressed_mouse_buttons.append(btn) or True,
                mouse_up=lambda btn=1: True,
                is_pressed=lambda _k: False,
            )
            sys.modules["logic.visual"] = fake_visual
            sys.modules["logic.platform"] = fake_platform
            sys.modules.pop("logic.shooting", None)
            sys.modules.pop("logic.mouse", None)

            cfg.mouse_auto_aim = True
            cfg.aim_always_lock_track = True
            cfg.hotkey_targeting = "None"
            cfg.hotkey_targeting_list = []
            cfg.hotkey_lock_track = "None"
            cfg.hotkey_lock_track_list = []
            cfg.auto_shoot = False
            cfg.triggerbot = False
            cfg.force_click = False
            cfg.mouse_ghub = False
            cfg.makcu_move = False
            cfg.arduino_move = False
            cfg.mouse_rzr = False
            cfg.show_window = False
            cfg.show_overlay = False

            import logic.shooting as shooting_mod
            shoot_inst = shooting_mod.shooting
            sys.modules["logic.shooting"] = shooting_mod

            import logic.mouse as mouse_mod
            with (
                patch.object(mouse_mod, "detect_foreground_game", return_value="ow2"),
                patch.object(mouse_mod, "detect_foreground_game_state", return_value=("ow2", False)),
            ):
                m = mouse_mod.MouseThread()
                m._last_game_poll = 0.0
                m.poll_game_profile(force=True)
                self.assertTrue(m.is_aim_active())
                self.assertTrue(m.is_lock_track_active())

                # Target on crosshair -> auto-aim moves cursor, but shooting MUST stay silent when auto_shoot/triggerbot are False!
                moves.clear()
                m.process_data({
                    "x": m.center_x + 40.0, "y": m.center_y,
                    "box_x": m.center_x, "box_y": m.center_y,
                    "w": 60.0, "h": 120.0, "cls": 0, "track_id": 1, "timestamp": 10.0,
                })
                shoot_inst.shoot(True, False)
                self.assertTrue(len(moves) > 0)
                self.assertFalse(shoot_inst.button_pressed)
                self.assertEqual(pressed_mouse_buttons, [])

            # Focusing our own debug/UI window MUST pause hotkey-free auto-lock cleanly.
            with patch.object(mouse_mod, "detect_foreground_game_state", return_value=(None, True)):
                m._last_game_poll = 0.0
                m.poll_game_profile(force=True)
                self.assertFalse(m.is_aim_active())
                self.assertFalse(m.is_lock_track_active())
                moves.clear()
                self.assertFalse(m.move_mouse(20, 0, False))
                self.assertEqual(moves, [])
            shoot_inst.stop()
        finally:
            (
                cfg.mouse_auto_aim,
                cfg.aim_always_lock_track,
                cfg.hotkey_targeting,
                cfg.hotkey_targeting_list,
                cfg.hotkey_lock_track,
                cfg.hotkey_lock_track_list,
                cfg.auto_shoot,
                cfg.triggerbot,
                cfg.force_click,
                cfg.mouse_ghub,
                cfg.makcu_move,
                cfg.arduino_move,
                cfg.mouse_rzr,
                cfg.show_window,
                cfg.show_overlay,
            ) = orig_vals
            for k in ("logic.shooting", "logic.mouse"):
                sys.modules.pop(k, None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_session_diag_auto_only_mode_skips_idle_shots_and_tags_reversals(self):
        import json
        from logic.session_diag import SessionDiagRecorder
        from logic.config_watcher import cfg

        with tempfile.TemporaryDirectory() as td:
            rec = SessionDiagRecorder()
            fake_cfg = SimpleNamespace(
                detection_window_width=416,
                detection_window_height=416,
                circle_capture=False,
                mouse_auto_aim=True,
                aim_always_lock_track=True,
            )
            fake_mouse = SimpleNamespace(
                center_x=208.0,
                center_y=208.0,
                detected_game="ow2",
                controller=None,
                ghub=None,
                makcu=None,
                _monitor_size=(1920, 1080),
                _capture_size=(416, 416),
                get_lock_track_key_state=lambda: False,
            )
            fake_sel = SimpleNamespace(_hold_lock=None, last_track_id=None, sticky_hits=0)
            run_dir = rec.enable(base_dir=td, cfg=fake_cfg, capture=None, mouse=fake_mouse, max_shots=20)
            img = np.zeros((416, 416, 3), dtype=np.uint8)
            empty_res = SimpleNamespace(
                target=None, boxes_xyxy=np.zeros((0, 4)), classes=np.zeros((0,)), confidences=np.zeros((0,)),
                track_ids=[], suppressed_boxes=np.zeros((0, 4)), suppressed_reasons=[],
            )
            try:
                # 1. Empty idle frames before seeing any enemy -> must NOT open a segment or save shots.
                rec.record_frame(
                    now=1.0, cfg=fake_cfg, mouse=fake_mouse, selector=fake_sel,
                    raw_boxes_xyxy=np.zeros((0, 4)), raw_classes=np.zeros((0,)), raw_confidences=np.zeros((0,)),
                    result=empty_res, raw_image=img, aim_active=True, strict_lock=True, shooting_state=False,
                    cam_shift_px=(0.0, 0.0), aim_output=None,
                )
                self.assertEqual(rec._seg_seq, 0)

                # 2. Enemy on right (dx_px=+100) + reversal move_x=-3 -> starts seg_1 and tags reverse shot.
                tgt = SimpleNamespace(cls=0, track_id=1, lock_id=1, aim_part="head", x=308.0, y=208.0, box_x=308.0, box_y=208.0, w=30.0, h=60.0)
                res_hit = SimpleNamespace(
                    target=tgt,
                    boxes_xyxy=np.array([[293.0, 178.0, 323.0, 238.0]], dtype=np.float32),
                    classes=np.array([0], dtype=np.int64),
                    confidences=np.array([0.9], dtype=np.float32),
                    track_ids=[1],
                    suppressed_boxes=np.zeros((0, 4)),
                    suppressed_reasons=[],
                )
                ao_rev = SimpleNamespace(
                    move_x=-3, move_y=0, predicted_x=308.0, predicted_y=208.0,
                    error_x_deg=5.0, error_y_deg=0.0, error_x_counts=100.0, error_y_counts=0.0,
                    velocity_x_deg_s=0.0, velocity_y_deg_s=0.0, gain=0.8, horizon_ms=0.0, dt_ms=16.0, target_changed=False,
                )
                rec.record_frame(
                    now=1.016, cfg=fake_cfg, mouse=fake_mouse, selector=fake_sel,
                    raw_boxes_xyxy=res_hit.boxes_xyxy, raw_classes=res_hit.classes, raw_confidences=res_hit.confidences,
                    result=res_hit, raw_image=img, aim_active=True, strict_lock=True, shooting_state=False,
                    cam_shift_px=(0.0, 0.0), aim_output=ao_rev,
                )
                for step in range(3):
                    rec.record_frame(
                        now=1.032 + step * 0.05, cfg=fake_cfg, mouse=fake_mouse, selector=fake_sel,
                        raw_boxes_xyxy=res_hit.boxes_xyxy, raw_classes=res_hit.classes, raw_confidences=res_hit.confidences,
                        result=res_hit, raw_image=img, aim_active=True, strict_lock=True, shooting_state=False,
                        cam_shift_px=(0.0, 0.0), aim_output=ao_rev,
                    )
            finally:
                rec.stop(timeout=2.0)

            summary = (run_dir / "summary.txt").read_text(encoding="utf-8")
            self.assertIn("rev=", summary)
            frames = [p.name for p in (run_dir / "frames").glob("*.jpg")]
            self.assertTrue(any("_rev.jpg" in name for name in frames), frames)
        self.assertTrue(hasattr(cfg, "aim_always_lock_track"))

    def test_ow2_red_skin_ally_overhead_nameplate_and_low_conf_hud_portrait_suppression(self):
        from logic.team_filter import filter_ally_and_viewmodel_with_reasons
        from logic.pipeline import AimPipeline

        img = np.full((416, 416, 3), 30, dtype=np.uint8)
        # 0: Teammate Lifeweaver in red Lunar costume (red outline trim inside body edges),
        #    with bright cyan teammate nameplate & chevron elevated ~0.45*bh above body y1=260.
        img[265:380, 40:45] = (20, 20, 235)
        img[265:380, 155:160] = (20, 20, 235)
        img[196:212, 65:135] = (245, 200, 20)  # Cyan overhead teammate bar/nameplate at y1-0.46*bh

        # 1: 2D grey/white teammate avatar UI icon on a wall (isolated head, low conf=0.33, no enemy pixels).
        img[110:142, 290:322] = (180, 180, 180)
        img[108:112, 295:317] = (235, 235, 235)

        # 2: Real peeking enemy head with crisp red outline at low-mid conf=0.38 -> must STAY KEPT!
        img[120:140, 210:214] = (20, 20, 240)
        img[120:140, 226:230] = (20, 20, 240)
        img[108:114, 210:230] = (20, 20, 240)

        boxes = [
            [40.0, 260.0, 160.0, 390.0],   # 0: Red-costume ally body
            [290.0, 110.0, 322.0, 142.0],  # 1: 2D HUD portrait (conf=0.33)
            [210.0, 120.0, 230.0, 140.0],  # 2: Real red-outlined peeking enemy head (conf=0.38)
        ]
        classes = [0, 1, 1]
        confs = [0.43, 0.33, 0.38]

        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, classes, img, mode="ow2_enemy_red", filter_viewmodel=False, confidences=confs
        )
        self.assertEqual(reasons.get(0), "ally")
        self.assertEqual(reasons.get(1), "hud_icon")
        self.assertNotIn(2, reasons)

        # End-to-end pipeline wires confidences through cleanly.
        pipe = AimPipeline()
        cfg_ow = SimpleNamespace(
            disable_headshot=False, hideout_targets=False, body_y_offset=0.24,
            AI_conf=0.2, aim_visibility_mode="off", aim_visibility_iou=0.15,
            aim_tracker_required=False, aim_track_max_gap_ms=150.0,
            mouse_lock_target=False, aim_head_hold_ms=180.0, disable_tracker=False,
            aim_game_profile="ow2", aim_team_filter="auto", aim_filter_viewmodel=False,
            aim_ignore_ally_occluded=True,
        )
        res = pipe.process_detections(
            boxes[:2], [0, 1], [0.43, 0.33], 1.0, cfg_ow, 208.0, 208.0, 416, 416,
            image_bgr=img, detected_game="ow2",
        )
        self.assertIsNone(res.target)
        self.assertEqual(set(res.suppressed_reasons), {"ally", "hud_icon"})

    def test_ow2_high_lock_strength_2frame_lag_jitter_calm_and_no_gain_self_destruct(self):
        # 1. Static hold under 29ms OW2 delay + +/-2.5px YOLO noise at MAX GLUE (1.00) must stay calm
        #    without self-sustaining screen-shaking limit cycles.
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.0066,
            sensitivity=10.0,
            horizontal_fov_deg=103.0,
            monitor_width=2560,
            monitor_height=1440,
            capture_width=416,
            capture_height=416,
            smoothing=0.65,
            max_counts_per_frame=72.0,
            max_target_speed_deg_s=140.0,
            input_lag_ms=8.0,
            lock_strength=1.00,
        )
        rng = np.random.default_rng(7)
        ctrl = AimController(p)
        cam_hist = [(0.0, 0.0)]
        cam_true = 0.0
        late_errs = []
        late_mvs = []
        for f in range(45):
            t_cap = f / 60.0 + float(rng.uniform(-0.0015, 0.0015))
            t_sent = t_cap + 0.007
            t_hit = t_sent + 0.022
            vis_cam = 0.0
            for ts, c in cam_hist:
                if t_cap >= ts:
                    vis_cam = c
            err = 6.0 - vis_cam
            ox, _ = ctrl.angle_to_pixel_offset(err, 0.0)
            out = ctrl.process(208.0 + ox + float(rng.normal(0.0, 2.5)), 208.0, 1, timestamp=t_cap, sent_time=t_sent, active=True)
            cam_true += out.move_x / ctrl._counts_per_deg_x
            cam_hist.append((t_hit, cam_true))
            if f >= 12:
                late_errs.append(abs(err))
                late_mvs.append(abs(out.move_x))
        self.assertLess(max(late_errs), 0.55)
        self.assertLess(max(late_mvs), 15)

        # 2. Valid calibrated eff_gain_scale=3.4 at normal 10ms lag must NOT self-destruct down during gentle strafe.
        ctrl_cal = AimController(AimParameters(**{**p.__dict__, "sensitivity": 3.0}))
        ctrl_cal.eff_gain_scale = 3.4
        ctrl_cal.est_lag_s = 0.010
        out_init = ctrl_cal.process(260.0, 208.0, 2, timestamp=1.000, sent_time=1.005, active=True)
        cam_true2 = (out_init.move_x / ctrl_cal._counts_per_deg_x) * 3.4
        cam_hist2 = [(1.000, 0.0), (1.005, cam_true2)]
        for i in range(1, 35):
            t_cap = 1.000 + i * (1.0 / 60.0)
            t_sent = t_cap + 0.004
            vis_cam = 0.0
            for ts, c in cam_hist2:
                if t_cap - ts >= 0.010:
                    vis_cam = c
            # Target walks slowly right with true 3.4x ratio
            tx = 3.0 + 3.0 * (i / 60.0)
            ox, _ = ctrl_cal.angle_to_pixel_offset(tx - vis_cam, 0.0)
            out2 = ctrl_cal.process(208.0 + ox, 208.0, 2, timestamp=t_cap, sent_time=t_sent, active=True)
            cam_true2 += (out2.move_x / ctrl_cal._counts_per_deg_x) * 3.4
            cam_hist2.append((t_sent, cam_true2))
        self.assertGreaterEqual(ctrl_cal.eff_gain_scale, 2.7)

    def test_non_game_launcher_pauses_hotkey_free_auto_aim(self):
        from logic.game_profiles import is_non_game_window
        from logic.config_watcher import cfg

        self.assertTrue(is_non_game_window("", r"C:\Program Files (x86)\Battle.net\Battle.net.exe"))
        self.assertTrue(is_non_game_window("", r"C:\Windows\explorer.exe"))
        self.assertFalse(is_non_game_window("", r"C:\Games\Overwatch\Overwatch.exe"))

        saved = {
            k: sys.modules.get(k)
            for k in ("logic.visual", "logic.shooting", "logic.platform", "logic.ghub", "logic.mouse")
        }
        orig_auto = cfg.mouse_auto_aim
        orig_profile = cfg.aim_game_profile
        try:
            moves = []
            pressed = set()
            fake_visual = ModuleType("logic.visual")
            fake_visual.visuals = SimpleNamespace(
                draw_target_line=lambda *a, **k: None,
                draw_predicted_position=lambda *a, **k: None,
                draw_history_point_add_point=lambda *a, **k: None,
                draw_bScope=lambda *a, **k: None,
                clear=lambda *a, **k: None,
            )
            fake_shooting = ModuleType("logic.shooting")
            fake_shooting.shooting = SimpleNamespace(submit=lambda *a, **k: None, stop=lambda *a, **k: None)
            fake_platform = ModuleType("logic.platform")
            fake_platform.IS_WINDOWS = False
            fake_platform.input_backend = SimpleNamespace(
                mode="win32",
                last_dispatch_info={"backend": "win32_mouse_event"},
                move_mouse=lambda dx, dy: moves.append((int(dx), int(dy))) or True,
                is_pressed=lambda k: k in pressed,
            )
            sys.modules["logic.visual"] = fake_visual
            sys.modules["logic.shooting"] = fake_shooting
            sys.modules["logic.platform"] = fake_platform
            sys.modules.pop("logic.mouse", None)

            cfg.mouse_auto_aim = True
            cfg.aim_game_profile = "auto"

            import logic.mouse as mouse_mod
            with (
                patch.object(mouse_mod, "detect_foreground_game", return_value=None),
                patch.object(mouse_mod, "detect_foreground_game_state", return_value=(None, False)),
                patch.object(mouse_mod, "is_foreground_non_game", return_value=True),
            ):
                m = mouse_mod.MouseThread()
                m._last_game_poll = 0.0
                m.poll_game_profile(force=True)
                self.assertFalse(m.is_aim_active())
                self.assertFalse(m.is_lock_track_active())
                self.assertFalse(m.move_mouse(25, 0, False))
                self.assertEqual(moves, [])
        finally:
            cfg.mouse_auto_aim = orig_auto
            cfg.aim_game_profile = orig_profile
            sys.modules.pop("logic.mouse", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class TestMultiEnemyLockAndHotkeyRecorder(unittest.TestCase):
    def test_strict_hold_alias_collision_and_tracker_swap_no_ping_pong(self):
        from logic.tracking import SimpleTracker

        # 1. Alias collision / tracker swap regression:
        # Frame 1: Locked onto Enemy A (body_tid=92, head_tid=91) near y=240; Enemy B at y=65 is forbidden.
        sel = TargetSelector(SelectorConfig(
            center_x=208.0, center_y=208.0, capture_width=416, capture_height=416,
            hold_release_ms=240.0, lock_strength=1.00,
        ))
        a_body1 = Candidate(0, x=210.0, y=245.0, w=80.0, h=140.0, cls=0, confidence=0.70, track_id=92, xyxy=(170, 175, 250, 315))
        a_head1 = Candidate(1, x=210.0, y=200.0, w=32.0, h=32.0, cls=1, confidence=0.75, track_id=91, xyxy=(194, 184, 226, 216))
        b_body1 = Candidate(2, x=215.0, y=65.0, w=70.0, h=120.0, cls=0, confidence=0.60, track_id=93, xyxy=(180, 5, 250, 125))
        pick1 = sel.select([a_body1, a_head1, b_body1], now=1.000, aim_active=True, strict_lock=True)
        self.assertIsNotNone(pick1)
        lock_id = pick1.lock_id

        # Frame 2: Tracker swapped old body_tid=92 up onto Enemy B (y=65)! Real Enemy A got tid=94 + head=91.
        # Strict hold MUST stay on Enemy A (tid=94, y~200), purge old 92 from alias_ids into forbidden,
        # and NEVER ping-pong to Enemy B if Enemy A flickers out on Frame 3.
        a_body2 = Candidate(0, x=202.0, y=245.0, w=80.0, h=140.0, cls=0, confidence=0.72, track_id=94, xyxy=(162, 175, 242, 315))
        a_head2 = Candidate(1, x=202.0, y=200.0, w=32.0, h=32.0, cls=1, confidence=0.76, track_id=91, xyxy=(186, 184, 218, 216))
        b_swapped = Candidate(2, x=215.0, y=65.0, w=70.0, h=120.0, cls=0, confidence=0.66, track_id=92, xyxy=(180, 5, 250, 125))
        pick2 = sel.select([a_body2, a_head2, b_swapped], now=1.016, aim_active=True, strict_lock=True)
        self.assertIsNotNone(pick2)
        self.assertEqual(pick2.lock_id, lock_id)
        self.assertEqual(pick2.track_id, 94)
        self.assertGreater(pick2.y, 170.0)
        self.assertIn(92, sel._hold_lock.forbidden_track_ids)

        # Frame 3: Real Enemy A (94/91) drops for 1 frame leaving ONLY hijacked b_swapped (tid=92) -> MUST hold None!
        self.assertIsNone(sel.select([b_swapped], now=1.032, aim_active=True, strict_lock=True))

        # 2. Tracker cam_comp distance sanity guard: a distant enemy 280px away must NOT steal TID on 50px camera move.
        tr = SimpleTracker()
        ids1 = tr.update(np.array([[220.0, 160.0, 260.0, 240.0]], dtype=np.float32), [0], [0.9], 1.000)
        ids2 = tr.update(
            np.array([[10.0, 160.0, 50.0, 240.0]], dtype=np.float32),
            [0],
            [0.9],
            1.016,
            cam_shift_px=(40.0, 0.0),
        )
        self.assertNotEqual(ids2[0], ids1[0])

    def test_missing_target_does_not_blacklist_new_distant_enemy_and_suppresses_mercy_revive(self):
        from logic.team_filter import filter_ally_and_viewmodel_with_reasons

        # 1. Brand-new enemy entering far left while locked right-edge enemy A vanished must NOT be blacklisted.
        sel = TargetSelector(SelectorConfig(
            center_x=208.0, center_y=208.0, capture_width=416, capture_height=416,
            hold_release_ms=200.0,
        ))
        a = Candidate(0, x=230.0, y=195.0, w=36.0, h=80.0, cls=0, confidence=0.80, track_id=65, xyxy=(212, 155, 248, 235))
        b = Candidate(1, x=130.0, y=220.0, w=36.0, h=80.0, cls=0, confidence=0.80, track_id=63, xyxy=(112, 180, 148, 260))
        self.assertEqual(sel.select([a, b], now=1.000, aim_active=True, strict_lock=True).track_id, 65)

        c_new_far = Candidate(0, x=30.0, y=240.0, w=38.0, h=85.0, cls=0, confidence=0.75, track_id=81, xyxy=(11, 198, 49, 282))
        self.assertIsNone(sel.select([c_new_far], now=1.080, aim_active=True, strict_lock=True))
        self.assertNotIn(81, sel._hold_lock.forbidden_track_ids)

        # Past hold_release_ms, c_new_far acquires immediately.
        picked = sel.select([c_new_far], now=1.240, aim_active=True, strict_lock=True)
        self.assertIsNotNone(picked)
        self.assertEqual(picked.track_id, 81)

        # 2. OW2 circular white Mercy revive soul badge (conf=0.23, zero red outline) suppressed as hud_icon,
        #    while real dim red-outlined peeking enemy (conf=0.24) stays kept.
        img = np.full((320, 320, 3), 40, dtype=np.uint8)
        # Badge box [40, 40, 80, 80] with thick bright white circular border.
        img[40:46, 40:80] = (235, 235, 235)
        img[74:80, 40:80] = (235, 235, 235)
        img[40:80, 40:46] = (235, 235, 235)
        img[40:80, 74:80] = (235, 235, 235)
        # Real enemy box [180, 120, 220, 210] with vivid red edge outline.
        img[122:208, 181:185] = (20, 20, 240)
        img[122:208, 215:219] = (20, 20, 240)
        reasons = filter_ally_and_viewmodel_with_reasons(
            [[40.0, 40.0, 80.0, 80.0], [180.0, 120.0, 220.0, 210.0]],
            [0, 0],
            img,
            mode="ow2_enemy_red",
            filter_viewmodel=False,
            confidences=[0.23, 0.24],
        )
        self.assertEqual(reasons.get(0), "hud_icon")
        self.assertNotIn(1, reasons)

    def test_hotkey_recorder_side_button_capture_save_and_ow2_15_sens_mapping(self):
        import shutil
        from logic.buttons import Buttons
        from logic.hotkey_recorder import record_hotkey_once, save_hotkey_to_config
        from logic.aim_profile import effective_values

        root = pathlib.Path(__file__).resolve().parent.parent

        # 1. Recorder ignores initial held Enter(13), captures mouse forward side button VK=6 -> X2MouseButton.
        seq = iter([
            set(),      # Enter settled
            set(),
            set(),
            {0x06},     # Mouse side forward button pressed (X2MouseButton)
        ])
        state = {"down": {13}, "t": 0.0}

        def fake_state(vk: int) -> bool:
            return vk in state["down"]

        def fake_sleep(dt: float) -> None:
            state["t"] += dt
            try:
                state["down"] = next(seq)
            except StopIteration:
                pass

        captured = record_hotkey_once(
            timeout_s=5.0,
            key_state_fn=fake_state,
            sleep_fn=fake_sleep,
            clock_fn=lambda: state["t"],
        )
        self.assertEqual(captured, "X2MouseButton")

        # Arbitrary unknown VK code resolves cleanly via VK_0xXX fallback & works in Buttons.get_key_code().
        self.assertEqual(Buttons.name_from_vk(0xE8), "VK_0xE8")
        self.assertEqual(Buttons.get_key_code("VK_0xE8"), 0xE8)
        self.assertEqual(Buttons.get_key_code("F15"), 126)

        # Save to isolated temp copy of config.ini and reload.
        with tempfile.TemporaryDirectory() as td:
            tmp_cfg = pathlib.Path(td) / "config.ini"
            shutil.copy(root / "config.ini", tmp_cfg)
            save_hotkey_to_config("hotkey_lock_track", captured, config_path=tmp_cfg, disable_auto_aim=True)
            reloaded = Config(path=tmp_cfg, window_names_path=root / "window_names.txt")
            self.assertFalse(reloaded.mouse_auto_aim)
            self.assertEqual(reloaded.hotkey_lock_track, "X2MouseButton")
            self.assertEqual(reloaded.hotkey_lock_track_list, ["X2MouseButton"])

            # Verify live OW2 15% sensitivity mapping produces exact 1 / (0.0066 * 15) = 10.101 counts/deg.
            params_ow2 = build_parameters(reloaded, 2560, 1440, detected_game="ow2", capture_width=416, capture_height=416)
            eff = effective_values(params_ow2)
            self.assertAlmostEqual(params_ow2.sensitivity, 15.0)
            self.assertAlmostEqual(params_ow2.yaw_deg_per_count, 0.0066)
            self.assertAlmostEqual(eff["counts_per_deg_x"], 1.0 / (0.0066 * 15.0), places=4)

    def test_makcu_com5_115200_config_stays_at_115200_and_cli_respects_config(self):
        from logic.makcu import MakcuConfig, MakcuMouse, MAKCU_FALLBACK_BAUD, resolve_cli_makcu_config

        root = pathlib.Path(__file__).resolve().parent.parent
        c_real = Config(path=root / "config.ini", window_names_path=root / "window_names.txt")
        self.assertTrue(c_real.makcu_move)
        self.assertTrue(c_real.makcu_shoot)
        self.assertFalse(c_real.mouse_ghub)
        self.assertEqual(c_real.makcu_port, "COM5")
        self.assertEqual(int(c_real.makcu_baudrate), 115200)

        cli_cfg = resolve_cli_makcu_config(cfg_obj=c_real)
        self.assertEqual(cli_cfg.port, "COM5")
        self.assertEqual(cli_cfg.baudrate, 115200)
        self.assertTrue(cli_cfg.bit16_move)

        cli_override = resolve_cli_makcu_config(cfg_obj=c_real, port="COM7", baudrate=4000000, no_auto_baud=True)
        self.assertEqual(cli_override.port, "COM7")
        self.assertEqual(cli_override.baudrate, 4000000)
        self.assertFalse(cli_override.auto_baud)

        # Explicitly configuring baudrate=115200 on COM5 stays cleanly at 115200 without attempting 4M upgrade.
        from test_aim_suite import _FakeSerial
        holder = []
        dev = MakcuMouse(
            MakcuConfig(port="COM5", baudrate=MAKCU_FALLBACK_BAUD, auto_baud=True),
            serial_factory=lambda **kw: (holder.append(_FakeSerial(mode="v4_115200", **kw)) or holder[-1]),
            auto_connect=True,
        )
        self.assertTrue(dev.is_connected)
        self.assertEqual(dev.connected_port, "COM5")
        self.assertEqual(dev.active_baudrate, 115200)
        self.assertFalse(any(b"km.baud(4000000)" in p for _, p in holder[-1].sent))
        dev.close()

    def test_makcu_query_button_and_uipi_hardware_fallback_activates_lock(self):
        from logic.makcu import MakcuConfig, MakcuMouse, MAKCU_FALLBACK_BAUD
        from test_aim_suite import _FakeSerial

        class _ButtonSerial(_FakeSerial):
            def __init__(self, button_states=None, **kw):
                super().__init__(**kw)
                self.button_states = dict(button_states or {})

            def write(self, data: bytes) -> int:
                text = data.decode("ascii", errors="ignore").strip()
                if text in {"km.left()", "km.right()", "km.middle()", "km.ms1()", "km.ms2()"}:
                    self.sent.append((self.baudrate, bytes(data)))
                    val = 1 if self.button_states.get(text, False) else 0
                    self._rx.extend(f"{text}\n{val}\r\n>>> ".encode("ascii"))
                    return len(data)
                return super().write(data)

        ser = _ButtonSerial(
            port="COM5",
            baudrate=MAKCU_FALLBACK_BAUD,
            mode="v4_115200",
            button_states={"km.ms2()": True, "km.ms1()": False},
        )
        dev = MakcuMouse(
            MakcuConfig(port="COM5", baudrate=MAKCU_FALLBACK_BAUD, auto_baud=False),
            serial_factory=lambda **kw: ser,
            auto_connect=True,
        )
        self.assertTrue(dev.query_button("X2MouseButton"))
        self.assertFalse(dev.query_button("X1MouseButton"))
        self.assertIsNone(dev.query_button("CapsLock"))

        saved = {k: sys.modules.get(k) for k in ("logic.visual", "logic.shooting", "logic.platform", "logic.ghub", "logic.mouse")}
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
                move_mouse=lambda *a, **k: False,
                is_pressed=lambda *a, **k: False,  # Simulates Win32 GetAsyncKeyState blocked by UIPI
            )
            sys.modules["logic.visual"] = fake_visual_mod
            sys.modules["logic.shooting"] = fake_shooting_mod
            sys.modules["logic.platform"] = fake_platform_mod
            sys.modules.pop("logic.mouse", None)

            import logic.mouse as mouse_mod
            from logic.config_watcher import cfg

            orig = (
                cfg.makcu_move, cfg.mouse_ghub, cfg.arduino_move, cfg.mouse_rzr,
                cfg.mouse_auto_aim, cfg.hotkey_lock_track, list(getattr(cfg, "hotkey_lock_track_list", [])),
                cfg.hotkey_targeting, list(getattr(cfg, "hotkey_targeting_list", [])),
            )
            try:
                cfg.makcu_move = True
                cfg.mouse_ghub = False
                cfg.arduino_move = False
                cfg.mouse_rzr = False
                cfg.mouse_auto_aim = False
                cfg.hotkey_lock_track = "X2MouseButton"
                cfg.hotkey_lock_track_list = ["X2MouseButton"]
                cfg.hotkey_targeting = "None"
                cfg.hotkey_targeting_list = []

                m = mouse_mod.MouseThread()
                m.makcu = dev
                m._detected_game = "ow2"
                m._foreground_is_elevated = True
                ser.sent.clear()

                from unittest.mock import patch
                with patch.object(mouse_mod, "detect_foreground_game_state", return_value=("ow2", False)), \
                     patch.object(mouse_mod, "_is_foreground_process_elevated", return_value=True):
                    self.assertTrue(m.get_lock_track_key_state())
                    self.assertTrue(m.is_lock_track_active())
                    self.assertTrue(m.is_aim_active())

                    out = m.process_data({
                        "x": m.center_x + 40.0, "y": m.center_y,
                        "box_x": m.center_x + 40.0, "box_y": m.center_y,
                        "w": 36.0, "h": 60.0, "cls": 0, "track_id": 9, "timestamp": 30.0,
                    })
                    self.assertGreater(out.move_x, 0)
                    self.assertTrue(any(p.startswith(b"km.move(") for _, p in ser.sent))
            finally:
                (
                    cfg.makcu_move, cfg.mouse_ghub, cfg.arduino_move, cfg.mouse_rzr,
                    cfg.mouse_auto_aim, cfg.hotkey_lock_track, cfg.hotkey_lock_track_list,
                    cfg.hotkey_targeting, cfg.hotkey_targeting_list,
                ) = orig
        finally:
            dev.close()
            sys.modules.pop("logic.mouse", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_auto_aim_strict_lock_and_manual_switch_target_cycles_cleanly(self):
        from logic.target_selector import Candidate, SelectorConfig, TargetSelector

        sel_cfg = SelectorConfig(
            center_x=160.0,
            center_y=160.0,
            capture_width=320,
            capture_height=320,
            disable_headshot=True,
            bone_mode="upper_body",
            lock_strength=0.90,
            hold_release_ms=300.0,
        )
        sel = TargetSelector(sel_cfg)

        def make_enemies(positions):
            out = []
            for idx, (tid, cx, cy) in enumerate(positions):
                out.append(
                    Candidate(
                        index=idx,
                        x=cx,
                        y=cy,
                        w=36.0,
                        h=72.0,
                        cls=0,
                        confidence=0.92,
                        track_id=tid,
                        xyxy=(cx - 18.0, cy - 36.0, cx + 18.0, cy + 36.0),
                        hits=5,
                    )
                )
            return out

        # Frame 1: Auto-aim strict lock picks Enemy A closest to crosshair (160, 160).
        scene_abc = make_enemies([(1, 162.0, 160.0), (2, 225.0, 160.0), (3, 285.0, 160.0)])
        t1 = sel.select(scene_abc, now=1.00, aim_active=True, strict_lock=True)
        self.assertEqual(t1.track_id, 1)

        # Enemy B rushes closer to center than A, but strict lock refuses to jump without hotkey.
        scene_b_closer = make_enemies([(1, 150.0, 160.0), (2, 161.0, 160.0), (3, 285.0, 160.0)])
        t2 = sel.select(scene_b_closer, now=1.02, aim_active=True, strict_lock=True)
        self.assertEqual(t2.track_id, 1)

        # Press switch_target hotkey while crosshair sits dead-on A -> jumps cleanly to B.
        scene_on_a = make_enemies([(1, 160.0, 160.0), (2, 225.0, 160.0), (3, 285.0, 160.0)])
        t3 = sel.select(scene_on_a, now=1.10, aim_active=True, strict_lock=True, switch_target=True)
        self.assertEqual(t3.track_id, 2)

        # Subsequent hold frames stay locked on B even though A sits right on crosshair.
        t4 = sel.select(scene_on_a, now=1.14, aim_active=True, strict_lock=True, switch_target=False)
        self.assertEqual(t4.track_id, 2)

        # Press switch_target again -> advances B -> C without ping-ponging back to A.
        t5 = sel.select(scene_on_a, now=1.22, aim_active=True, strict_lock=True, switch_target=True)
        self.assertEqual(t5.track_id, 3)

        # Press switch_target again -> wraps around cleanly C -> A -> B -> C.
        t6 = sel.select(scene_on_a, now=1.34, aim_active=True, strict_lock=True, switch_target=True)
        self.assertEqual(t6.track_id, 1)
        t7 = sel.select(scene_on_a, now=1.46, aim_active=True, strict_lock=True, switch_target=True)
        self.assertEqual(t7.track_id, 2)

        # If currently locked enemy disappears (behind wall during hold_release_ms),
        # pressing switch immediately switches to Enemy C instead of returning None to wait.
        scene_no_b = make_enemies([(1, 160.0, 160.0), (3, 285.0, 160.0)])
        hold_wait = sel.select(scene_no_b, now=1.50, aim_active=True, strict_lock=True, switch_target=False)
        self.assertIsNone(hold_wait)
        sw_immediate = sel.select(scene_no_b, now=1.54, aim_active=True, strict_lock=True, switch_target=True)
        self.assertIn(sw_immediate.track_id, (1, 3))

        # 1v1 solo target: tapping switch must keep locking the sole enemy instead of returning None.
        solo = make_enemies([(3, 180.0, 160.0)])
        s1 = sel.select(solo, now=2.00, aim_active=True, strict_lock=True)
        self.assertEqual(s1.track_id, 3)
        s2 = sel.select(solo, now=2.10, aim_active=True, strict_lock=True, switch_target=True)
        self.assertIsNotNone(s2)
        self.assertEqual(s2.track_id, 3)

        # Tracker disabled mode (track_id=None): spatial signature prevents switching back onto same box.
        sel.reset()
        no_tid = make_enemies([(None, 160.0, 160.0), (None, 245.0, 160.0)])
        nt1 = sel.select(no_tid, now=3.00, aim_active=True, strict_lock=True)
        self.assertAlmostEqual(nt1.x, 160.0)
        nt2 = sel.select(no_tid, now=3.10, aim_active=True, strict_lock=True, switch_target=True)
        self.assertAlmostEqual(nt2.x, 245.0)
        nt3 = sel.select(no_tid, now=3.14, aim_active=True, strict_lock=True, switch_target=False)
        self.assertAlmostEqual(nt3.x, 245.0)

    def test_auto_aim_switch_trigger_makcu_uipi_and_pause_toggle_and_recorder(self):
        import shutil
        from unittest.mock import patch
        from logic.makcu import MakcuConfig, MakcuMouse, MAKCU_FALLBACK_BAUD
        from logic.hotkey_recorder import save_hotkey_to_config
        from test_aim_suite import _FakeSerial
        import helper_api

        class _SwitchSerial(_FakeSerial):
            def __init__(self, **kw):
                super().__init__(**kw)
                self.ms2_down = False

            def write(self, data: bytes) -> int:
                text = data.decode("ascii", errors="ignore").strip()
                if text == "km.ms2()":
                    self.sent.append((self.baudrate, bytes(data)))
                    val = 1 if self.ms2_down else 0
                    self._rx.extend(f"km.ms2()\n{val}\r\n>>> ".encode("ascii"))
                    return len(data)
                if text in {"km.left()", "km.right()", "km.middle()", "km.ms1()"}:
                    self._rx.extend(f"{text}\n0\r\n>>> ".encode("ascii"))
                    return len(data)
                return super().write(data)

        class _BoxList:
            def __init__(self, xyxy_rows, cls_rows, conf_rows):
                self.xyxy = np.asarray(xyxy_rows, dtype=np.float32)
                self.cls = np.asarray(cls_rows, dtype=np.float32)
                self.conf = np.asarray(conf_rows, dtype=np.float32)

            def __len__(self):
                return len(self.xyxy)

        class _ResultFrame:
            def __init__(self, xyxy_rows, cls_rows, conf_rows):
                self.boxes = _BoxList(xyxy_rows, cls_rows, conf_rows)

        ser = _SwitchSerial(port="COM5", baudrate=MAKCU_FALLBACK_BAUD, mode="v4_115200")
        dev = MakcuMouse(
            MakcuConfig(port="COM5", baudrate=MAKCU_FALLBACK_BAUD, auto_baud=False),
            serial_factory=lambda **kw: ser,
            auto_connect=True,
        )

        saved = {
            k: sys.modules.get(k)
            for k in (
                "logic.visual", "logic.shooting", "logic.platform",
                "logic.ghub", "logic.mouse", "logic.hotkeys_watcher", "logic.frame_parser",
            )
        }
        try:
            win32_pressed: set[str] = set()
            fake_visual_mod = ModuleType("logic.visual")
            fake_visual_mod.visuals = SimpleNamespace(
                clear=lambda: None,
                draw_target_line=lambda *a, **k: None,
                draw_predicted_position=lambda *a, **k: None,
                draw_history_point_add_point=lambda *a, **k: None,
                draw_bScope=lambda *a, **k: None,
                draw_speed=lambda *a, **k: None,
                draw_boxes=lambda *a, **k: None,
            )
            fake_shooting_mod = ModuleType("logic.shooting")
            fake_shooting_mod.shooting = SimpleNamespace(submit=lambda *a, **k: None)
            fake_platform_mod = ModuleType("logic.platform")
            fake_platform_mod.input_backend = SimpleNamespace(
                move_mouse=lambda *a, **k: False,
                is_pressed=lambda key: str(key) in win32_pressed,
            )
            fake_capture_mod = ModuleType("logic.capture")
            fake_capture_mod.capture = SimpleNamespace(Quit=lambda: None, restart=lambda: None)
            saved["logic.capture"] = sys.modules.get("logic.capture")
            sys.modules["logic.visual"] = fake_visual_mod
            sys.modules["logic.shooting"] = fake_shooting_mod
            sys.modules["logic.platform"] = fake_platform_mod
            sys.modules["logic.capture"] = fake_capture_mod

            # Avoid spawning HotkeysWatcher background thread during controlled synchronous test.
            import threading as _threading
            with patch.object(_threading.Thread, "start", lambda self: None):
                sys.modules.pop("logic.mouse", None)
                sys.modules.pop("logic.hotkeys_watcher", None)
                sys.modules.pop("logic.frame_parser", None)
                import logic.mouse as mouse_mod
                import logic.hotkeys_watcher as hw_mod
                import logic.frame_parser as fp_mod
                from logic.config_watcher import cfg

            orig = (
                cfg.makcu_move, cfg.mouse_ghub, cfg.arduino_move, cfg.mouse_rzr,
                cfg.mouse_auto_aim, cfg.aim_always_lock_track, cfg.aim_game_profile,
                cfg.aim_tracker_required, cfg.disable_headshot, cfg.disable_tracker,
                cfg.aim_team_filter, cfg.aim_filter_viewmodel, cfg.show_window, cfg.show_overlay,
                cfg.detection_window_width, cfg.detection_window_height,
                cfg.hotkey_targeting, list(getattr(cfg, "hotkey_targeting_list", [])),
                cfg.hotkey_lock_track, list(getattr(cfg, "hotkey_lock_track_list", [])),
                cfg.hotkey_switch_target, list(getattr(cfg, "hotkey_switch_target_list", [])),
                cfg.hotkey_pause,
            )
            try:
                cfg.makcu_move = True
                cfg.mouse_ghub = False
                cfg.arduino_move = False
                cfg.mouse_rzr = False
                cfg.mouse_auto_aim = True
                cfg.aim_always_lock_track = True
                cfg.aim_game_profile = "off"
                cfg.aim_tracker_required = False
                cfg.disable_headshot = True
                cfg.disable_tracker = False
                cfg.aim_team_filter = "off"
                cfg.aim_filter_viewmodel = False
                cfg.show_window = False
                cfg.show_overlay = False
                cfg.detection_window_width = 320
                cfg.detection_window_height = 320
                cfg.hotkey_targeting = "None"
                cfg.hotkey_targeting_list = []
                cfg.hotkey_lock_track = "None"
                cfg.hotkey_lock_track_list = []
                cfg.hotkey_switch_target = "X2MouseButton"
                cfg.hotkey_switch_target_list = ["X2MouseButton"]
                cfg.hotkey_pause = "F3"

                m = mouse_mod.mouse
                m.makcu = dev
                m._detected_game = "ow2"
                m._foreground_is_elevated = True
                m._foreground_is_own_window = False
                m._foreground_is_non_game = False

                fp = fp_mod.frameParser
                fp.pipeline.selector.reset()
                hw = hw_mod.hotkeys_watcher
                img = np.zeros((320, 320, 3), dtype=np.uint8)
                two_enemies = _ResultFrame(
                    [[144.0, 124.0, 176.0, 196.0], [234.0, 124.0, 266.0, 196.0]],
                    [0.0, 0.0],
                    [0.95, 0.90],
                )

                with patch.object(mouse_mod, "detect_foreground_game_state", return_value=("ow2", False)), \
                     patch.object(mouse_mod, "_is_foreground_process_elevated", return_value=True):
                    # 1) Default auto-aim active + strict lock engages on Enemy A (x=160).
                    res1 = fp.parse(two_enemies, image=img, timestamp=10.00)
                    self.assertIsNotNone(res1)
                    tid_a = res1.track_id

                    # 2) Press X2MouseButton via MAKCU serial (Win32 blocked by UIPI) -> switches to B.
                    ser.ms2_down = True
                    m._makcu_btn_cache.clear()
                    hw.process_hotkeys(False)  # Win32 reports False repeatedly under UIPI
                    res2 = fp.parse(two_enemies, image=img, timestamp=10.04)
                    self.assertIsNotNone(res2)
                    self.assertNotEqual(res2.track_id, tid_a)
                    tid_b = res2.track_id

                    # 3) Holding X2MouseButton across multiple ticks must NOT ping-pong back to A.
                    hw.process_hotkeys(False)
                    m._makcu_btn_cache.clear()
                    res3 = fp.parse(two_enemies, image=img, timestamp=10.08)
                    self.assertEqual(res3.track_id, tid_b)

                    # 4) Release then Win32 fast-tap (press+release before FrameParser runs) switches back to A.
                    ser.ms2_down = False
                    m._makcu_btn_cache.clear()
                    res_rel = fp.parse(two_enemies, image=img, timestamp=10.12)
                    self.assertEqual(res_rel.track_id, tid_b)

                    win32_pressed.add("X2MouseButton")
                    hw.process_hotkeys(False)
                    win32_pressed.discard("X2MouseButton")
                    hw.process_hotkeys(False)
                    res4 = fp.parse(two_enemies, image=img, timestamp=10.16)
                    self.assertEqual(res4.track_id, tid_a)

                    # 5) F3 Pause toggle works on rising edge and resets selector when paused.
                    self.assertEqual(hw.app_pause, 0)
                    win32_pressed.add("F3")
                    hw.process_hotkeys(False)
                    self.assertEqual(hw.app_pause, -1)
                    self.assertIsNone(fp.pipeline.selector.last_track_id)
                    win32_pressed.discard("F3")
                    hw.process_hotkeys(False)
                    self.assertEqual(hw.app_pause, -1)  # stays paused after key-up
                    win32_pressed.add("F3")
                    hw.process_hotkeys(False)
                    self.assertEqual(hw.app_pause, 0)
                    win32_pressed.discard("F3")
                    hw.process_hotkeys(False)
            finally:
                (
                    cfg.makcu_move, cfg.mouse_ghub, cfg.arduino_move, cfg.mouse_rzr,
                    cfg.mouse_auto_aim, cfg.aim_always_lock_track, cfg.aim_game_profile,
                    cfg.aim_tracker_required, cfg.disable_headshot, cfg.disable_tracker,
                    cfg.aim_team_filter, cfg.aim_filter_viewmodel, cfg.show_window, cfg.show_overlay,
                    cfg.detection_window_width, cfg.detection_window_height,
                    cfg.hotkey_targeting, cfg.hotkey_targeting_list,
                    cfg.hotkey_lock_track, cfg.hotkey_lock_track_list,
                    cfg.hotkey_switch_target, cfg.hotkey_switch_target_list,
                    cfg.hotkey_pause,
                ) = orig

            # 6) Recording hotkey_switch_target never turns off mouse_auto_aim (CLI and helper_api).
            root = pathlib.Path(__file__).resolve().parent.parent
            with tempfile.TemporaryDirectory() as td:
                tmp_cfg = pathlib.Path(td) / "config.ini"
                shutil.copy(root / "config.ini", tmp_cfg)
                save_hotkey_to_config("hotkey_switch_target", "Tab", config_path=tmp_cfg, disable_auto_aim=False)
                reloaded = Config(path=tmp_cfg, window_names_path=root / "window_names.txt")
                self.assertTrue(reloaded.mouse_auto_aim)
                self.assertEqual(reloaded.hotkey_switch_target, "Tab")

                with patch.object(helper_api, "CONFIG_PATH", tmp_cfg), \
                     patch("logic.hotkey_recorder.record_hotkey_once", return_value="X2MouseButton"):
                    res_api = helper_api.api_record_hotkey(
                        helper_api.HotkeyRecordRequest(field="hotkey_switch_target", disable_auto_aim=True)
                    )
                    self.assertTrue(res_api["ok"])
                    self.assertTrue(res_api["config"]["mouse_auto_aim"])
                    self.assertEqual(res_api["config"]["hotkey_switch_target"], ["X2MouseButton"])
        finally:
            dev.close()
            for mod_name in ("logic.frame_parser", "logic.hotkeys_watcher", "logic.mouse"):
                sys.modules.pop(mod_name, None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class Test20261226LogRegressionFixes(unittest.TestCase):
    def test_selector_split_overlap_does_not_poison_forbidden_and_size_jump_reacquires(self):
        scfg = SelectorConfig(
            center_x=208.0,
            center_y=208.0,
            capture_width=416,
            capture_height=416,
            head_hold_ms=140.0,
            lost_grace_ms=80.0,
            target_lock_mode="sticky",
            switch_delay_ms=60.0,
            switch_max_radius=0.55,
            lock_strength=0.90,
            hold_release_ms=160.0,
        )
        sel = TargetSelector(scfg)

        # Case A (seg=11 f=44..52): overlapping split boxes for the same entity (IoU < 0.65 but high min-area containment).
        box_a = Candidate(0, x=204.0, y=195.0, w=58.0, h=110.0, cls=0, confidence=0.82, track_id=95, xyxy=(175.0, 140.0, 233.0, 250.0))
        box_b = Candidate(1, x=205.0, y=182.0, w=42.0, h=74.0, cls=0, confidence=0.76, track_id=102, xyxy=(184.0, 145.0, 226.0, 219.0))
        bystander = Candidate(2, x=48.0, y=210.0, w=40.0, h=90.0, cls=0, confidence=0.85, track_id=300, xyxy=(28.0, 165.0, 68.0, 255.0))

        t1 = sel.select([box_a, box_b, bystander], now=10.000, aim_active=True, strict_lock=True)
        self.assertIsNotNone(t1)
        self.assertIsNotNone(sel._hold_lock)
        # Same-entity overlapping box (102) must NOT poison forbidden_track_ids, while true far bystander (300) IS forbidden.
        self.assertNotIn(102, sel._hold_lock.forbidden_track_ids)
        self.assertIn(300, sel._hold_lock.forbidden_track_ids)

        # Next frame: primary tid=95 drops out leaving only overlapping split tid=102 + bystander 300; must NOT return None.
        t2 = sel.select([box_b, bystander], now=10.014, aim_active=True, strict_lock=True)
        self.assertIsNotNone(t2)
        self.assertEqual(t2.track_id, 102)

        # Case B (seg=4 f=47->48 / f=128->130): huge box expansion (>10x area jump) while anchored over the same spot.
        sel_b = TargetSelector(scfg)
        partial_peek = Candidate(0, x=210.0, y=200.0, w=20.0, h=30.0, cls=0, confidence=0.65, track_id=68, xyxy=(200.0, 185.0, 220.0, 215.0))
        tb1 = sel_b.select([partial_peek], now=20.000, aim_active=True, strict_lock=True)
        self.assertIsNotNone(tb1)

        full_body = Candidate(0, x=212.0, y=218.0, w=88.0, h=170.0, cls=0, confidence=0.88, track_id=69, xyxy=(168.0, 133.0, 256.0, 303.0))
        tb2 = sel_b.select([full_body], now=20.015, aim_active=True, strict_lock=True)
        self.assertIsNotNone(tb2)
        self.assertEqual(tb2.track_id, 69)

    def test_aim_controller_resists_fast_cross_gain_runaway_and_smooth_cv_no_osc_stall(self):
        import math
        for ls in (0.90, 1.00):
            p = AimParameters(
                mode="angular",
                yaw_deg_per_count=0.0066,
                sensitivity=15.0,
                horizontal_fov_deg=103.0,
                monitor_width=2560,
                monitor_height=1440,
                capture_width=416,
                capture_height=416,
                smoothing=0.65,
                min_speed_multiplier=1.0,
                max_speed_multiplier=1.5,
                deadzone_counts=0.75,
                deadzone_deg=0.025,
                max_counts_per_frame=81.0,
                input_lag_ms=8.0,
                prediction_frames=1.25,
                prediction_max_ms=65.0,
                velocity_smoothing_ms=28.0,
                max_target_speed_deg_s=220.0,
                lock_strength=ls,
            )
            for speed_x in (30.0, 55.0):
                rng = np.random.default_rng(11)
                ctrl = AimController(p)
                fps = 75.0
                dt = 1.0 / fps
                pending = []
                cam_x = 0.0
                cam_y = 0.0
                late_errs = []
                osc_stalls = 0
                for i in range(int(1.2 * fps)):
                    t_cap = i * dt
                    still = []
                    for vt, dx, dy in pending:
                        if vt <= t_cap:
                            cam_x += dx
                            cam_y += dy
                        else:
                            still.append((vt, dx, dy))
                    pending = still
                    wx = -3.0 + speed_x * t_cap
                    wy = -0.8 + 4.0 * t_cap
                    rx = wx - cam_x
                    ry = wy - cam_y
                    ox, oy = ctrl.angle_to_pixel_offset(rx, ry)
                    px = 208.0 + ox + float(rng.normal(0.0, 1.5))
                    py = 208.0 + oy + float(rng.normal(0.0, 1.5))
                    t_sent = t_cap + 0.012
                    out = ctrl.process(px, py, 1, timestamp=t_cap, sent_time=t_sent, active=True)
                    pending.append((t_sent + 0.012, out.move_x / ctrl._counts_per_deg_x, out.move_y / ctrl._counts_per_deg_y))
                    if i >= 20:
                        late_errs.append(math.hypot(rx, ry))
                        if ctrl._osc_cooldown_x > 0:
                            osc_stalls += 1
                self.assertLess(ctrl.eff_gain_scale, 1.15, msg=f"ls={ls} spd={speed_x} scale={ctrl.eff_gain_scale}")
                self.assertEqual(osc_stalls, 0, msg=f"ls={ls} spd={speed_x} false osc cooldowns={osc_stalls}")
                rms = math.sqrt(float(np.mean(np.square(late_errs))))
                self.assertLess(rms, 0.65, msg=f"ls={ls} spd={speed_x} rms={rms}")

    def test_mouse_async_makcu_poll_nonblocking_on_warm_cache_and_sync_on_cold_clear(self):
        from logic.config_watcher import cfg

        root = pathlib.Path(__file__).resolve().parent.parent
        saved = {
            k: sys.modules.get(k)
            for k in ("logic.visual", "logic.shooting", "logic.ghub", "logic.capture", "logic.mouse")
        }
        orig_makcu_move = cfg.makcu_move
        orig_hw_sw = list(getattr(cfg, "hotkey_switch_target_list", ()))

        class _SlowMakcu:
            def __init__(self):
                self.is_connected = True
                self.connected_port = "COM5"
                self.active_baudrate = 115200
                self.state = True
                self.calls = 0

            def query_button(self, name, wait_s=0.020):
                self.calls += 1
                time.sleep(0.035)
                return self.state

            def cleanup(self):
                pass

        try:
            sys.modules["logic.visual"] = SimpleNamespace(
                visuals=SimpleNamespace(
                    clear=lambda: None,
                    draw_target_line=lambda *a, **k: None,
                    draw_predicted_position=lambda *a, **k: None,
                    draw_history_point_add_point=lambda *a, **k: None,
                    draw_bScope=lambda *a, **k: None,
                    draw_speed=lambda *a, **k: None,
                    draw_boxes=lambda *a, **k: None,
                )
            )
            sys.modules["logic.shooting"] = SimpleNamespace(
                shooting=SimpleNamespace(queue=queue.Queue(), makcu=None, submit=lambda *a, **k: None)
            )
            sys.modules["logic.ghub"] = SimpleNamespace(gHub=SimpleNamespace(is_available=lambda: False))
            sys.modules["logic.capture"] = SimpleNamespace(capture=SimpleNamespace(Quit=lambda: None, restart=lambda: None))

            # Temporarily disable hardware connect while instantiating MouseThread in unit test.
            cfg.makcu_move = False
            with patch.object(threading.Thread, "start", lambda self: None):
                sys.modules.pop("logic.mouse", None)
                import logic.mouse as mouse_mod

            cfg.makcu_move = True
            slow = _SlowMakcu()
            m = mouse_mod.mouse
            m.makcu = slow
            m._detected_game = "ow2"
            m._foreground_is_elevated = True
            m._makcu_btn_cache.clear()

            with patch.object(mouse_mod.input_backend, "is_pressed", return_value=False):
                # 1. Cold cache (empty) reads synchronously so tests clearing _makcu_btn_cache see immediate state.
                t0 = time.monotonic()
                self.assertTrue(m._is_key_pressed("X1MouseButton"))
                cold_elapsed = time.monotonic() - t0
                self.assertGreaterEqual(cold_elapsed, 0.025)
                self.assertEqual(slow.calls, 1)

                # 2. Stale warm cache returns immediately (< 12ms, non-blocking) and triggers background refresh.
                slow.state = False
                ts_old, _st, _sup = m._makcu_btn_cache["X1MouseButton"]
                m._makcu_btn_cache["X1MouseButton"] = (ts_old - 0.10, True, True)
                t1 = time.monotonic()
                warm_ret = m._is_key_pressed("X1MouseButton")
                warm_elapsed = time.monotonic() - t1
                self.assertTrue(warm_ret)
                self.assertLess(warm_elapsed, 0.012)

                # Wait briefly for async MakcuBtnPoll worker to commit refreshed state (False).
                deadline = time.monotonic() + 0.50
                while time.monotonic() < deadline:
                    cur = m._makcu_btn_cache.get("X1MouseButton")
                    if cur is not None and cur[1] is False:
                        break
                    time.sleep(0.010)
                self.assertFalse(m._is_key_pressed("X1MouseButton"))
                # Wait for MakcuBtnPoll thread cleanup so module unload is clean.
                worker = getattr(m, "_makcu_poll_worker", None)
                if worker is not None:
                    worker.join(timeout=0.50)
        finally:
            cfg.makcu_move = orig_makcu_move
            cfg.hotkey_switch_target_list = orig_hw_sw
            sys.modules.pop("logic.mouse", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class TestTensorRTExportAndAutoRebuild(unittest.TestCase):
    def test_helper_api_export_params_uses_ultralytics_84_quantize_and_static_cudagraph(self):
        import helper_api

        req = helper_api.ExportRequest(model_name="sunxds_0.8.0.pt", image_size=640, precision="half", add_nms=False)
        params = helper_api._export_params(req)
        self.assertEqual(params["format"], "engine")
        self.assertEqual(params["imgsz"], 640)
        self.assertFalse(params["dynamic"])
        self.assertTrue(params["simplify"])
        self.assertFalse(params["nms"])
        self.assertEqual(params["quantize"], 16)
        self.assertNotIn("half", params)

    def test_run_trt_auto_rebuild_from_pt_when_engine_fails_on_new_gpu(self):
        import importlib
        import shutil

        run_mod = importlib.import_module("run")
        from logic.config_watcher import cfg

        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            pt_file = td_path / "dummy.pt"
            eng_file = td_path / "dummy.engine"
            onnx_file = td_path / "dummy.onnx"
            pt_file.write_bytes(b"pt_weights")
            eng_file.write_bytes(b"stale_sm_engine")

            export_calls = []
            load_calls = []

            class _FakeYolo:
                def __init__(self, path, task="detect"):
                    self.path = str(path)
                    load_calls.append(self.path)
                    if self.path.endswith(".engine") and len(load_calls) == 1:
                        raise RuntimeError("TensorRT model exported with a different GPU architecture")

                def export(self, **kwargs):
                    export_calls.append(kwargs)
                    onnx_file.write_bytes(b"tmp_onnx")
                    eng_file.write_bytes(b"rebuilt_engine")
                    return str(eng_file)

                def predict(self, **kwargs):
                    return [SimpleNamespace(boxes=None)]

            orig_dev = cfg.AI_device
            orig_sz = cfg.ai_model_image_size
            try:
                cfg.AI_device = 0
                cfg.ai_model_image_size = 640
                with patch.object(run_mod, "YOLO", _FakeYolo), \
                     patch.object(run_mod.torch.cuda, "is_available", return_value=True), \
                     patch.object(run_mod.torch.cuda, "synchronize", return_value=None):
                    rebuilt_model = run_mod._load_model_with_trt_recovery(str(eng_file), warmup_image=None)
                self.assertEqual(len(export_calls), 1)
                self.assertEqual(export_calls[0]["format"], "engine")
                self.assertEqual(export_calls[0]["imgsz"], 640)
                self.assertEqual(export_calls[0].get("quantize"), 16)
                self.assertFalse(onnx_file.exists())
                self.assertEqual(rebuilt_model.path, str(eng_file))
                self.assertEqual(len(load_calls), 3)  # stale .engine -> .pt export -> rebuilt .engine
            finally:
                cfg.AI_device = orig_dev
                cfg.ai_model_image_size = orig_sz


class TestCommercialGradeUpgrades(unittest.TestCase):
    def test_session_diag_prunes_oldest_runs_by_count_and_size(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            old_dirs = []
            for i in range(5):
                d = root / f"run_20261201_00000{i}"
                d.mkdir(parents=True)
                f = d / "events.jsonl"
                f.write_bytes(b"x" * 20480)  # 20 KB each
                mtime = time.time() - (1000 - i * 100)
                os.utime(d, (mtime, mtime))
                os.utime(f, (mtime, mtime))
                old_dirs.append(d)

            rec = SessionDiagRecorder()
            try:
                cur_dir = rec.enable(
                    base_dir=root,
                    max_runs=3,
                    max_total_mb=0.05,  # ~51 KB cap -> keeps newest <=2 old dirs + 1 new dir
                )
                self.assertIsNotNone(cur_dir)
                self.assertTrue(cur_dir.exists())
                remaining = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("run_"))
                self.assertLessEqual(len(remaining), 3)
                # Oldest dirs must be evicted first, newest preserved.
                self.assertNotIn("run_20261201_000000", remaining)
                self.assertNotIn("run_20261201_000001", remaining)
                self.assertIn("run_20261201_000004", remaining)
            finally:
                rec.stop(timeout=1.0)

    def test_run_resolves_size_mismatched_engine_via_sidecar_without_clobbering_primary(self):
        import importlib
        import struct

        run_mod = importlib.import_module("run")
        from logic.config_watcher import cfg

        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            pt_file = td_path / "model.pt"
            eng640 = td_path / "model.engine"
            sidecar416 = td_path / "model_416.engine"
            pt_file.write_bytes(b"pt_bytes")

            def _make_header_bytes(sz: int) -> bytes:
                meta = json.dumps({"imgsz": [sz, sz], "args": {"dynamic": False, "nms": False}}).encode("utf-8")
                return struct.pack("<I", len(meta)) + meta + f"PLAN_{sz}".encode("ascii")

            orig_640_bytes = _make_header_bytes(640)
            eng640.write_bytes(orig_640_bytes)

            exports = []

            class _SidecarYolo:
                def __init__(self, path, task="detect"):
                    self.path = str(path)

                def export(self, **kwargs):
                    exports.append((self.path, kwargs.get("imgsz")))
                    out_eng = pathlib.Path(self.path).with_suffix(".engine")
                    out_eng.write_bytes(_make_header_bytes(int(kwargs["imgsz"])))
                    return str(out_eng)

            orig_sz = cfg.ai_model_image_size
            orig_dev = cfg.AI_device
            try:
                cfg.ai_model_image_size = 416
                cfg.AI_device = 0
                with patch.object(run_mod, "YOLO", _SidecarYolo), \
                     patch.object(run_mod.torch.cuda, "is_available", return_value=True):
                    resolved1 = run_mod._resolve_engine_path(str(eng640))
                    # Second resolution hits existing sidecar cache without exporting again.
                    resolved2 = run_mod._resolve_engine_path(str(eng640))

                self.assertEqual(pathlib.Path(resolved1), sidecar416)
                self.assertEqual(pathlib.Path(resolved2), sidecar416)
                self.assertEqual(len(exports), 1)
                self.assertEqual(exports[0][1], 416)
                self.assertEqual(eng640.read_bytes(), orig_640_bytes)
                self.assertTrue(pt_file.exists())
                # Ensure no leftover temp files remain.
                self.assertFalse((td_path / "model_416.tmp.pt").exists())
            finally:
                cfg.ai_model_image_size = orig_sz
                cfg.AI_device = orig_dev

    def test_aim_controller_coast_ads_and_recoil_y_damping(self):
        # 1. Coasting bridges 2-frame detection dropout on fast moving target cleanly.
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.0066,
            sensitivity=15.0,
            horizontal_fov_deg=103.0,
            monitor_width=2560,
            monitor_height=1440,
            capture_width=416,
            capture_height=416,
            smoothing=0.65,
            min_speed_multiplier=1.0,
            max_speed_multiplier=1.5,
            input_lag_ms=8.0,
            max_counts_per_frame=80.0,
            lock_strength=0.90,
            coast_ms=38.0,
        )
        ctrl = AimController(p)
        dt = 1.0 / 90.0
        pending = []
        cam_x = 0.0
        cam_y = 0.0
        for i in range(18):
            t_cap = i * dt
            still = []
            for vt, dx, dy in pending:
                if vt <= t_cap:
                    cam_x += dx
                    cam_y += dy
                else:
                    still.append((vt, dx, dy))
            pending = still
            wx = 36.0 * t_cap
            rx = wx - cam_x
            ox, _ = ctrl.angle_to_pixel_offset(rx, 0.0)
            out = ctrl.process(208.0 + ox, 208.0, 1, timestamp=t_cap, sent_time=t_cap + 0.005, active=True)
            pending.append((t_cap + 0.017, out.move_x / ctrl._counts_per_deg_x, out.move_y / ctrl._counts_per_deg_y))

        # Now drop detection for 2 frames (t=18*dt, 19*dt <= 38ms coast window): must emit rightward coasting moves!
        c1 = ctrl.coast(timestamp=18 * dt, sent_time=18 * dt + 0.004, active=True)
        c2 = ctrl.coast(timestamp=19 * dt, sent_time=19 * dt + 0.004, active=True)
        self.assertGreater(c1.move_x, 0)
        self.assertGreater(c2.move_x, 0)
        # Past coast_ms (> 38ms): stops cleanly at 0.
        c_exp = ctrl.coast(timestamp=17 * dt + 0.055, active=True)
        self.assertEqual(c_exp.move_x, 0)
        self.assertEqual(c_exp.move_y, 0)
        self.assertAlmostEqual(ctrl.eff_gain_scale, 1.0, places=2)

        # 2. ADS scaling attenuates output cleanly on toggle without causing eff_gain_scale overshoot.
        p_ads = AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=15.0,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=416, capture_height=416, smoothing=0.65,
            ads_scale=0.45,
        )
        ctrl_hip = AimController(p_ads)
        ctrl_ads = AimController(p_ads)
        ox_d, _ = ctrl_hip.angle_to_pixel_offset(3.0, 0.0)
        o_hip = ctrl_hip.process(208.0 + ox_d, 208.0, 1, timestamp=1.0, active=True, ads_active=False)
        o_ads = ctrl_ads.process(208.0 + ox_d, 208.0, 1, timestamp=1.0, active=True, ads_active=True)
        self.assertAlmostEqual(o_ads.move_x / max(1, o_hip.move_x), 0.45, delta=0.06)

        # 3. Recoil Y damping suppresses downward (+Y) velocity feedforward while firing.
        import copy
        p_rec = AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=15.0,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=416, capture_height=416, smoothing=0.65,
            input_lag_ms=8.0, prediction_frames=1.5, prediction_max_ms=65.0,
            recoil_y_damp=0.80,
        )
        c_nofire = AimController(p_rec)
        cam_r_y = 0.0
        for k in range(8):
            t_k = 10.0 + k * (1.0 / 60.0)
            wy_k = -0.3 + 25.0 * (k / 60.0)
            _, oy_k = c_nofire.angle_to_pixel_offset(0.0, wy_k - cam_r_y)
            ok_nf = c_nofire.process(208.0, 208.0 + oy_k, 7, timestamp=t_k, sent_time=t_k, active=True, firing=False)
            cam_r_y += ok_nf.move_y / c_nofire._counts_per_deg_y
        c_fire = copy.deepcopy(c_nofire)
        t_last = 10.0 + 8 * (1.0 / 60.0)
        wy_last = -0.3 + 25.0 * (8 / 60.0)
        _, oy_last = c_nofire.angle_to_pixel_offset(0.0, wy_last - cam_r_y)
        o_nf = c_nofire.process(208.0, 208.0 + oy_last, 7, timestamp=t_last, sent_time=t_last, active=True, firing=False)
        o_f = c_fire.process(208.0, 208.0 + oy_last, 7, timestamp=t_last, sent_time=t_last, active=True, firing=True)
        # Identical prior state: firing=True with recoil_y_damp must emit strictly less downward (+Y) lead & move than firing=False.
        self.assertLess(o_f.predicted_y, o_nf.predicted_y)
        self.assertLess(o_f.move_y, o_nf.move_y)

    def test_native_trt_detector_end_to_end_on_available_engine(self):
        root = pathlib.Path(__file__).resolve().parent.parent
        eng_path = root / "models" / "sunxds_0.8.0.engine"
        if not eng_path.is_file():
            self.skipTest("Local sunxds_0.8.0.engine not built on this machine")
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        try:
            import tensorrt  # noqa: F401
        except Exception:
            self.skipTest("TensorRT unavailable")

        from logic.trt_detector import NativeTRTDetector
        det = NativeTRTDetector(eng_path, device_index=0)
        frame = np.zeros((416, 416, 3), dtype=np.uint8)
        res = det.predict_frame(frame, conf=0.2, iou=0.50, max_det=32)
        self.assertTrue(hasattr(res, "boxes"))
        self.assertEqual(res.boxes.xyxy.shape[1], 4)
        self.assertIn("inference", res.speed)

    def test_duplicate_suppression_prefers_locked_and_tracker_handles_size_jump(self):
        from logic.tracking import SimpleTracker

        # 1. SimpleTracker keeps same ID when box jumps from partial occlusion to full body with high overlap.
        tr = SimpleTracker(iou_threshold=0.25, max_age_ms=350.0)
        b_full = np.array([[180.0, 110.0, 230.0, 240.0]], dtype=np.float32)  # 50x130=6500
        ids1 = tr.update(b_full, [0], [0.90], now=1.000)
        b_part = np.array([[186.0, 112.0, 224.0, 158.0]], dtype=np.float32)  # 38x46=1748 (ratio 0.27, high ov_min ~0.95)
        ids2 = tr.update(b_part, [0], [0.85], now=1.016)
        b_full2 = np.array([[181.0, 111.0, 231.0, 241.0]], dtype=np.float32)  # ratio 3.72x back to full body
        ids3 = tr.update(b_full2, [0], [0.88], now=1.032)
        self.assertEqual(ids1, ids2)
        self.assertEqual(ids2, ids3)

        # 2. TargetSelector duplicate suppression keeps locked target & completeness even when a split fragment scores +0.01 higher conf.
        sel = TargetSelector(SelectorConfig(
            center_x=208.0, center_y=208.0, capture_width=416, capture_height=416,
            target_lock_mode="sticky", head_hold_ms=180.0,
        ))
        main_body = Candidate(0, x=205.0, y=175.0, w=50.0, h=130.0, cls=0, confidence=0.50, track_id=110, xyxy=(180.0, 110.0, 230.0, 240.0))
        main_head = Candidate(1, x=205.0, y=132.0, w=16.0, h=16.0, cls=1, confidence=0.45, track_id=111, xyxy=(197.0, 124.0, 213.0, 140.0))
        c1 = sel.select([main_body, main_head], now=2.000, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c1)
        lock_id = c1.lock_id

        # Next frame: overlapping torso split fragment (no head) ticks up 0.01 conf higher than locked full body!
        main_body2 = Candidate(0, x=205.0, y=175.0, w=50.0, h=130.0, cls=0, confidence=0.49, track_id=110, xyxy=(180.0, 110.0, 230.0, 240.0))
        frag_body2 = Candidate(2, x=202.0, y=172.0, w=40.0, h=100.0, cls=0, confidence=0.51, track_id=112, xyxy=(182.0, 122.0, 222.0, 222.0))
        main_head2 = Candidate(1, x=205.0, y=132.0, w=16.0, h=16.0, cls=1, confidence=0.45, track_id=111, xyxy=(197.0, 124.0, 213.0, 140.0))
        c2 = sel.select([frag_body2, main_body2, main_head2], now=2.012, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c2)
        self.assertEqual(c2.lock_id, lock_id)
        self.assertAlmostEqual(c2.y, main_head2.y, delta=1.5)

    def test_strict_hold_blocks_bystander_reacquire_hijack(self):
        sel = TargetSelector(SelectorConfig(
            center_x=208.0, center_y=208.0, capture_width=416, capture_height=416,
            target_lock_mode="sticky", lost_grace_ms=40.0,
        ))
        a1 = Candidate(0, x=195.0, y=180.0, w=44.0, h=110.0, cls=0, confidence=0.88, track_id=232, xyxy=(173.0, 125.0, 217.0, 235.0))
        b1 = Candidate(1, x=96.0, y=180.0, w=42.0, h=106.0, cls=0, confidence=0.82, track_id=231, xyxy=(75.0, 127.0, 117.0, 233.0))
        c1 = sel.select([a1, b1], now=5.000, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c1)
        self.assertEqual(c1.track_id, 232)
        lock_id = c1.lock_id

        # Locked A (track 232) drops out while bystander B (track 231) shifts right and re-IDs as brand-new ID 235.
        # B's new box is closer to B's own forbidden zone (~44px) than to A's anchor (~65px) with zero IoU -> MUST be blocked!
        b_new = Candidate(0, x=130.0, y=180.0, w=42.0, h=106.0, cls=0, confidence=0.90, track_id=235, xyxy=(109.0, 127.0, 151.0, 233.0))
        c_drop = sel.select([b_new], now=5.060, aim_active=True, strict_lock=True)
        self.assertIsNone(c_drop)

        # True A reappears cleanly with track_id=232 -> still owned and recovered immediately!
        a_back = Candidate(0, x=197.0, y=180.0, w=44.0, h=110.0, cls=0, confidence=0.86, track_id=232, xyxy=(175.0, 125.0, 219.0, 235.0))
        c_rec = sel.select([a_back, b_new], now=5.075, aim_active=True, strict_lock=True)
        self.assertIsNotNone(c_rec)
        self.assertEqual(c_rec.track_id, 232)
        self.assertEqual(c_rec.lock_id, lock_id)

    def test_team_filter_rejects_static_props_hud_and_viewmodel_without_hurting_enemies(self):
        from logic.team_filter import filter_ally_and_viewmodel_with_reasons

        img = np.full((416, 416, 3), 24, dtype=np.uint8)
        # Box 3: real enemy silhouette with bright red OW2 outline ring -> MUST be kept!
        # BGR bright red (0, 20, 245) around enemy perimeter
        img[138:224, 198:201] = (15, 20, 245)
        img[138:224, 229:232] = (15, 20, 245)
        img[138:141, 198:232] = (15, 20, 245)

        boxes = np.array([
            [120.0, 100.0, 136.0, 196.0],   # 0: narrow vertical pole (bw=16, aspect=6.0), conf=0.38 -> prop_hud
            [100.0, 0.0, 190.0, 26.0],      # 1: top-border flat HUD bar (y1=0, aspect=0.289), conf=0.40 -> prop_hud
            [0.0, 340.0, 92.0, 415.0],      # 2: bottom-corner gun stub (touches bottom, conf=0.35) -> viewmodel
            [198.0, 138.0, 232.0, 224.0],   # 3: true red-outlined enemy -> kept
        ], dtype=np.float32)
        classes = np.array([0, 0, 0, 0], dtype=np.int32)
        confs = np.array([0.38, 0.40, 0.35, 0.65], dtype=np.float32)

        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, classes, img, mode="ow2_enemy_red", confidences=confs, now=1.0
        )
        self.assertEqual(reasons.get(0), "prop_hud")
        self.assertEqual(reasons.get(1), "prop_hud")
        self.assertEqual(reasons.get(2), "viewmodel")
        self.assertNotIn(3, reasons)

    def test_high_fps_stability_and_auto_recoil_smith_isolation(self):
        # 1. 100 FPS tracking with 1.2px YOLO jitter keeps eff_gain_scale calm and est_lag_s bounded.
        p_hf = AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=15.0,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=416, capture_height=416, smoothing=0.70,
            input_lag_ms=8.0, meas_noise_px=1.2, prediction_frames=2.0,
            lock_strength=0.90,
        )
        ctrl_hf = AimController(p_hf)
        cam_x = 0.0
        cam_y = 0.0
        dt = 0.010  # 100 FPS
        jitter_seq = [1.1, -1.0, 0.8, -1.2, 0.6, -0.7, 1.0, -0.9]
        for i in range(40):
            t_cap = 1.0 + i * dt
            wx = 20.0 * (i * dt)
            rx = wx - cam_x
            ox, oy = ctrl_hf.angle_to_pixel_offset(rx, 0.0)
            jx = jitter_seq[i % len(jitter_seq)]
            jy = -0.5 * jitter_seq[(i + 2) % len(jitter_seq)]
            out = ctrl_hf.process(208.0 + ox + jx, 208.0 + oy + jy, 1, timestamp=t_cap, sent_time=t_cap + 0.003, active=True)
            cam_x += out.move_x / ctrl_hf._counts_per_deg_x
            cam_y += out.move_y / ctrl_hf._counts_per_deg_y
        self.assertLess(ctrl_hf.eff_gain_scale, 1.15)
        self.assertLess(ctrl_hf.est_lag_s, 0.025)

        # 2. Auto-recoil: respects delay & max_time, pulls +Y counts cleanly without polluting Smith camera_angle_y.
        p_ar = AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=15.0,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=416, capture_height=416, smoothing=0.65,
            auto_recoil=True, recoil_pitch_deg_s=10.0, recoil_yaw_deg_s=0.0,
            recoil_delay_ms=40.0, recoil_max_time_ms=160.0, recoil_adaptive=True,
        )
        ctrl_ar = AimController(p_ar)
        t0 = 10.0
        # Target centered at crosshair -> aim_move is 0; all emitted Y must come purely from auto-recoil!
        o_start = ctrl_ar.process(208.0, 208.0, 9, timestamp=t0, active=True, firing=True)
        o_delay = ctrl_ar.process(208.0, 208.0, 9, timestamp=t0 + 0.025, active=True, firing=True)
        self.assertEqual(o_start.move_y, 0)
        self.assertEqual(o_delay.move_y, 0)

        recoil_sum_y = 0
        for step_idx in range(1, 10):
            ts = t0 + 0.040 + step_idx * 0.010
            oy = ctrl_ar.process(208.0, 208.0, 9, timestamp=ts, active=True, firing=True)
            recoil_sum_y += oy.move_y
        # 90ms @ 10 deg/s = 0.90 deg -> ~9 counts downward (+Y)
        self.assertGreater(recoil_sum_y, 5)
        self.assertAlmostEqual(ctrl_ar.camera_angle_y, 0.0, places=6)

        # Rollback of a recoil-only frame does not drive camera_angle_y negative.
        o_pre_rb = ctrl_ar.process(208.0, 208.0, 9, timestamp=t0 + 0.145, active=True, firing=True)
        self.assertGreater(o_pre_rb.move_y, 0)
        ctrl_ar.rollback_camera(o_pre_rb.move_x, o_pre_rb.move_y)
        self.assertAlmostEqual(ctrl_ar.camera_angle_y, 0.0, places=6)

        # Past max_time_ms (160ms): stops emitting extra recoil counts.
        o_cap = ctrl_ar.process(208.0, 208.0, 9, timestamp=t0 + 0.220, active=True, firing=True)
        self.assertEqual(o_cap.move_y, 0)

        # Release fire and re-fire with no target via step_recoil_only: respects delay again cleanly.
        ctrl_ar.process(208.0, 208.0, 9, timestamp=t0 + 0.240, active=True, firing=False)
        r0 = ctrl_ar.step_recoil_only(timestamp=t0 + 0.300, firing=True, active=True)
        self.assertEqual(r0.move_y, 0)
        r1 = ctrl_ar.step_recoil_only(timestamp=t0 + 0.355, firing=True, active=True)
        self.assertGreater(r1.move_y, 0)

    def test_ow2_wall_red_ally_wallhack_silhouettes_and_protruding_limb_fragments(self):
        from logic.team_filter import classify_ow2_box, filter_ally_and_viewmodel_with_reasons

        img = np.full((416, 416, 3), 25, dtype=np.uint8)
        # 1. Background warm painted terracotta/red wall behind ally (like Nepal/Lijiang walls: BGR ~(39, 36, 134)).
        img[10:260, 10:120] = (39, 36, 134)
        # Ally at [20, 80, 74, 220] with blue nameplate & chevron shifted toward its left torso [24..50] -> MUST beat painted red wall!
        img[56:64, 24:50] = (200, 160, 38)
        # Protruding headless arm fragment from ally at [70, 95, 96, 175] with zero overhead tag -> MUST become ally_fragment!

        # 2. Glowing cyan wallhack teammate silhouette behind wall (BGR=(253, 253, 81)), no nameplate needed.
        img[265:355, 45:88] = (253, 253, 81)

        # 3. Mint-teal group/party wallhack teammate silhouette (BGR=(226, 255, 199), hue ~150).
        img[265:350, 130:175] = (226, 255, 199)

        # 4. Small crouched/wallhack box [220, 217, 240, 255] (bh=38 < 40) with high elevated blue nameplate at y=166..178.
        img[166:178, 206:254] = (195, 150, 90)
        img[205:213, 226:234] = (25, 120, 190)  # injured orange chevron

        # 5. Real enemy at [310, 120, 355, 215] with bright neon crimson outline & HP bar, EVEN crossed by a bright blue weapon beam!
        img[100:108, 316:349] = (30, 22, 235)   # crimson HP bar
        img[120:215, 310:314] = (30, 22, 235)   # left neon enemy outline
        img[120:215, 351:355] = (30, 22, 235)   # right neon enemy outline
        img[112:120, 305:370] = (240, 185, 40)  # blue laser/beam slicing right through overhead/upper chest!

        # 6. Static zero-red statue head [350, 316, 370, 340] at conf=0.51 (no owning body) -> suppressed as hud_icon!
        img[316:340, 350:370] = (130, 130, 130)

        boxes = [
            [20.0, 80.0, 74.0, 220.0],    # 0: Ally in front of red painted wall
            [70.0, 95.0, 96.0, 175.0],    # 1: Protruding headless arm fragment of ally 0
            [45.0, 265.0, 88.0, 355.0],   # 2: Cyan wallhack silhouette
            [130.0, 265.0, 175.0, 350.0], # 3: Mint-teal group wallhack silhouette
            [220.0, 217.0, 240.0, 255.0], # 4: Small box with floating high blue nameplate
            [310.0, 120.0, 355.0, 215.0], # 5: True enemy crossed by blue weapon beam -> MUST STAY!
            [350.0, 316.0, 370.0, 340.0], # 6: Static neutral stone statue head (conf=0.51) -> suppressed
        ]
        classes = [0, 0, 0, 0, 0, 0, 1]
        confs = [0.70, 0.38, 0.36, 0.32, 0.24, 0.68, 0.51]

        self.assertEqual(classify_ow2_box(img, boxes[0], "ow2_enemy_red"), "ally")
        self.assertEqual(classify_ow2_box(img, boxes[2], "ow2_enemy_red"), "ally")
        self.assertEqual(classify_ow2_box(img, boxes[3], "ow2_enemy_red"), "ally")
        self.assertEqual(classify_ow2_box(img, boxes[4], "ow2_enemy_red"), "ally")

        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, classes, img, mode="ow2_enemy_red", filter_viewmodel=False, confidences=confs, now=1.0
        )
        self.assertEqual(reasons.get(0), "ally")
        self.assertEqual(reasons.get(1), "ally_fragment")
        self.assertEqual(reasons.get(2), "ally")
        self.assertEqual(reasons.get(3), "ally")
        self.assertEqual(reasons.get(4), "ally")
        self.assertNotIn(5, reasons)
        self.assertEqual(reasons.get(6), "hud_icon")

    def test_ow2_bottom_nameplate_payload_diamond_and_red_gun_fragments(self):
        from logic.team_filter import classify_ow2_box, filter_ally_and_viewmodel_with_reasons

        img = np.full((416, 416, 3), 24, dtype=np.uint8)

        # 1. Portrait / isolated head near lower window above bright cyan bottom-of-window name (no overhead enemy bar),
        #    even with red shoulder background behind top-left.
        img[150:220, 290:326] = (40, 42, 130)  # dim painted red background
        img[322:346, 316:402] = (245, 210, 40)  # bright cyan hex border / below nameplate
        img[384:408, 305:408] = (248, 215, 35)  # bottom window cyan character name text

        # 2. Standalone '护送' 28x28 square low-conf box beneath tall solid pink-red P diamond (no white HP bar).
        img[108:152, 92:128] = (80, 52, 248)    # solid pink-red diamond (>= 12 tall rows)

        # 3. Real ally overlapped by pink-red Escort diamond on left, but with central cyan name & white HP bar.
        img[106:142, 174:210] = (80, 52, 248)   # overlapping pink-red P diamond
        img[142:150, 185:248] = (242, 242, 242) # white OW2 teammate HP bar
        img[154:166, 185:255] = (245, 210, 40)  # cyan ally name right inside/above top edge

        # 4. Confirmed ally + protruding low-conf headless red-weapon box overlapping ~55% of ally right torso.
        img[196:204, 24:84] = (245, 210, 40)    # cyan nameplate for ally #4
        img[244:251, 88:114] = (32, 28, 232)    # red gun shoulder trim above box 4 so Step 2 misreads it as "enemy"
        img[255:345, 68:116] = (32, 28, 232)    # bright red minigun weapon on right side of ally

        boxes = [
            [316.0, 204.0, 408.0, 314.0],  # 0: Portrait head (cls=1) with bottom cyan name
            [96.0, 166.0, 124.0, 194.0],   # 1: '护送' square UI badge under solid red diamond
            [176.0, 152.0, 266.0, 308.0],  # 2: Ally overlapped by ◇ P + white HP + cyan nameplate
            [18.0, 212.0, 90.0, 352.0],    # 3: Ally body torso
            [56.0, 252.0, 122.0, 350.0],   # 4: Protruding low-conf headless red weapon fragment (55% overlap)
        ]
        classes = [1, 0, 0, 0, 0]
        confs = [0.52, 0.21, 0.34, 0.68, 0.30]

        self.assertEqual(classify_ow2_box(img, boxes[2], "ow2_enemy_red"), "ally")
        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, classes, img, mode="ow2_enemy_red", filter_viewmodel=False, confidences=confs, now=2.0
        )
        self.assertEqual(reasons.get(0), "ally_head")
        self.assertEqual(reasons.get(1), "hud_icon")
        self.assertEqual(reasons.get(2), "ally")
        self.assertEqual(reasons.get(3), "ally")
        self.assertEqual(reasons.get(4), "ally_fragment")

    def test_aim_controller_deduplicates_lag_bumps_and_resists_teleport_scale_blowup(self):
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.0066,
            sensitivity=15.0,
            horizontal_fov_deg=103.0,
            monitor_width=2560,
            monitor_height=1440,
            capture_width=416,
            capture_height=416,
            smoothing=0.65,
            max_counts_per_frame=112.0,
            input_lag_ms=8.0,
            meas_noise_px=1.2,
            prediction_frames=2.0,
            lock_strength=0.90,
        )
        ctrl = AimController(p)
        # 1. Stationary UI target after a flick: stale uncommitted move must not ratchet est_lag_s to ceiling.
        ctrl.process(280.0, 208.0, 1, timestamp=1.000, sent_time=1.005, active=True, aim_part="head")
        for f in range(1, 15):
            ctrl.process(280.0, 208.0, 1, timestamp=1.000 + f * 0.010, sent_time=1.005 + f * 0.010, active=True, aim_part="head")
        self.assertLessEqual(ctrl.est_lag_s, 0.044)
        self.assertLess(ctrl.est_lag_s, 0.025)

        # 2. Realistic 32ms hardware loop lag with jitter + sudden leap settles calmly without gain blowup.
        ctrl2 = AimController(p)
        cam_hist = [(0.0, 0.0)]
        cam_true = 0.0
        rng = np.random.default_rng(11)
        errs = []
        for i in range(120):
            tc = i * 0.010
            ts = tc + 0.005
            vis = 0.0
            for th, cx in cam_hist:
                if tc >= th:
                    vis = cx
            wx = 6.0 if i < 60 else 12.0
            ex = wx - vis
            ox, _ = ctrl2.angle_to_pixel_offset(ex, 0.0)
            out = ctrl2.process(208.0 + ox + float(rng.normal(0.0, 1.1)), 208.0, 2, timestamp=tc, sent_time=ts, active=True, aim_part="head")
            cam_true += out.move_x / ctrl2._counts_per_deg_x
            cam_hist.append((ts + 0.027, cam_true))
            if i >= 85:
                errs.append(abs(wx - cam_true))
        self.assertLess(ctrl2.eff_gain_scale, 1.25)
        self.assertLessEqual(ctrl2.est_lag_s, 0.044)
        self.assertLess(float(np.mean(errs)), 0.35)

    def test_ow2_yellow_critical_ally_and_low_conf_red_verification(self):
        from logic.team_filter import classify_ow2_box, filter_ally_and_viewmodel_with_reasons

        img = np.full((640, 640, 3), 26, dtype=np.uint8)
        # 1. Yellow behind-wall critical-heal teammate + orange chevron + pink '+' cross inside torso (BGR).
        img[232:242, 118:136] = (20, 165, 250)   # orange-yellow downward chevron
        img[248:342, 102:152] = (30, 235, 245)   # bright yellow wallhack silhouette fill
        img[275:305, 116:138] = (120, 60, 250)   # interior pink '+' healing badge

        # 2. Distant tiny headless body at conf=0.14 WITH clear red overhead enemy HP bar -> KEPT!
        img[142:148, 304:328] = (25, 25, 240)
        # 3. Distant tiny isolated head (10x10) at conf=0.15 WITH crisp red halo/bar -> KEPT!
        img[182:186, 404:422] = (25, 25, 240)
        # 4. Random unverified prop/shadow at conf=0.14 (zero red cue) -> DROPPED as low_conf_unverified!

        boxes = [
            [98.0, 245.0, 156.0, 345.0],   # 0: Yellow critical-heal behind-wall teammate
            [305.0, 152.0, 326.0, 202.0],  # 1: Distant enemy body (conf=0.14)
            [408.0, 190.0, 418.0, 200.0],  # 2: Distant tiny head (conf=0.15)
            [500.0, 300.0, 526.0, 345.0],  # 3: Neutral map prop (conf=0.14)
        ]
        classes = [0, 0, 1, 0]
        confs = [0.28, 0.14, 0.15, 0.14]

        self.assertEqual(classify_ow2_box(img, boxes[0], "ow2_enemy_red"), "ally")
        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, classes, img, mode="ow2_enemy_red", filter_viewmodel=False, confidences=confs, now=3.0
        )
        self.assertEqual(reasons.get(0), "ally")
        self.assertNotIn(1, reasons)
        self.assertNotIn(2, reasons)
        self.assertEqual(reasons.get(3), "low_conf_unverified")

    def test_gain_stability_under_strafe_ads_and_menu_immune(self):
        p = AimParameters(
            mode="angular",
            yaw_deg_per_count=0.0066,
            sensitivity=15.0,
            horizontal_fov_deg=103.0,
            monitor_width=2560,
            monitor_height=1440,
            capture_width=640,
            capture_height=640,
            smoothing=0.65,
            max_counts_per_frame=100.0,
            input_lag_ms=8.0,
            meas_noise_px=1.2,
            lock_strength=0.90,
        )
        # 1. Under same-direction target motion / slow apparent feedback, eff_gain_scale stays clamped >= 1.0
        #    (no sub-1.0 runaway amplification) and converges cleanly onto the target.
        ctrl = AimController(p)
        cam_hist = [(0.0, 0.0)]
        cam_true = 0.0
        errs = []
        for i in range(90):
            tc = i * 0.010
            ts = tc + 0.004
            vis = 0.0
            for th, cx in cam_hist:
                if tc >= th:
                    vis = cx
            ex = 5.5 - vis
            ox, _ = ctrl.angle_to_pixel_offset(ex, 0.0)
            out = ctrl.process(320.0 + ox, 320.0, 1, timestamp=tc, sent_time=ts, active=True, aim_part="head")
            cam_true += (out.move_x / ctrl._counts_per_deg_x) * 0.62
            cam_hist.append((ts + 0.024, cam_true))
            errs.append(abs(5.5 - cam_true))
        self.assertGreaterEqual(ctrl.eff_gain_scale, 1.0)
        self.assertLessEqual(ctrl.eff_gain_scale, 1.15)
        self.assertLess(errs[-1], 0.35)

        # 2. 2D UI portrait menu where mouse moves produce 0 camera displacement never drags eff_gain_scale below 1.0.
        ctrl_ui = AimController(p)
        for i in range(45):
            tc = 1.0 + i * 0.010
            ctrl_ui.process(460.0, 320.0, 99, timestamp=tc, sent_time=tc + 0.004, active=True, aim_part="body")
        self.assertGreaterEqual(ctrl_ui.eff_gain_scale, 1.0)

    def test_viewmodel_red_gun_corpse_filter_and_split_overlap_hold(self):
        from logic.team_filter import filter_ally_and_viewmodel_with_reasons
        from logic.target_selector import Candidate, SelectorConfig, TargetSelector

        # 1. Right-corner red-trimmed gun viewmodel without head + sandy corpse without nameplate must be blocked,
        #    while tiny crisp red-outlined distant target passes.
        img = np.full((640, 640, 3), (38, 86, 155), dtype=np.uint8)  # warm sandy-orange Route-66 tones
        # Right-corner gun body [435..640, 260..548] with red trim pixels along barrel
        img[265:540, 440:638] = (230, 230, 235)
        img[268:292, 445:635] = (30, 25, 225)
        # Orange-sand corpse [235..285, 410..486] (no crisp overhead HP bar)
        img[410:486, 235:285] = (45, 78, 175)
        # True distant red-outlined enemy [279..303, 301..343]
        img[301:343, 279:303] = (42, 42, 50)
        img[301:304, 279:303] = (15, 18, 245)
        img[340:343, 279:303] = (15, 18, 245)
        img[301:343, 279:282] = (15, 18, 245)
        img[301:343, 300:303] = (15, 18, 245)

        boxes = [
            [435.0, 260.0, 640.0, 548.0],  # 0: red-trimmed gun viewmodel
            [235.0, 410.0, 285.0, 486.0],  # 1: dead corpse on sand (conf=0.145)
            [279.0, 301.0, 303.0, 343.0],  # 2: real distant enemy (conf=0.15)
        ]
        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, [0, 0, 0], img, mode="ow2_enemy_red", confidences=[0.18, 0.145, 0.15], now=5.0
        )
        self.assertEqual(reasons.get(0), "viewmodel")
        self.assertEqual(reasons.get(1), "low_conf_unverified")
        self.assertNotIn(2, reasons)

        # 2. Upper-torso / lower-body vertical split detections (run_20261227_154751 seg=9 f=497..502 pattern)
        #    never self-blacklist primary body TID=296 when merged back on the next frame.
        sel = TargetSelector(SelectorConfig(
            center_x=320.0, center_y=320.0, capture_width=640, capture_height=640,
            lock_strength=0.90, hold_release_ms=160.0,
        ))
        f1 = [Candidate(0, 308.0, 362.0, 67.6, 73.1, 0, 0.16, track_id=296, xyxy=(274.2, 325.7, 341.8, 398.8))]
        self.assertEqual(sel.select(f1, now=1.00, aim_active=True, strict_lock=True).track_id, 296)
        f2 = [
            Candidate(0, 325.1, 305.2, 54.7, 102.5, 0, 0.25, track_id=300, xyxy=(297.8, 254.0, 352.5, 356.5)),
            Candidate(1, 308.5, 407.7, 89.4, 167.4, 0, 0.48, track_id=296, xyxy=(263.8, 324.0, 353.2, 491.4)),
        ]
        p2 = sel.select(f2, now=1.01, aim_active=True, strict_lock=True)
        self.assertIsNotNone(p2)
        self.assertNotIn(296, sel._hold_lock.forbidden_track_ids)
        self.assertNotIn(300, sel._hold_lock.forbidden_track_ids)
        f3 = [Candidate(0, 302.0, 392.0, 96.7, 200.5, 0, 0.51, track_id=296, xyxy=(253.6, 291.9, 350.3, 492.4))]
        p3 = sel.select(f3, now=1.02, aim_active=True, strict_lock=True)
        self.assertIsNotNone(p3)
        self.assertEqual(p3.track_id, 296)

        # 3. MouseThread.consume_tracker_camera_shift_px consumes each move exactly once without replaying sums.
        from collections import deque
        from logic.mouse import MouseThread
        mt = MouseThread.__new__(MouseThread)
        mt.controller = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=15.0,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=640, capture_height=640, input_lag_ms=8.0,
        ))
        mt._recent_tracker_moves = deque(maxlen=16)
        mt.is_aim_active = lambda: True
        mt._recent_tracker_moves.append((1.000, 2.0, 0.0))
        dx1, _ = mt.consume_tracker_camera_shift_px(1.012)
        dx2, _ = mt.consume_tracker_camera_shift_px(1.024)
        self.assertGreater(dx1, 20.0)
        self.assertEqual(dx2, 0.0)
        mt._recent_tracker_moves.append((1.015, -1.0, 0.0))
        dx3, _ = mt.consume_tracker_camera_shift_px(1.036)
        self.assertLess(dx3, -10.0)

    def test_run_distant_center_zoom_merges_micro_heads(self):
        import run as run_mod
        from logic.config_watcher import cfg
        from logic.trt_detector import _FastBoxes, _FastResult

        orig = (cfg.aim_distant_zoom, cfg.AI_conf)
        calls = []

        class _FakeModel:
            def predict(self, source=None, **kwargs):
                calls.append(source.shape[:2])
                if source.shape[0] >= 600:
                    return _FastResult(
                        boxes=_FastBoxes(
                            xyxy=np.array([[300.0, 290.0, 336.0, 360.0]], dtype=np.float32),
                            cls=np.array([0], dtype=np.int64),
                            conf=np.array([0.42], dtype=np.float32),
                        ),
                        speed={"inference": 1.6},
                    )
                # 288x288 zoom crop [176:464, 176:464] finds micro head at local [138, 118, 146, 128]
                return _FastResult(
                    boxes=_FastBoxes(
                        xyxy=np.array([
                            [124.0, 114.0, 160.0, 184.0],  # duplicate primary body -> filtered
                            [138.0, 118.0, 146.0, 128.0],  # new micro head!
                        ], dtype=np.float32),
                        cls=np.array([0, 1], dtype=np.int64),
                        conf=np.array([0.45, 0.21], dtype=np.float32),
                    ),
                    speed={"inference": 1.5},
                )

        # Monkeypatch perform_detection cleanly
        orig_pd = run_mod.perform_detection
        try:
            cfg.aim_distant_zoom = True
            cfg.AI_conf = 0.13
            fake = _FakeModel()
            run_mod.perform_detection = lambda m, im: m.predict(source=im)
            img = np.zeros((640, 640, 3), dtype=np.uint8)
            merged = run_mod._merge_distant_zoom_detections(fake, img)
            self.assertEqual(len(calls), 2)
            self.assertEqual(list(merged.boxes.cls), [0, 1])
            # Crop origin is 320-144 = 176, so micro head becomes [314, 294, 322, 304]
            self.assertAlmostEqual(float(merged.boxes.xyxy[1][0]), 314.0)
            self.assertAlmostEqual(float(merged.boxes.xyxy[1][1]), 294.0)
        finally:
            run_mod.perform_detection = orig_pd
            cfg.aim_distant_zoom, cfg.AI_conf = orig

    def test_sticky_hold_fine_no_reversal_and_prop_portrait_filters(self):
        from logic.tracking import SimpleTracker
        from logic.team_filter import filter_ally_and_viewmodel_with_reasons

        # (a) SimpleTracker corner sliver must not hijack primary entity TID onto bystander.
        tr = SimpleTracker()
        b0 = np.array([[255.0, 290.0, 316.0, 375.0]], dtype=np.float32)  # ~5185 px^2
        tids0 = tr.update(b0, [0], [0.65], 1.00)
        main_tid = tids0[0]
        self.assertIsNotNone(main_tid)
        b1 = np.array([
            [211.0, 288.0, 257.0, 373.0],  # shifted real body
            [270.0, 292.0, 300.0, 322.0],  # small 900px^2 corner sliver
        ], dtype=np.float32)
        tids1 = tr.update(b1, [0, 0], [0.60, 0.25], 1.016)
        self.assertEqual(tids1[0], main_tid)
        self.assertNotEqual(tids1[1], main_tid)

        # (b) Split-body TID swap under strict_lock preserves head anchor height via canonical_id.
        sel = TargetSelector(SelectorConfig(
            center_x=320.0, center_y=320.0, capture_width=640, capture_height=640,
            lock_strength=0.90, hold_release_ms=480.0, lost_grace_ms=120.0,
            switch_delay_ms=180.0, switch_max_radius=0.30, head_hold_ms=140.0,
        ))
        f1 = [
            Candidate(0, 320.0, 355.0, 50.0, 130.0, 0, 0.65, track_id=113, xyxy=(295.0, 290.0, 345.0, 420.0)),
            Candidate(1, 320.0, 304.0, 16.0, 20.0, 1, 0.55, track_id=201, xyxy=(312.0, 294.0, 328.0, 314.0)),
        ]
        p1 = sel.select(f1, now=2.00, aim_active=True, strict_lock=True)
        self.assertIsNotNone(p1)
        self.assertEqual(p1.aim_part, "head")
        head_y1 = p1.y
        f2 = [
            Candidate(0, 321.0, 357.0, 50.0, 130.0, 0, 0.58, track_id=124, xyxy=(296.0, 292.0, 346.0, 422.0)),
        ]
        p2 = sel.select(f2, now=2.02, aim_active=True, strict_lock=True)
        self.assertIsNotNone(p2)
        self.assertLess(abs(p2.y - head_y1), 16.0)

        # (c) AimController fine-zone guard prevents negative/reverse counts when settling onto target +6px right.
        ctrl = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=15.0,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=640, capture_height=640, smoothing=0.65,
            max_counts_per_frame=55.0, input_lag_ms=8.0, meas_noise_px=1.2,
            lock_strength=0.90,
        ))
        ts = 10.0
        for step in range(8):
            out = ctrl.process(326.0, 320.0, 1, timestamp=ts, sent_time=ts + 0.003, active=True, aim_part="head")
            self.assertGreaterEqual(out.move_x, 0)
            ts += 0.008

        # (d) Bottom-docked 2D hero-select card + cyan name + red scarf above filtered as ally/ally_head;
        # (e) Wall torch with orange flame, wall shadow below red bus, neon-lime wallhack ally & giant closeup head suppressed,
        #     while a real distant crimson-outlined & crimson-bar enemy survives.
        img = np.full((640, 640, 3), 26, dtype=np.uint8)
        # d1: Bottom-docked portrait [0..280, 243..640] with Kiriko red collar overhead and bright cyan name below
        img[205:244, 0:280] = (30, 24, 228)     # red scarf/collar above card
        img[565:605, 30:230] = (242, 212, 42)   # cyan player name inside bottom card strip
        # e1: Wall torch [400..424, 215..266] with roaring orange flame halo + small 12px crimson core (no HP bar)
        img[185:224, 392:432] = (24, 145, 245)  # roaring orange flame
        img[216:220, 410:413] = (20, 30, 220)   # 12px flame core (matches seg006_f0291)
        # e2: Static grey wall shadow [500..550, 80..170] touching red truck only on bottom edge [145..170]
        img[80:145, 500:550] = (95, 95, 98)
        img[145:175, 480:580] = (30, 28, 220)
        # e3: Neon-lime behind-wall teammate [280..320, 260..330] overlapped by red point marker at top
        img[244:262, 284:316] = (32, 26, 232)
        img[265:324, 285:315] = (28, 245, 130)  # chartreuse/lime silhouette
        # e4: Real distant crimson-outlined + red-bar enemy [340..366, 280..330]
        img[266:272, 342:364] = (25, 25, 240)
        img[280:330, 340:343] = (25, 25, 240)
        img[280:330, 363:366] = (25, 25, 240)

        boxes = [
            [0.0, 243.0, 280.0, 640.0],    # 0: bottom-docked 2D select card
            [80.0, 248.0, 181.0, 385.0],   # 1: owned head inside card
            [400.0, 215.0, 424.0, 266.0],  # 2: wall torch (conf=0.21)
            [500.0, 80.0, 550.0, 170.0],   # 3: wall shadow touching red truck at bottom (conf=0.36)
            [280.0, 260.0, 320.0, 330.0],  # 4: neon-lime wallhack teammate (conf=0.14)
            [340.0, 280.0, 366.0, 330.0],  # 5: real enemy (conf=0.28) -> MUST STAY
            [440.0, 10.0, 635.0, 210.0],   # 6: giant standalone hero-select closeup head (conf=0.26)
        ]
        classes = [0, 1, 0, 0, 0, 0, 1]
        confs = [0.61, 0.47, 0.21, 0.36, 0.14, 0.28, 0.26]
        reasons = filter_ally_and_viewmodel_with_reasons(
            boxes, classes, img, mode="ow2_enemy_red", confidences=confs, now=5.0
        )
        self.assertEqual(reasons.get(0), "ally")
        self.assertEqual(reasons.get(1), "ally")
        self.assertEqual(reasons.get(2), "low_conf_unverified")
        self.assertEqual(reasons.get(3), "low_conf_unverified")
        self.assertEqual(reasons.get(4), "ally")
        self.assertNotIn(5, reasons)
        self.assertEqual(reasons.get(6), "hud_icon")

    def test_head_priority_hysteresis_and_smooth_bone_transition(self):
        # 1. Confident head locks immediately on frame 1 at exact head height.
        sel = TargetSelector(SelectorConfig(
            center_x=320.0, center_y=320.0, capture_width=640, capture_height=640,
            bone_mode="head_priority", head_y_offset=0.06, body_y_offset=0.31,
            head_hold_ms=140.0, lock_strength=0.90, hold_release_ms=480.0,
        ))
        body_a = Candidate(0, 320.0, 355.0, 50.0, 120.0, 0, 0.70, track_id=10, xyxy=(295.0, 295.0, 345.0, 415.0))
        head_hi = Candidate(1, 320.0, 305.0, 16.0, 18.0, 1, 0.60, track_id=11, xyxy=(312.0, 296.0, 328.0, 314.0))
        p0 = sel.select([body_a, head_hi], now=1.000, aim_active=True, strict_lock=True)
        self.assertEqual(p0.aim_part, "head")
        self.assertAlmostEqual(p0.y, 305.0 + 0.06 * 18.0, places=2)

        # 2. On sustained head loss past 300ms hold window, head->body transitions gently (smoothstep, no instant jump).
        p_hold = sel.select([body_a], now=1.200, aim_active=True, strict_lock=True)
        self.assertEqual(p_hold.aim_part, "head")
        p_drop = sel.select([body_a], now=1.350, aim_active=True, strict_lock=True)
        self.assertEqual(p_drop.aim_part, "body")
        body_target_y = 355.0 - 0.31 * 120.0  # 317.8
        self.assertLess(abs(p_drop.y - p_hold.y), 2.0)  # frame 0 of smoothstep starts seamlessly at prior head height
        p_mid = sel.select([body_a], now=1.405, aim_active=True, strict_lock=True)
        self.assertGreater(p_mid.y, p_drop.y + 3.0)
        self.assertLess(p_mid.y, body_target_y - 2.0)
        p_end = sel.select([body_a], now=1.470, aim_active=True, strict_lock=True)
        self.assertAlmostEqual(p_end.y, body_target_y, places=2)

        # 3. During the 220ms post-fallback cooldown, weak 1-frame head flickers stay calmly on body (no ping-pong).
        head_weak = Candidate(1, 320.0, 305.0, 16.0, 18.0, 1, 0.20, track_id=12, xyxy=(312.0, 296.0, 328.0, 314.0))
        p_wk1 = sel.select([body_a, head_weak], now=1.485, aim_active=True, strict_lock=True)
        self.assertEqual(p_wk1.aim_part, "body")
        p_wk2 = sel.select([body_a, head_weak], now=1.500, aim_active=True, strict_lock=True)
        self.assertEqual(p_wk2.aim_part, "body")

        # 4. After cooldown and gap (>110ms), a persistent weak head (2 consecutive frames) promotes smoothly back to head.
        p_pr1 = sel.select([body_a, head_weak], now=1.620, aim_active=True, strict_lock=True)
        self.assertEqual(p_pr1.aim_part, "body")
        p_pr2 = sel.select([body_a, head_weak], now=1.636, aim_active=True, strict_lock=True)
        self.assertEqual(p_pr2.aim_part, "head")
        self.assertLess(abs(p_pr2.y - p_pr1.y), 2.0)  # seamless ease-out start
        p_pr_end = sel.select([body_a, head_weak], now=1.720, aim_active=True, strict_lock=True)
        self.assertAlmostEqual(p_pr_end.y, 305.0 + 0.06 * 18.0, places=2)

        # 5. New target starting with a 1-frame weak head starts on body, then promotes cleanly on frame 2.
        sel2 = TargetSelector(SelectorConfig(
            center_x=320.0, center_y=320.0, capture_width=640, capture_height=640,
            bone_mode="head_priority", head_y_offset=0.06, body_y_offset=0.31,
            head_hold_ms=140.0, lock_strength=0.90,
        ))
        q1 = sel2.select([body_a, head_weak], now=2.000, aim_active=True, strict_lock=True)
        self.assertEqual(q1.aim_part, "body")
        q2 = sel2.select([body_a, head_weak], now=2.016, aim_active=True, strict_lock=True)
        self.assertEqual(q2.aim_part, "head")

        # 6. AimController softens vertical step kick on bone_changed while keeping horizontal tracking full speed.
        p_cfg = AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=15.0,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=640, capture_height=640, smoothing=0.65,
            max_counts_per_frame=55.0, input_lag_ms=8.0, lock_strength=0.90,
        )
        c_ctrl = AimController(p_cfg)
        c_ctrl.process(320.0, 320.0, 1, timestamp=3.000, sent_time=3.003, active=True, aim_part="body")
        o_bone = c_ctrl.process(380.0, 260.0, 1, timestamp=3.016, sent_time=3.019, active=True, aim_part="head")
        c_ref = AimController(p_cfg)
        c_ref.process(320.0, 320.0, 1, timestamp=3.000, sent_time=3.003, active=True, aim_part="head")
        o_ref = c_ref.process(380.0, 260.0, 1, timestamp=3.016, sent_time=3.019, active=True, aim_part="head")
        self.assertLess(abs(o_bone.move_y), abs(o_ref.move_y))
        self.assertGreaterEqual(abs(o_bone.move_x), abs(o_ref.move_x) - 2)

    def test_continuity_guard_cam_corr_radius_damping_and_single_char_hud(self):
        from logic.team_filter import filter_ally_and_viewmodel_with_reasons
        # 1. cam_corr_ok rejects oversized sideways/along-ray hijack while preserving genuine shifted target.
        sel = TargetSelector(SelectorConfig(
            center_x=320.0, center_y=320.0, capture_width=640, capture_height=640,
            lock_strength=0.90, hold_release_ms=320.0, switch_delay_ms=180.0, switch_max_radius=0.30,
        ))
        a = Candidate(0, 192.0, 468.0, 245.0, 271.0, 0, 0.70, track_id=1988, xyxy=(70.0, 333.0, 315.0, 604.0))
        self.assertEqual(sel.select([a], now=1.000, aim_active=True, strict_lock=True).lock_id, 1988)
        b_hijack = Candidate(0, 471.0, 287.0, 241.0, 245.0, 0, 0.65, track_id=1994, xyxy=(350.0, 165.0, 591.0, 410.0))
        self.assertIsNone(sel.select([b_hijack], now=1.041, aim_active=True, strict_lock=True, cam_shift_px=(-1.76, 29.92)))

        sel_ok = TargetSelector(SelectorConfig(
            center_x=320.0, center_y=320.0, capture_width=640, capture_height=640,
            lock_strength=0.90, hold_release_ms=320.0, switch_delay_ms=180.0, switch_max_radius=0.30,
        ))
        s1 = Candidate(0, 320.0, 320.0, 48.0, 100.0, 0, 0.75, track_id=10, xyxy=(296.0, 270.0, 344.0, 370.0))
        self.assertEqual(sel_ok.select([s1], now=2.000, aim_active=True, strict_lock=True).lock_id, 10)
        s2 = Candidate(0, 200.0, 320.0, 48.0, 100.0, 0, 0.75, track_id=11, xyxy=(176.0, 270.0, 224.0, 370.0))
        got = sel_ok.select([s2], now=2.020, aim_active=True, strict_lock=True, cam_shift_px=(120.0, 0.0))
        self.assertIsNotNone(got)
        self.assertEqual(got.lock_id, 10)

        # 2. Tiny lower-edge fragment must not steal lock from a huge overlapping box via loose ov_min.
        sel_sz = TargetSelector(SelectorConfig(
            center_x=320.0, center_y=320.0, capture_width=640, capture_height=640,
            lock_strength=0.90, hold_release_ms=320.0,
        ))
        big_a = Candidate(0, 417.0, 196.0, 343.0, 389.0, 0, 0.45, track_id=2839, xyxy=(246.0, 2.0, 589.0, 391.0))
        self.assertEqual(sel_sz.select([big_a], now=3.000, aim_active=True, strict_lock=True).lock_id, 2839)
        tiny_b = Candidate(0, 319.0, 397.0, 58.0, 111.0, 0, 0.46, track_id=2840, xyxy=(290.0, 342.0, 348.0, 453.0))
        self.assertIsNone(sel_sz.select([tiny_b], now=3.018, aim_active=True, strict_lock=True))

        # 3. Early solo-target expiry enforces switch_delay_ms and switch_max_radius (blocks edge whipping).
        sel_w = TargetSelector(SelectorConfig(
            center_x=320.0, center_y=320.0, capture_width=640, capture_height=640,
            lock_strength=0.90, hold_release_ms=320.0, switch_delay_ms=180.0, switch_max_radius=0.30,
        ))
        solo = Candidate(0, 310.0, 320.0, 40.0, 90.0, 0, 0.80, track_id=116, xyxy=(290.0, 275.0, 330.0, 365.0))
        self.assertEqual(sel_w.select([solo], now=4.000, aim_active=True, strict_lock=True).lock_id, 116)
        edge_far = Candidate(0, 604.0, 301.0, 40.0, 90.0, 0, 0.80, track_id=119, xyxy=(584.0, 256.0, 624.0, 346.0))
        # At +190ms (past isolated 95ms and switch_delay 180ms, still < hold_release 320ms), far edge is blocked.
        self.assertIsNone(sel_w.select([edge_far], now=4.190, aim_active=True, strict_lock=True))
        # Past full hold_release_ms (+340ms), acquisition opens cleanly.
        self.assertEqual(sel_w.select([edge_far], now=4.340, aim_active=True, strict_lock=True).lock_id, 119)

        # 4. AimController damps opposing-sign Smith inflight amplification (reproduces f4948->f4949).
        ctrl = AimController(AimParameters(
            mode="angular", yaw_deg_per_count=0.0066, sensitivity=15.0,
            horizontal_fov_deg=103.0, monitor_width=2560, monitor_height=1440,
            capture_width=640, capture_height=640, smoothing=0.65,
            max_counts_per_frame=55.0, input_lag_ms=8.0, lock_strength=0.90,
        ))
        ctrl.process(280.0, 320.0, 57, timestamp=5.000, sent_time=5.003, active=True, aim_part="head")
        ctrl.process(265.0, 320.0, 57, timestamp=5.008, sent_time=5.011, active=True, aim_part="head")
        ctrl.process(275.0, 320.0, 57, timestamp=5.015, sent_time=5.018, active=True, aim_part="head")
        # Target crosses slightly right (+6.5px) while large negative moves remain in-flight.
        o_rev = ctrl.process(326.5, 320.0, 57, timestamp=5.022, sent_time=5.025, active=True, aim_part="head")
        self.assertLess(abs(o_rev.move_x), 12)
        self.assertLess(abs(o_rev.error_x_deg), 1.5)

        # 5. Narrow single-char payload HUD text ('护', 12x25, conf=0.29) beneath red P diamond -> hud_icon;
        #    large enemy silhouette under diamond stays kept.
        img = np.full((640, 640, 3), 50, dtype=np.uint8)
        img[290:334, 438:478] = (20, 20, 235)  # tall solid red P diamond above narrow glyph
        img[190:240, 120:200] = (20, 20, 235)  # red diamond above real wide body
        img[278:363, 121:125] = (20, 20, 240)  # vivid red left outline on real enemy body
        img[278:363, 193:197] = (20, 20, 240)  # vivid red right outline on real enemy body
        reasons = filter_ally_and_viewmodel_with_reasons(
            [[452.0, 336.0, 464.0, 361.0], [120.0, 276.0, 198.0, 365.0]],
            [0, 0],
            img,
            mode="ow2_enemy_red",
            filter_viewmodel=False,
            confidences=[0.294, 0.65],
        )
        self.assertEqual(reasons.get(0), "hud_icon")
        self.assertNotIn(1, reasons)

    def test_ow2_stacked_ally_plate_blue_floor_enemy_damage_arc_and_graffiti(self):
        from logic.team_filter import classify_ow2_box, filter_ally_and_viewmodel_with_reasons
        from logic.config_watcher import Config

        # 1. Teammate with stacked white HP bar + cyan name above head against orange wall behind shoulders -> ally.
        img1 = np.full((640, 640, 3), 40, dtype=np.uint8)
        img1[75:88, 405:465] = (240, 240, 240)    # white segmented HP bar
        img1[94:108, 408:462] = (235, 200, 30)    # cyan teammate name
        img1[112:149, 400:475] = (35, 70, 215)    # orange/red wall & braid behind head
        self.assertEqual(classify_ow2_box(img1, (394.0, 151.0, 481.0, 325.0), "ow2_enemy_red"), "ally")

        # 2. Real enemy with crisp overhead red HP bar standing in bright cyan floor beam -> stays enemy!
        img2 = np.full((640, 640, 3), 45, dtype=np.uint8)
        img2[345:355, 282:332] = (25, 25, 235)    # overhead red HP bar
        img2[368:484, 279:336] = (75, 75, 75)     # dark hero torso
        img2[402:484, 279:336] = (235, 195, 30)   # bright cyan floor lighting covering lower 70% of legs
        self.assertEqual(classify_ow2_box(img2, (279.0, 368.0, 336.0, 484.0), "ow2_enemy_red"), "enemy")

        # 3. Red directional damage arc over blinding white hit flash -> hud_icon.
        img3 = np.full((640, 640, 3), 60, dtype=np.uint8)
        img3[210:320, 285:355] = (245, 248, 245)  # blinding white hit-flash corridor to center
        img3[181:210, 312:330] = (144, 137, 237)  # translucent pink-red damage arc
        r3 = filter_ally_and_viewmodel_with_reasons(
            [[312.0, 181.0, 330.0, 210.0]], [0], img3, mode="ow2_enemy_red", confidences=[0.20]
        )
        self.assertEqual(r3.get(0), "hud_icon")

        # 4. Mid-conf (0.39) flat-red wall spray/graffiti decal with weak head (0.26) and no overhead HP bar -> dropped.
        img4 = np.full((640, 640, 3), 85, dtype=np.uint8)
        img4[186:216, 220:247] = (30, 30, 220)    # flat red spray paint fill
        r4 = filter_ally_and_viewmodel_with_reasons(
            [[220.0, 186.0, 247.0, 216.0], [231.0, 186.0, 239.0, 194.0]],
            [0, 1], img4, mode="ow2_enemy_red", confidences=[0.39, 0.26],
        )
        self.assertEqual(r4.get(0), "low_conf_unverified")

        # 5. Live config disables blind NO-TARGET coasting.
        root = pathlib.Path(__file__).resolve().parent.parent
        import configparser
        cp = configparser.ConfigParser()
        cp.read(root / "config.ini", encoding="utf-8")
        self.assertEqual(cp.getfloat("Aim", "aim_coast_ms"), 0.0)


if __name__ == "__main__":
    unittest.main()
