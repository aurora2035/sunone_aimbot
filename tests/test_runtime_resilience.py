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
        self.assertGreaterEqual(built.max_counts_per_frame, 150.0)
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
                self.assertGreaterEqual(m.controller.params.max_counts_per_frame, 150.0)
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


if __name__ == "__main__":
    unittest.main()
