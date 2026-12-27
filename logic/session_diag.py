"""Asynchronous session diagnostics & annotated screenshot recorder for lock-track debugging.

Disabled by default so offline unit tests never clutter ``logs/``.  Enabled at
live runtime startup (``run.py``) when ``cfg.diag_lock_track_log`` is True.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, is_dataclass
import datetime
import json
import os
from pathlib import Path
import platform as _stdlib_platform
import queue
import shutil
import threading
import time
from typing import Any, Optional

import numpy as np

from logic.logger import logger
try:
    from logic.platform import IS_WINDOWS
except ImportError:  # pragma: no cover - partial platform mocks in tests
    IS_WINDOWS = _stdlib_platform.system() == "Windows"

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional in bare unit test envs
    cv2 = None


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, set):
        return sorted(_to_jsonable(x) for x in obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if is_dataclass(obj):
        return _to_jsonable(asdict(obj))
    return str(obj)


def _round_num(value: Any, digits: int = 3) -> Any:
    if value is None:
        return None
    try:
        val = float(value)
        if not np.isfinite(val):
            return None
        return round(val, digits)
    except (TypeError, ValueError):
        return None


def _foreground_snapshot() -> dict[str, Any]:
    if not IS_WINDOWS:
        return {"hwnd": 0, "pid": 0, "is_own_window": False, "exe": "", "title": ""}
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        hwnd = int(user32.GetForegroundWindow() or 0)
        if not hwnd:
            return {"hwnd": 0, "pid": 0, "is_own_window": False, "exe": "", "title": ""}

        pid_val = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid_val))
        pid = int(pid_val.value)
        if pid == os.getpid():
            return {"hwnd": hwnd, "pid": pid, "is_own_window": True, "exe": "self", "title": "own_window"}

        from logic.game_profiles import _window_title_and_exe

        title, exe = _window_title_and_exe()
        return {
            "hwnd": hwnd,
            "pid": pid,
            "is_own_window": False,
            "exe": os.path.basename(exe) if exe else "",
            "exe_path": exe,
            "title": title,
        }
    except Exception as exc:
        return {"error": str(exc)}


def get_cursor_pos() -> Optional[list[int]]:
    if not IS_WINDOWS:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        pt = wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return [int(pt.x), int(pt.y)]
    except Exception:
        pass
    return None


class SessionDiagRecorder:
    """Thread-safe async logger + screenshot saver triggered on hold-to-lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.enabled: bool = False
        self.run_dir: Optional[Path] = None
        self.frames_dir: Optional[Path] = None
        self._events_path: Optional[Path] = None
        self._summary_path: Optional[Path] = None

        self._queue: queue.Queue[Optional[tuple[str, Any]]] = queue.Queue(maxsize=1024)
        self._worker: Optional[threading.Thread] = None
        self._events_fp = None

        self._pre_buffer: deque[dict[str, Any]] = deque(maxlen=8)
        self._frame_seq: int = 0
        self._seg_seq: int = 0
        self._in_seg: bool = False
        self._seg_stats: dict[str, Any] = {}
        self._last_shot_at: float = 0.0
        self._last_horiz_shot_at: float = 0.0
        self._last_event_shot_at: float = 0.0
        self._shots_saved: int = 0
        self._max_shots: int = 400
        self._shot_interval_s: float = 0.25
        self._dropped_events: int = 0
        self._dropped_shots: int = 0

        self._fg_cache_hwnd: int = -1
        self._fg_cache: dict[str, Any] = {}
        self._fg_cache_at: float = 0.0
        self._last_profile_sig: Optional[tuple[Any, ...]] = None
        self._last_signal_at: float = 0.0
        self._seg_manual_mode: bool = False

    # -------------------------------------------------------------- lifecycle
    @staticmethod
    def _prune_old_runs(root: Path, max_runs: int = 16, max_total_bytes: int = 900 * 1024 * 1024) -> None:
        if max_runs <= 0 and max_total_bytes <= 0:
            return
        try:
            runs = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("run_")]
        except OSError:
            return
        if not runs:
            return
        runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        # Keep the newest run directories up to max_runs and max_total_bytes.
        kept: list[Path] = []
        total_bytes = 0
        for rdir in runs:
            try:
                sz = sum(f.stat().st_size for f in rdir.rglob("*") if f.is_file())
            except OSError:
                sz = 0
            over_count = max_runs > 0 and len(kept) >= max_runs
            over_bytes = max_total_bytes > 0 and kept and (total_bytes + sz > max_total_bytes)
            if over_count or over_bytes:
                try:
                    shutil.rmtree(rdir, ignore_errors=True)
                except Exception:
                    pass
            else:
                kept.append(rdir)
                total_bytes += sz

    def enable(
        self,
        base_dir: str | Path = "logs",
        cfg: Any = None,
        capture: Any = None,
        mouse: Any = None,
        max_shots: int = 400,
        shot_interval_ms: float = 250.0,
        max_runs: int = 16,
        max_total_mb: float = 900.0,
    ) -> Optional[Path]:
        with self._lock:
            self._stop_locked(timeout=1.0)
            root = Path(base_dir)
            root.mkdir(parents=True, exist_ok=True)
            self._prune_old_runs(
                root,
                max_runs=max(1, int(max_runs)),
                max_total_bytes=int(max(0.0, float(max_total_mb)) * 1024 * 1024),
            )
            stamp = datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
            run_dir = root / stamp
            suffix = 1
            while run_dir.exists():
                run_dir = root / f"{stamp}_{suffix:02d}"
                suffix += 1
            frames_dir = run_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)

            self.run_dir = run_dir
            self.frames_dir = frames_dir
            self._events_path = run_dir / "events.jsonl"
            self._summary_path = run_dir / "summary.txt"
            self._max_shots = max(10, int(max_shots))
            self._shot_interval_s = max(0.05, float(shot_interval_ms) / 1000.0)
            self._frame_seq = 0
            self._seg_seq = 0
            self._in_seg = False
            self._seg_stats = {}
            self._shots_saved = 0
            self._dropped_events = 0
            self._dropped_shots = 0
            self._pre_buffer.clear()
            self._fg_cache_hwnd = -1
            self._fg_cache = {}
            self._last_profile_sig = None
            self._last_signal_at = 0.0
            self._seg_manual_mode = False

            self._queue = queue.Queue(maxsize=1024)
            self.enabled = True
            self._worker = threading.Thread(target=self._run_worker, name="SessionDiag", daemon=True)
            self._worker.start()

            info = self._collect_session_info(cfg=cfg, capture=capture, mouse=mouse)
            self._enqueue(("session_info", info))
            logger.info("[Diag] Hold-to-lock logging & screenshots enabled -> %s", run_dir)
            return run_dir

    def disable(self, timeout: float = 1.5) -> None:
        with self._lock:
            self._stop_locked(timeout=timeout)

    def flush(self, timeout: float = 1.5) -> None:
        with self._lock:
            if self._in_seg:
                self._finalize_segment_locked(reason="flush")
            worker = self._worker
            q = self._queue
        if not self.enabled or worker is None:
            return
        done = threading.Event()
        try:
            q.put(("flush", done), timeout=0.5)
            done.wait(timeout=max(0.1, float(timeout)))
        except Exception:
            pass

    def stop(self, timeout: float = 1.5) -> None:
        self.disable(timeout=timeout)

    def _stop_locked(self, timeout: float = 1.5) -> None:
        if self._in_seg:
            self._finalize_segment_locked(reason="shutdown")
        self.enabled = False
        worker = self._worker
        if worker is not None:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(None)
                except Exception:
                    pass
            worker.join(timeout=max(0.1, float(timeout)))
        self._worker = None

    # ------------------------------------------------------------ environment
    def _collect_session_info(self, cfg: Any = None, capture: Any = None, mouse: Any = None) -> dict[str, Any]:
        info: dict[str, Any] = {
            "started_at": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "cwd": str(Path.cwd()),
            "pid": os.getpid(),
            "platform": os.name,
        }
        if IS_WINDOWS:
            try:
                import ctypes

                user32 = ctypes.windll.user32
                info["win_system_metrics"] = {
                    "sm_cxscreen": int(user32.GetSystemMetrics(0)),
                    "sm_cyscreen": int(user32.GetSystemMetrics(1)),
                    "sm_xvirtualscreen": int(user32.GetSystemMetrics(76)),
                    "sm_yvirtualscreen": int(user32.GetSystemMetrics(77)),
                    "sm_cxvirtualscreen": int(user32.GetSystemMetrics(78)),
                    "sm_cyvirtualscreen": int(user32.GetSystemMetrics(79)),
                }
            except Exception:
                pass
            try:
                import winreg

                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\Mouse") as k:
                    info["win_mouse_reg"] = {
                        n: winreg.QueryValueEx(k, n)[0]
                        for n in ("MouseSensitivity", "MouseSpeed", "MouseThreshold1", "MouseThreshold2")
                    }
            except Exception:
                pass

        if capture is not None:
            try:
                from screeninfo import get_monitors

                info["monitors"] = [
                    {
                        "name": getattr(m, "name", ""),
                        "x": int(m.x),
                        "y": int(m.y),
                        "width": int(m.width),
                        "height": int(m.height),
                        "is_primary": bool(getattr(m, "is_primary", False)),
                    }
                    for m in get_monitors()
                ]
            except Exception:
                pass
            info["capture"] = {
                "backend": getattr(capture, "_capture_backend", None),
                "publish_mode": getattr(capture, "_publish_mode", None),
                "monitor_region": _to_jsonable(getattr(capture, "_monitor_region", None)),
                "frame_size": _to_jsonable(capture.frame_size()) if hasattr(capture, "frame_size") else None,
            }

        if cfg is not None:
            keys = (
                "detection_window_width", "detection_window_height", "circle_capture",
                "capture_fps", "mss_capture", "Bettercam_capture", "Obs_capture",
                "aim_mode", "aim_game_profile", "aim_team_filter", "aim_bone_mode",
                "aim_target_lock_mode", "aim_smoothing", "aim_max_counts_per_frame",
                "aim_lock_strength", "aim_lock_strength_beep",
                "aim_input_lag_ms", "aim_ow2_sensitivity", "aim_cs2_sensitivity",
                "mouse_dpi", "mouse_sensitivity", "mouse_ghub", "makcu_move",
                "arduino_move", "mouse_rzr", "mouse_auto_aim", "hideout_targets",
                "disable_headshot", "disable_tracker", "AI_model_name",
                "ai_model_image_size", "AI_conf", "hotkey_targeting", "hotkey_lock_track",
                "hotkey_switch_target", "hotkey_pause",
                "hotkey_lock_strength", "hotkey_lock_strength_down",
                "show_window", "debug_window_scale_percent", "spawn_window_pos_x", "spawn_window_pos_y",
            )
            info["config"] = {k: _to_jsonable(getattr(cfg, k, None)) for k in keys if hasattr(cfg, k)}

        if mouse is not None:
            info["mouse_init"] = self._mouse_profile_payload(mouse)
        return _to_jsonable(info)

    @staticmethod
    def _mouse_profile_payload(mouse: Any) -> dict[str, Any]:
        ctrl = getattr(mouse, "controller", None)
        p = getattr(ctrl, "params", None)
        gh = getattr(mouse, "ghub", None)
        mk = getattr(mouse, "makcu", None)
        return {
            "detected_game": getattr(mouse, "detected_game", None),
            "monitor_size": _to_jsonable(getattr(mouse, "_monitor_size", None)),
            "capture_size": _to_jsonable(getattr(mouse, "_capture_size", None)),
            "counts_per_deg_x": _round_num(getattr(ctrl, "_counts_per_deg_x", None), 4) if ctrl else None,
            "counts_per_deg_y": _round_num(getattr(ctrl, "_counts_per_deg_y", None), 4) if ctrl else None,
            "eff_gain_scale": _round_num(getattr(ctrl, "eff_gain_scale", None), 4) if ctrl else None,
            "lock_strength": _round_num(getattr(p, "lock_strength", None), 2) if p is not None else None,
            "params": {
                "mode": getattr(p, "mode", None),
                "sensitivity": getattr(p, "sensitivity", None),
                "yaw": getattr(p, "yaw_deg_per_count", None),
                "hfov": getattr(p, "horizontal_fov_deg", None),
                "mon_w": getattr(p, "monitor_width", None),
                "mon_h": getattr(p, "monitor_height", None),
                "cap_w": getattr(p, "capture_width", None),
                "cap_h": getattr(p, "capture_height", None),
                "max_counts": getattr(p, "max_counts_per_frame", None),
            }
            if p is not None
            else None,
            "ghub": {
                "present": gh is not None,
                "protocol": getattr(gh, "protocol", None) if gh is not None else None,
                "gmok": getattr(gh, "gmok", None) if gh is not None else None,
                "ioctl_dropped": getattr(gh, "ioctl_dropped", None) if gh is not None else None,
            },
            "makcu_connected": bool(getattr(mk, "is_connected", False)) if mk is not None else False,
            "makcu": {
                "connected": bool(getattr(mk, "is_connected", False)) if mk is not None else False,
                "port": getattr(mk, "connected_port", None) if mk is not None else None,
                "baud": getattr(mk, "active_baudrate", None) if mk is not None else None,
                "version": getattr(mk, "firmware_version", None) if mk is not None else None,
            },
        }

    def _poll_foreground(self, now_wall: float) -> dict[str, Any]:
        if not IS_WINDOWS:
            return {"exe": "", "title": "", "is_own_window": False}
        try:
            import ctypes

            hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
        except Exception:
            hwnd = 0
        if hwnd != self._fg_cache_hwnd or (now_wall - self._fg_cache_at) >= 0.40:
            self._fg_cache_hwnd = hwnd
            self._fg_cache_at = now_wall
            self._fg_cache = _foreground_snapshot()
        return self._fg_cache

    # ------------------------------------------------------------- per-frame
    def record_frame(
        self,
        *,
        now: float,
        cfg: Any,
        mouse: Any,
        selector: Any,
        raw_boxes_xyxy: np.ndarray,
        raw_classes: np.ndarray,
        raw_confidences: np.ndarray,
        result: Any,
        raw_image: Optional[np.ndarray],
        aim_active: bool,
        strict_lock: bool,
        shooting_state: bool,
        cam_shift_px: tuple[float, float],
        switch_target: bool = False,
        aim_output: Any = None,
        dispatch_info: Optional[dict[str, Any]] = None,
        circle_capture: Optional[bool] = None,
    ) -> None:
        if not self.enabled:
            return

        now_wall = time.monotonic()
        self._frame_seq += 1
        target = getattr(result, "target", None)
        ctrl = getattr(mouse, "controller", None)
        hold_lock = getattr(selector, "_hold_lock", None)

        raw_boxes_list = [
            [
                round(float(b[0]), 1),
                round(float(b[1]), 1),
                round(float(b[2]), 1),
                round(float(b[3]), 1),
                int(c),
                round(float(cf), 3),
            ]
            for b, c, cf in zip(raw_boxes_xyxy, raw_classes, raw_confidences)
        ]

        kept_boxes_list = [
            [
                round(float(b[0]), 1),
                round(float(b[1]), 1),
                round(float(b[2]), 1),
                round(float(b[3]), 1),
                int(c),
                round(float(cf), 3),
                int(tid) if tid is not None else None,
            ]
            for b, c, cf, tid in zip(
                getattr(result, "boxes_xyxy", ()),
                getattr(result, "classes", ()),
                getattr(result, "confidences", ()),
                getattr(result, "track_ids", ()),
            )
        ]

        sup_boxes = getattr(result, "suppressed_boxes", ())
        sup_reasons = getattr(result, "suppressed_reasons", ())
        suppressed_list = [
            {
                "box": [round(float(v), 1) for v in b],
                "reason": str(r),
            }
            for b, r in zip(sup_boxes, sup_reasons)
        ]

        cx = float(getattr(mouse, "center_x", 160.0))
        cy = float(getattr(mouse, "center_y", 160.0))
        target_dict = None
        if target is not None:
            target_dict = {
                "cls": int(target.cls),
                "track_id": int(target.track_id) if target.track_id is not None else None,
                "lock_id": int(target.lock_id) if getattr(target, "lock_id", None) is not None else None,
                "aim_part": str(getattr(target, "aim_part", "body")),
                "x": round(float(target.x), 2),
                "y": round(float(target.y), 2),
                "box_x": round(float(target.box_x), 2) if target.box_x is not None else None,
                "box_y": round(float(target.box_y), 2) if target.box_y is not None else None,
                "w": round(float(target.w), 1),
                "h": round(float(target.h), 1),
                "dx_px": round(float(target.x) - cx, 2),
                "dy_px": round(float(target.y) - cy, 2),
            }

        out_dict = None
        if aim_output is not None:
            out_dict = {
                "move_x": int(aim_output.move_x),
                "move_y": int(aim_output.move_y),
                "pred_x": round(float(aim_output.predicted_x), 2),
                "pred_y": round(float(aim_output.predicted_y), 2),
                "err_x_deg": _round_num(aim_output.error_x_deg, 4),
                "err_y_deg": _round_num(aim_output.error_y_deg, 4),
                "err_x_cnt": _round_num(aim_output.error_x_counts, 2),
                "err_y_cnt": _round_num(aim_output.error_y_counts, 2),
                "vel_x_deg_s": _round_num(aim_output.velocity_x_deg_s, 2),
                "vel_y_deg_s": _round_num(aim_output.velocity_y_deg_s, 2),
                "gain": _round_num(aim_output.gain, 4),
                "horizon_ms": _round_num(aim_output.horizon_ms, 2),
                "dt_ms": _round_num(aim_output.dt_ms, 2),
                "target_changed": bool(aim_output.target_changed),
                "eff_gain_scale": _round_num(getattr(ctrl, "eff_gain_scale", None), 4) if ctrl else None,
                "est_lag_ms": _round_num(getattr(ctrl, "est_lag_s", 0.0) * 1000.0, 2) if ctrl else None,
                "lock_strength": _round_num(getattr(getattr(ctrl, "params", None), "lock_strength", None), 2) if ctrl else None,
                "cam_vis_x": _round_num(getattr(ctrl, "cam_visible_x", None), 4) if ctrl else None,
                "cam_vis_y": _round_num(getattr(ctrl, "cam_visible_y", None), 4) if ctrl else None,
                "filt_x": _round_num(getattr(ctrl, "filt_screen_x", None), 4) if ctrl else None,
                "filt_y": _round_num(getattr(ctrl, "filt_screen_y", None), 4) if ctrl else None,
                "pending_x": _round_num(getattr(ctrl, "pending_x", None), 3) if ctrl else None,
                "pending_y": _round_num(getattr(ctrl, "pending_y", None), 3) if ctrl else None,
                "inflight": len(getattr(ctrl, "_moves", ())) if ctrl else 0,
            }

        fg_info = self._poll_foreground(now_wall)
        params = getattr(ctrl, "params", None)
        prof_sig = (
            getattr(mouse, "detected_game", None),
            getattr(params, "monitor_width", None),
            getattr(params, "monitor_height", None),
            getattr(params, "capture_width", None),
            getattr(params, "capture_height", None),
            _round_num(getattr(ctrl, "_counts_per_deg_x", None), 3) if ctrl else None,
        )

        event = {
            "wall": datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "ts": round(float(now), 6),
            "frame": self._frame_seq,
            "keys": {
                "lock_track": bool(strict_lock),
                "targeting": bool(shooting_state),
                "switch_target": bool(switch_target),
                "aim_active": bool(aim_active),
                "auto_aim": bool(getattr(cfg, "mouse_auto_aim", False)),
            },
            "fg": {
                "exe": fg_info.get("exe", ""),
                "title": fg_info.get("title", ""),
                "own": bool(fg_info.get("is_own_window", False)),
                "game": getattr(mouse, "detected_game", None),
                "profile": mouse._active_profile_key() if hasattr(mouse, "_active_profile_key") else None,
            },
            "geom": {
                "cx": round(cx, 1),
                "cy": round(cy, 1),
                "cap": [
                    int(getattr(params, "capture_width", 0) or 0),
                    int(getattr(params, "capture_height", 0) or 0),
                ],
                "mon": [
                    int(getattr(params, "monitor_width", 0) or 0),
                    int(getattr(params, "monitor_height", 0) or 0),
                ],
                "raw_shape": list(raw_image.shape[:2]) if raw_image is not None else None,
                "circle_capture": bool(getattr(cfg, "circle_capture", False) if circle_capture is None else circle_capture),
                "cam_shift_px": [_round_num(cam_shift_px[0], 2), _round_num(cam_shift_px[1], 2)],
            },
            "raw_boxes": raw_boxes_list,
            "kept_boxes": kept_boxes_list,
            "suppressed": suppressed_list,
            "selector": {
                "hold_active": hold_lock is not None,
                "hold_canon_id": int(hold_lock.canonical_id) if hold_lock is not None else None,
                "hold_tid": hold_lock.track_id if hold_lock is not None else None,
                "hold_anchor": (
                    [_round_num(hold_lock.anchor_cx, 1), _round_num(hold_lock.anchor_cy, 1)]
                    if hold_lock is not None
                    else None
                ),
                "forbidden_tids": sorted(hold_lock.forbidden_track_ids) if hold_lock is not None else [],
                "last_track_id": getattr(selector, "last_track_id", None),
                "sticky_hits": int(getattr(selector, "sticky_hits", 0)),
            },
            "target": target_dict,
            "controller": out_dict,
            "dispatch": _to_jsonable(dispatch_info) if dispatch_info is not None else None,
        }

        shot_tag: Optional[str] = None
        save_raw_too = False

        lock_key_getter = getattr(mouse, "get_lock_track_key_state", None)
        lock_key_held = bool(lock_key_getter()) if callable(lock_key_getter) else bool(strict_lock)
        manual_hold = bool(shooting_state or lock_key_held)
        auto_only = bool(strict_lock and getattr(cfg, "mouse_auto_aim", False) and not manual_hold)
        has_signal = bool(raw_boxes_list or kept_boxes_list or target_dict is not None)

        with self._lock:
            if not self.enabled:
                return

            if prof_sig != self._last_profile_sig and (strict_lock or self._in_seg):
                self._last_profile_sig = prof_sig
                self._enqueue(("event", {"phase": "profile_snapshot", "frame": self._frame_seq, "mouse": self._mouse_profile_payload(mouse)}))

            if strict_lock and not self._in_seg and ((not auto_only) or has_signal):
                self._seg_manual_mode = not auto_only
                self._last_signal_at = now_wall
                self._start_segment_locked(now_wall=now_wall, fg_info=fg_info, mouse=mouse)
                for pre in self._pre_buffer:
                    self._enqueue(("event", pre))
                self._pre_buffer.clear()

            if self._in_seg:
                stats = self._seg_stats
                stats["frames"] += 1
                stats["end_wall"] = now_wall
                stats["last_fg_exe"] = fg_info.get("exe", "")
                stats["last_game"] = getattr(mouse, "detected_game", None)

                if manual_hold and strict_lock:
                    self._seg_manual_mode = True
                if has_signal:
                    self._last_signal_at = now_wall

                mx = int(out_dict["move_x"]) if out_dict else 0
                my = int(out_dict["move_y"]) if out_dict else 0
                stats["sum_move_x"] += mx
                stats["sum_move_y"] += my
                is_rev = bool(
                    target_dict is not None
                    and abs(float(target_dict.get("dx_px", 0.0))) >= 25.0
                    and mx != 0
                    and (float(target_dict.get("dx_px", 0.0)) * mx) < 0.0
                )
                if is_rev:
                    stats["reverse_frames"] += 1
                if target_dict is not None:
                    stats["target_frames"] += 1
                    stats["dpx_samples"].append((target_dict["dx_px"], target_dict["dy_px"]))
                    if len(stats["dpx_samples"]) > 600:
                        del stats["dpx_samples"][:300]
                if suppressed_list:
                    stats["suppressed_frames"] += 1
                if abs(mx) >= 3 and abs(my) <= 2:
                    stats["horiz_only_frames"] += 1
                    if mx > 0:
                        stats["horiz_right_frames"] += 1

                end_reason: Optional[str] = None
                if self._seg_manual_mode:
                    if not strict_lock:
                        end_reason = "key_release"
                else:
                    if not strict_lock:
                        end_reason = "auto_paused"
                    elif (not has_signal) and (now_wall - self._last_signal_at) >= 1.5:
                        end_reason = "idle_timeout"

                if end_reason is not None:
                    event["phase"] = "release"
                    event["seg_id"] = stats["seg_id"]
                    event["seg_frame"] = stats["frames"]
                    self._enqueue(("event", event))
                    if raw_image is not None and self._shots_saved < self._max_shots and (
                        self._seg_manual_mode or has_signal
                    ):
                        shot_tag = f"seg{stats['seg_id']:03d}_f{stats['frames']:04d}_release"
                    self._finalize_segment_locked(reason=end_reason)
                else:
                    event["phase"] = "active"
                    event["seg_id"] = stats["seg_id"]
                    event["seg_frame"] = stats["frames"]
                    self._enqueue(("event", event))

                    if raw_image is not None and self._shots_saved < self._max_shots:
                        sf = stats["frames"]
                        if sf <= 3:
                            shot_tag = f"seg{stats['seg_id']:03d}_f{sf:04d}_start"
                            save_raw_too = (sf == 1)
                            self._last_shot_at = now_wall
                        elif switch_target and (now_wall - self._last_event_shot_at) >= 0.08:
                            shot_tag = f"seg{stats['seg_id']:03d}_f{sf:04d}_sw"
                            self._last_event_shot_at = now_wall
                            self._last_shot_at = now_wall
                        elif is_rev and (now_wall - self._last_event_shot_at) >= 0.10:
                            shot_tag = f"seg{stats['seg_id']:03d}_f{sf:04d}_rev"
                            self._last_event_shot_at = now_wall
                            self._last_shot_at = now_wall
                        elif (abs(mx) >= 3 and abs(my) <= 2) and (now_wall - self._last_horiz_shot_at) >= 0.12:
                            shot_tag = f"seg{stats['seg_id']:03d}_f{sf:04d}_horiz"
                            self._last_horiz_shot_at = now_wall
                            self._last_shot_at = now_wall
                        elif (
                            (out_dict and out_dict.get("target_changed"))
                            or (target_dict is None and len(raw_boxes_list) > 0)
                        ) and (now_wall - self._last_event_shot_at) >= 0.10:
                            shot_tag = f"seg{stats['seg_id']:03d}_f{sf:04d}_change"
                            self._last_event_shot_at = now_wall
                            self._last_shot_at = now_wall
                        elif (self._seg_manual_mode or has_signal) and (now_wall - self._last_shot_at) >= self._shot_interval_s:
                            shot_tag = f"seg{stats['seg_id']:03d}_f{sf:04d}_tick"
                            self._last_shot_at = now_wall

                    if (not self._seg_manual_mode) and stats["frames"] >= 900:
                        self._finalize_segment_locked(reason="segment_split")
            else:
                pre_copy = dict(event)
                pre_copy["phase"] = "pre_trigger"
                self._pre_buffer.append(pre_copy)

        if shot_tag is not None and raw_image is not None:
            self._queue_screenshot(
                shot_tag=shot_tag,
                raw_image=raw_image.copy(),
                event=event,
                save_raw_too=save_raw_too,
            )

    def _start_segment_locked(self, now_wall: float, fg_info: dict[str, Any], mouse: Any) -> None:
        self._seg_seq += 1
        self._in_seg = True
        self._last_shot_at = 0.0
        self._last_horiz_shot_at = 0.0
        self._last_event_shot_at = 0.0
        self._seg_stats = {
            "seg_id": self._seg_seq,
            "start_iso": datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "start_wall": now_wall,
            "end_wall": now_wall,
            "frames": 0,
            "target_frames": 0,
            "suppressed_frames": 0,
            "horiz_only_frames": 0,
            "horiz_right_frames": 0,
            "reverse_frames": 0,
            "sum_move_x": 0,
            "sum_move_y": 0,
            "dpx_samples": [],
            "start_fg_exe": fg_info.get("exe", ""),
            "last_fg_exe": fg_info.get("exe", ""),
            "start_game": getattr(mouse, "detected_game", None),
            "last_game": getattr(mouse, "detected_game", None),
        }
        self._enqueue((
            "event",
            {
                "phase": "press_start",
                "seg_id": self._seg_seq,
                "wall": self._seg_stats["start_iso"],
                "fg": fg_info,
                "mouse": self._mouse_profile_payload(mouse),
            },
        ))

    def _finalize_segment_locked(self, reason: str) -> None:
        if not self._in_seg:
            return
        st = dict(self._seg_stats)
        self._in_seg = False
        dur_ms = max(0.0, (st["end_wall"] - st["start_wall"]) * 1000.0)
        samples = st.pop("dpx_samples", [])
        avg_dx = sum(x for x, _ in samples) / len(samples) if samples else 0.0
        avg_dy = sum(y for _, y in samples) / len(samples) if samples else 0.0
        st["duration_ms"] = round(dur_ms, 1)
        st["reason"] = reason
        st["avg_dx_px"] = round(avg_dx, 2)
        st["avg_dy_px"] = round(avg_dy, 2)
        st["shots_saved"] = self._shots_saved
        self._enqueue(("summary", st))

    def _enqueue(self, item: tuple[str, Any]) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self._dropped_events += 1

    def _queue_screenshot(
        self,
        shot_tag: str,
        raw_image: np.ndarray,
        event: dict[str, Any],
        save_raw_too: bool = False,
    ) -> None:
        item = (
            "shot",
            {
                "tag": shot_tag,
                "image": raw_image,
                "event": event,
                "save_raw_too": save_raw_too,
            },
        )
        try:
            self._queue.put_nowait(item)
            self._shots_saved += 1
        except queue.Full:
            self._dropped_shots += 1

    # -------------------------------------------------------- background I/O
    def _run_worker(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                kind, payload = item
                if kind == "flush":
                    self._flush_files()
                    payload.set()
                elif kind == "session_info" and self.run_dir is not None:
                    (self.run_dir / "session_info.json").write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                elif kind == "event":
                    self._write_event(payload)
                elif kind == "summary":
                    self._write_summary(payload)
                elif kind == "shot":
                    self._save_annotated_shot(payload)
        except Exception as exc:
            logger.warning("[Diag] Background writer error: %s", exc)
        finally:
            self._close_files()

    def _ensure_events_fp(self):
        if self._events_fp is None and self._events_path is not None:
            self._events_fp = self._events_path.open("a", encoding="utf-8", buffering=1)
        return self._events_fp

    def _write_event(self, payload: dict[str, Any]) -> None:
        fp = self._ensure_events_fp()
        if fp is None:
            return
        fp.write(json.dumps(_to_jsonable(payload), ensure_ascii=False) + "\n")

    def _write_summary(self, st: dict[str, Any]) -> None:
        self._write_event({"phase": "seg_summary", **st})
        if self._summary_path is None:
            self._flush_files()
            return
        line = (
            f"[seg_{st['seg_id']:03d}] {st['start_iso']} dur={st['duration_ms']}ms "
            f"frames={st['frames']} target_frames={st['target_frames']} "
            f"sup={st['suppressed_frames']} horiz_only={st['horiz_only_frames']} "
            f"(right={st['horiz_right_frames']}) rev={st.get('reverse_frames', 0)} "
            f"sum_move=({st['sum_move_x']}, {st['sum_move_y']}) "
            f"avg_dpx=({st['avg_dx_px']}, {st['avg_dy_px']}) "
            f"game={st['start_game']}->{st['last_game']} fg={st['start_fg_exe']}->{st['last_fg_exe']} "
            f"reason={st['reason']} shots={st['shots_saved']}\n"
        )
        with self._summary_path.open("a", encoding="utf-8") as fp:
            fp.write(line)
        self._flush_files()

    def _flush_files(self) -> None:
        if self._events_fp is not None:
            try:
                self._events_fp.flush()
                try:
                    import os
                    os.fsync(self._events_fp.fileno())
                except Exception:
                    pass
                self._events_fp.close()
            except Exception:
                pass
            self._events_fp = None

    def _close_files(self) -> None:
        if self._events_fp is not None:
            try:
                self._events_fp.flush()
                self._events_fp.close()
            except Exception:
                pass
            self._events_fp = None

    def _save_annotated_shot(self, payload: dict[str, Any]) -> None:
        if cv2 is None or self.frames_dir is None:
            return
        raw_img = payload["image"]
        ev = payload["event"]
        tag = payload["tag"]
        if payload.get("save_raw_too"):
            cv2.imwrite(str(self.frames_dir / f"{tag}_raw.jpg"), raw_img)

        h, w = raw_img.shape[:2]
        scale = 2 if max(h, w) <= 480 else 1
        canvas = (
            cv2.resize(raw_img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
            if scale > 1
            else raw_img.copy()
        )
        ch, cw = canvas.shape[:2]
        geom = ev.get("geom") or {}
        cx = int(round(float(geom.get("cx", w / 2.0)) * scale))
        cy = int(round(float(geom.get("cy", h / 2.0)) * scale))

        if geom.get("circle_capture"):
            cv2.circle(canvas, (cx, cy), max(4, min(cw, ch) // 2), (90, 90, 90), 1)

        # Suppressed detections (allies / viewmodel) in orange-yellow
        for sup in ev.get("suppressed") or ():
            bx1, by1, bx2, by2 = [int(round(float(v) * scale)) for v in sup["box"]]
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (0, 180, 255), 1)
            cv2.putText(
                canvas,
                f"SUP:{sup.get('reason', '')}",
                (max(2, bx1), max(12, by1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 180, 255),
                1,
                cv2.LINE_AA,
            )

        # Kept candidate boxes in green
        for kb in ev.get("kept_boxes") or ():
            bx1, by1, bx2, by2, cls_id, conf, tid = kb
            ix1, iy1, ix2, iy2 = (
                int(round(float(bx1) * scale)),
                int(round(float(by1) * scale)),
                int(round(float(bx2) * scale)),
                int(round(float(by2) * scale)),
            )
            cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), (0, 210, 0), 2)
            lbl = f"#{tid if tid is not None else '-'} c{cls_id} {float(conf):.2f}"
            cv2.putText(
                canvas,
                lbl,
                (max(2, ix1), max(12, iy1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 230, 0),
                1,
                cv2.LINE_AA,
            )

        # Crosshair centre in cyan
        cv2.line(canvas, (cx - 10, cy), (cx + 10, cy), (255, 255, 0), 1)
        cv2.line(canvas, (cx, cy - 10), (cx, cy + 10), (255, 255, 0), 1)

        # Final selected target & predicted aim point
        tgt = ev.get("target")
        ctrl = ev.get("controller") or {}
        if tgt is not None:
            tx = int(round(float(tgt["x"]) * scale))
            ty = int(round(float(tgt["y"]) * scale))
            bx = float(tgt["box_x"] if tgt.get("box_x") is not None else tgt["x"])
            by = float(tgt["box_y"] if tgt.get("box_y") is not None else tgt["y"])
            hw = float(tgt["w"]) * 0.5
            hh = float(tgt["h"]) * 0.5
            cv2.rectangle(
                canvas,
                (int(round((bx - hw) * scale)), int(round((by - hh) * scale))),
                (int(round((bx + hw) * scale)), int(round((by + hh) * scale))),
                (0, 0, 255),
                2,
            )
            cv2.line(canvas, (cx, cy), (tx, ty), (0, 255, 255), 2)
            cv2.circle(canvas, (tx, ty), 5, (0, 0, 255), -1)
            if ctrl.get("pred_x") is not None and ctrl.get("pred_y") is not None:
                px = int(round(float(ctrl["pred_x"]) * scale))
                py = int(round(float(ctrl["pred_y"]) * scale))
                cv2.circle(canvas, (px, py), 6, (255, 0, 255), 2)

        # Append dark HUD footer bar below frame so game pixels remain unobstructed
        footer_h = 104
        footer = np.zeros((footer_h, cw, 3), dtype=np.uint8)
        fg = ev.get("fg") or {}
        keys = ev.get("keys") or {}
        disp = ev.get("dispatch") or {}
        sel = ev.get("selector") or {}
        line1 = (
            f"seg={ev.get('seg_id','-')} f={ev.get('seg_frame','-')} {ev.get('phase','')} "
            f"| lock={int(bool(keys.get('lock_track')))} rmb={int(bool(keys.get('targeting')))} "
            f"| game={fg.get('game')} prof={fg.get('profile')} fg={fg.get('exe')}"
        )
        line2 = (
            f"cap={geom.get('cap')} mon={geom.get('mon')} circ={int(bool(geom.get('circle_capture')))} "
            f"raw={len(ev.get('raw_boxes') or ())} kept={len(ev.get('kept_boxes') or ())} sup={len(ev.get('suppressed') or ())} "
            f"| hold={int(bool(sel.get('hold_active')))} lid={sel.get('hold_canon_id')}"
        )
        if tgt is not None:
            line3 = (
                f"TGT c={tgt['cls']} tid={tgt['track_id']} lid={tgt['lock_id']} {tgt['aim_part']} "
                f"aim=({tgt['x']},{tgt['y']}) dpx=({tgt['dx_px']:+},{tgt['dy_px']:+})"
            )
        else:
            line3 = f"NO TARGET (hold={sel.get('hold_active')} anchor={sel.get('hold_anchor')} forb={sel.get('forbidden_tids')})"
        line4 = (
            f"MOVE=({ctrl.get('move_x', 0)},{ctrl.get('move_y', 0)}) deg=({ctrl.get('err_x_deg')},{ctrl.get('err_y_deg')}) "
            f"scale={ctrl.get('eff_gain_scale')} lag={ctrl.get('est_lag_ms')} str={ctrl.get('lock_strength','-')} vel=({ctrl.get('vel_x_deg_s')},{ctrl.get('vel_y_deg_s')}) "
            f"drv={disp.get('backend')} ok={disp.get('dispatched')} ret={disp.get('ret')}"
        )

        for idx, text in enumerate((line1, line2, line3, line4)):
            cv2.putText(
                footer,
                text[:120],
                (8, 22 + idx * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 235, 235) if idx != 3 else (140, 255, 180),
                1,
                cv2.LINE_AA,
            )

        out_img = np.vstack([canvas, footer])
        cv2.imwrite(str(self.frames_dir / f"{tag}.jpg"), out_img)


session_diag = SessionDiagRecorder()
