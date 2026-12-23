"""Frame-to-aim pipeline orchestration (pure Python, testable offline).

The live runtime (``run.py``) feeds inference output into :class:`FrameParser`
which in turn delegates target selection and aim processing to this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from logic.game_profiles import resolve_team_filter
from logic.target_selector import Candidate, SelectorConfig, TargetSelector
from logic.team_filter import AllyMemory, filter_ally_and_viewmodel_with_reasons
from logic.tracking import SimpleTracker


@dataclass
class FrameResult:
    target: Optional[Candidate] = None
    boxes_xyxy: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    classes: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    confidences: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    track_ids: list[Optional[int]] = field(default_factory=list)
    suppressed_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    suppressed_reasons: list[str] = field(default_factory=list)


def selector_config_from_cfg(cfg: Any, center_x: float, center_y: float, capture_w: int, capture_h: int) -> SelectorConfig:
    return SelectorConfig(
        disable_headshot=bool(cfg.disable_headshot),
        hideout_targets=bool(cfg.hideout_targets),
        body_y_offset=float(cfg.body_y_offset),
        center_x=center_x,
        center_y=center_y,
        capture_width=int(capture_w),
        capture_height=int(capture_h),
        min_confidence=float(getattr(cfg, "AI_conf", 0.0)),
        visibility_mode=str(getattr(cfg, "aim_visibility_mode", "off")).strip().lower(),
        visibility_iou=float(getattr(cfg, "aim_visibility_iou", 0.15)),
        tracker_required=bool(getattr(cfg, "aim_tracker_required", False)),
        lock_target=bool(getattr(cfg, "mouse_lock_target", False)),
        head_hold_ms=float(getattr(cfg, "aim_head_hold_ms", 180.0)),
        bone_mode=str(getattr(cfg, "aim_bone_mode", "head_priority")).strip().lower(),
        head_y_offset=float(getattr(cfg, "aim_head_y_offset", 0.06)),
        head_fallback_y_offset=float(getattr(cfg, "aim_head_fallback_y_offset", 0.38)),
        target_lock_mode=str(getattr(cfg, "aim_target_lock_mode", "sticky")).strip().lower(),
        switch_delay_ms=float(getattr(cfg, "aim_switch_delay_ms", 120.0)),
        switch_max_radius=float(getattr(cfg, "aim_switch_max_radius", 0.35)),
        lost_grace_ms=float(getattr(cfg, "aim_lost_grace_ms", 80.0)),
        lock_strength=float(getattr(cfg, "aim_lock_strength", 0.50)),
        hold_release_ms=float(getattr(cfg, "aim_hold_release_ms", 460.0)),
    )


class AimPipeline:
    def __init__(self, tracker: Optional[SimpleTracker] = None):
        self.tracker = tracker or SimpleTracker()
        self.selector = TargetSelector()
        self.ally_memory = AllyMemory()
        self.track_ids: list[Optional[int]] = []
        self.last_result: Optional[FrameResult] = None
        self._fallback_track_id: int = -1
        self._last_fallback_pos: Optional[tuple[float, float]] = None

    def reset(self) -> None:
        self.tracker.reset()
        self.selector.reset()
        self.ally_memory.reset()
        self.track_ids = []
        self._fallback_track_id = -1
        self._last_fallback_pos = None

    def process_detections(
        self,
        boxes_xyxy: Sequence[Sequence[float]],
        classes: Sequence[int],
        confidences: Sequence[float],
        timestamp: float,
        cfg: Any,
        center_x: float,
        center_y: float,
        capture_w: int,
        capture_h: int,
        aim_active: bool = False,
        image_bgr: Optional[np.ndarray] = None,
        detected_game: Optional[str] = None,
        strict_lock: bool = False,
        cam_shift_px: tuple[float, float] = (0.0, 0.0),
        switch_target: bool = False,
    ) -> FrameResult:
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        cls = np.asarray(classes, dtype=np.int64).reshape(-1)
        conf = np.asarray(confidences, dtype=np.float32).reshape(-1)
        if len(conf) == 0:
            conf = np.ones((len(boxes),), dtype=np.float32)

        team_mode = resolve_team_filter(cfg, detected_game)
        filter_vm = bool(getattr(cfg, "aim_filter_viewmodel", True))
        ignore_occluded = bool(getattr(cfg, "aim_ignore_ally_occluded", True))
        if team_mode == "off":
            self.ally_memory.reset()

        suppressed_boxes = np.zeros((0, 4), dtype=np.float32)
        suppressed_reasons: list[str] = []
        if len(boxes) > 0 and (image_bgr is not None) and (team_mode != "off" or filter_vm):
            suppressed_map = filter_ally_and_viewmodel_with_reasons(
                boxes,
                cls,
                image_bgr,
                mode=team_mode,
                filter_viewmodel=filter_vm,
                ignore_ally_occluded=ignore_occluded,
                memory=self.ally_memory if team_mode != "off" else None,
                now=timestamp,
                confidences=conf,
            )
            if suppressed_map:
                sup_indices = sorted(suppressed_map)
                suppressed_boxes = boxes[np.asarray(sup_indices, dtype=np.int64)]
                suppressed_reasons = [suppressed_map[i] for i in sup_indices]
                keep = [i for i in range(len(boxes)) if i not in suppressed_map]
                if keep:
                    keep_idx = np.asarray(keep, dtype=np.int64)
                    boxes = boxes[keep_idx]
                    cls = cls[keep_idx]
                    conf = conf[keep_idx]
                else:
                    boxes = np.zeros((0, 4), dtype=np.float32)
                    cls = np.zeros((0,), dtype=np.int64)
                    conf = np.zeros((0,), dtype=np.float32)

        n = len(boxes)

        max_gap_ms = float(getattr(cfg, "aim_track_max_gap_ms", 150.0))
        if max_gap_ms > 0.0:
            self.tracker.max_age_ms = max_gap_ms

        use_tracker = not bool(getattr(cfg, "disable_tracker", False))
        if use_tracker:
            track_ids = self.tracker.update(boxes, cls.tolist(), conf.tolist(), timestamp, cam_shift_px=cam_shift_px)
            hits_list = getattr(self.tracker, "last_hits", [1] * n)
        else:
            track_ids = [None] * n
            hits_list = [1] * n
        self.track_ids = track_ids

        candidates: list[Candidate] = []
        for i in range(n):
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            candidates.append(
                Candidate(
                    index=i,
                    x=(x1 + x2) / 2.0,
                    y=(y1 + y2) / 2.0,
                    w=x2 - x1,
                    h=y2 - y1,
                    cls=int(cls[i]),
                    confidence=float(conf[i]),
                    track_id=track_ids[i],
                    xyxy=(x1, y1, x2, y2),
                    hits=int(hits_list[i]) if i < len(hits_list) else 1,
                )
            )

        self.selector.update_config(selector_config_from_cfg(cfg, center_x, center_y, capture_w, capture_h))
        target = self.selector.select(
            candidates,
            now=timestamp,
            aim_active=aim_active,
            strict_lock=strict_lock,
            cam_shift_px=cam_shift_px,
            switch_target=switch_target,
        )
        if target is None:
            self._last_fallback_pos = None
        elif target.track_id is None and not bool(getattr(cfg, "aim_tracker_required", False)):
            tx = float(target.box_x if target.box_x is not None else target.x)
            ty = float(target.box_y if target.box_y is not None else target.y)
            gate = max(36.0, float(target.w) * 1.4, float(target.h) * 0.9)
            if self._last_fallback_pos is not None:
                px, py = self._last_fallback_pos
                if float(np.hypot(tx - px, ty - py)) > gate:
                    self._fallback_track_id -= 1
            target.track_id = target.lock_id if target.lock_id is not None else self._fallback_track_id
            self._last_fallback_pos = (tx, ty)

        result = FrameResult(
            target=target,
            boxes_xyxy=boxes,
            classes=cls,
            confidences=conf,
            track_ids=track_ids,
            suppressed_boxes=suppressed_boxes,
            suppressed_reasons=suppressed_reasons,
        )
        self.last_result = result
        return result
