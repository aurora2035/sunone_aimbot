"""Candidate filtering, visibility estimation and target selection.

Pure NumPy/std-lib logic shared by the live pipeline and offline tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Iterable, Optional, Sequence

import numpy as np


@dataclass
class Candidate:
    index: int
    x: float  # aim point x in capture pixels
    y: float  # aim point y in capture pixels
    w: float
    h: float
    cls: int
    confidence: float = 1.0
    track_id: Optional[int] = None
    xyxy: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    visible: bool = True
    occluded_by: Optional[int] = None
    hits: int = 1
    aim_part: str = "body"  # "head" | "body" | "hideout"
    box_x: Optional[float] = None  # geometric box centre for bScope
    box_y: Optional[float] = None
    lock_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.box_x is None:
            self.box_x = self.x
        if self.box_y is None:
            self.box_y = self.y


@dataclass
class SelectorConfig:
    disable_headshot: bool = False
    hideout_targets: bool = False
    body_y_offset: float = 0.0
    head_class: int = 1
    player_class: int = 0
    hideout_class_ids: tuple[int, ...] = (5, 6)
    center_x: float = 160.0
    center_y: float = 160.0
    capture_width: int = 320
    capture_height: int = 320
    min_confidence: float = 0.0
    border_margin: float = 0.0
    min_box_size: float = 3.0
    head_attach_ratio: float = 1.0
    visibility_mode: str = "off"
    visibility_iou: float = 0.15
    prefer_head: bool = True
    tracker_required: bool = False
    lock_target: bool = False
    head_hold_ms: float = 180.0
    bone_mode: str = "head_priority"  # "head_priority" | "head_only" | "upper_body"
    head_y_offset: float = 0.0
    head_fallback_y_offset: float = 0.38
    target_lock_mode: str = "sticky"  # "sticky" | "hard" | "nearest"
    switch_delay_ms: float = 120.0
    switch_max_radius: float = 0.35
    lost_grace_ms: float = 80.0
    lock_strength: float = 0.50
    hold_release_ms: float = 460.0


@dataclass
class _HeadAnchor:
    rel_x: float
    rel_y: float
    rel_w: float
    rel_h: float
    ref_bw: float
    ref_bh: float
    last_time: float


@dataclass
class _BoneState:
    part: str  # "head" | "body"
    head_streak: int = 0
    last_head_det_at: float = -1e9
    last_switch_at: float = -1e9
    last_seen_at: float = -1e9
    blend_from_rel_y: float = 0.0
    blend_start_at: float = -1e9
    blend_dur_s: float = 0.0
    last_rel_y: float = -0.31
    last_aim_y: float = 0.0


def _clamp_rel_y(val: float) -> float:
    return max(-0.58, min(0.10, float(val)))


def _eval_bone_blend(state: _BoneState, ts: float, target_rel_y: float) -> float:
    """Blend normalized vertical offset relative to body center for smooth bone changes."""
    if state.blend_dur_s <= 0.0:
        state.last_rel_y = target_rel_y
        return target_rel_y
    elapsed = ts - state.blend_start_at
    if elapsed >= state.blend_dur_s or elapsed < 0.0:
        state.blend_dur_s = 0.0
        state.last_rel_y = target_rel_y
        return target_rel_y
    u = elapsed / state.blend_dur_s
    if state.part == "head":
        # Fast ease-out upward onto head so headshots stay snappy without harsh vertical snaps.
        ease = 1.0 - (1.0 - u) * (1.0 - u)
    else:
        # Gentle smoothstep downward to upper chest after sustained head loss.
        ease = u * u * (3.0 - 2.0 * u)
    rel = state.blend_from_rel_y + (target_rel_y - state.blend_from_rel_y) * ease
    state.last_rel_y = rel
    return rel


@dataclass
class _HoldLockState:
    canonical_id: int
    track_id: Optional[int]
    alias_ids: set[int]
    anchor_xyxy: tuple[float, float, float, float]
    anchor_cx: float
    anchor_cy: float
    anchor_w: float
    anchor_h: float
    anchor_is_body: bool
    last_aim_x: float
    last_aim_y: float
    last_seen_at: float
    vx_px: float = 0.0
    vy_px: float = 0.0
    forbidden_track_ids: set[int] = field(default_factory=set)
    forbidden_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)

    def all_ids(self) -> set[int]:
        ids = set(self.alias_ids)
        if self.track_id is not None:
            ids.add(self.track_id)
        return ids


def active_class_ids(cfg: object) -> tuple[int, ...]:
    ids = {0}
    if getattr(cfg, "hideout_targets", False):
        ids.update((5, 6))
    if not getattr(cfg, "disable_headshot", False):
        ids.add(1)
    return tuple(sorted(ids))


def _box_inter_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _same_entity_overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    """Return True if two boxes likely represent split/partial detections of the same person."""
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    inter = _box_inter_area(a, b)
    if inter <= 0.0:
        return False
    area_a = aw * ah
    area_b = bw * bh
    iou = inter / max(1e-6, area_a + area_b - inter)
    if iou >= 0.22:
        return True
    if (inter / max(1e-6, min(area_a, area_b))) >= 0.45:
        return True
    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    ratio = area_a / max(1e-6, area_b)
    if 0.25 <= ratio <= 4.0 and math.hypot(acx - bcx, acy - bcy) <= min(aw, ah, bw, bh) * 0.40:
        return True
    # Upper-torso + lower-legs split detections share strong horizontal alignment
    # and a substantial vertical joint band even when overall box IoU stays below 0.22.
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    if (
        0.20 <= ratio <= 5.0
        and (ix / min(aw, bw)) >= 0.65
        and (iy / min(ah, bh)) >= 0.22
        and abs(acx - bcx) <= 0.45 * max(aw, bw)
    ):
        return True
    return False


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _center_in_box(cx: float, cy: float, box: Sequence[float], margin: float = 0.0) -> bool:
    x1, y1, x2, y2 = box
    return (x1 + margin) <= cx <= (x2 - margin) and (y1 + margin) <= cy <= (y2 - margin)


def synthesize_head_from_body(
    candidates: Iterable[Candidate],
    target: Candidate,
    head_class: int = 1,
) -> Optional[Candidate]:
    """Snap a body aim point to a detected head box that belongs to it.

    A head box is considered attached when its centre lies in the upper part
    of the body box (or overlaps it substantially).  This avoids aiming at
    floating head boxes that belong to a different, closer/further player.
    """

    bx1, by1, bx2, by2 = target.xyxy
    bw, bh = max(1e-6, bx2 - bx1), max(1e-6, by2 - by1)
    best: Optional[Candidate] = None
    best_score = 0.0
    for cand in candidates:
        if cand.cls != head_class or cand.index == target.index:
            continue
        cx = (cand.xyxy[0] + cand.xyxy[2]) / 2.0
        cy = (cand.xyxy[1] + cand.xyxy[3]) / 2.0
        overlap = _box_iou(cand.xyxy, target.xyxy)
        hx1, hy1, hx2, hy2 = cand.xyxy
        hh = max(1e-6, hy2 - hy1)
        horizontal_ok = (bx1 - bw * 0.1) <= cx <= (bx2 + bw * 0.1)
        vertical_overlap = min(hy2, by2) - max(hy1, by1)
        vertical_ok = vertical_overlap > 0.0 and (by1 - hh * 0.35) <= cy <= by1 + bh * 0.55
        if overlap > 0.05 or (horizontal_ok and vertical_ok):
            score = overlap + cand.confidence * 0.25
            if score > best_score:
                best_score = score
                best = cand
    return best


def _head_belongs_to_any_body(head: Candidate, bodies: Sequence[Candidate]) -> bool:
    """Return True if a head box overlaps or sits on any detected player body."""
    if not bodies:
        return False
    hx1, hy1, hx2, hy2 = head.xyxy
    hcx = 0.5 * (hx1 + hx2)
    hcy = 0.5 * (hy1 + hy2)
    hh = max(1e-6, hy2 - hy1)
    for body in bodies:
        if _box_iou(head.xyxy, body.xyxy) > 0.02:
            return True
        bx1, by1, bx2, by2 = body.xyxy
        bw = max(1e-6, bx2 - bx1)
        bh = max(1e-6, by2 - by1)
        if (
            (bx1 - 0.15 * bw) <= hcx <= (bx2 + 0.15 * bw)
            and (by1 - max(0.20 * bh, 0.80 * hh)) <= hcy <= (by1 + 0.55 * bh)
            and hy2 >= by1 - max(6.0, 0.12 * bh)
        ):
            return True
    return False


class TargetSelector:
    def __init__(self, config: Optional[SelectorConfig] = None):
        self.config = config or SelectorConfig()
        self.last_track_id: Optional[int] = None
        self.last_index: Optional[int] = None
        self._last_alias_track_ids: set[int] = set()
        self.sticky_hits = 0
        self._head_anchors: dict[int, _HeadAnchor] = {}
        self._bone_states: dict[int, _BoneState] = {}
        self._last_seen_time: Optional[float] = None
        self._lost_at: Optional[float] = None
        self._had_active_lock: bool = False
        self._post_kill_hold: bool = False
        self._was_strict_lock: bool = False
        self._was_aim_active: bool = False
        self._hold_lock: Optional[_HoldLockState] = None
        self._next_hold_canonical_id: int = -1000
        self._switch_visited: list[tuple[set[int], Optional[tuple[float, float, float, float]], float]] = []
        self._last_target_box: Optional[tuple[float, float, float, float]] = None

    def update_config(self, config: SelectorConfig) -> None:
        self.config = config

    def reset(self) -> None:
        self.last_track_id = None
        self.last_index = None
        self._last_alias_track_ids.clear()
        self.sticky_hits = 0
        self._head_anchors.clear()
        self._bone_states.clear()
        self._last_seen_time = None
        self._lost_at = None
        self._had_active_lock = False
        self._post_kill_hold = False
        self._was_strict_lock = False
        self._was_aim_active = False
        self._hold_lock = None
        self._switch_visited.clear()
        self._last_target_box = None

    def _clear_strict_lock_state(self, clear_switch_history: bool = True) -> None:
        self._hold_lock = None
        self.last_track_id = None
        self.last_index = None
        self._last_alias_track_ids.clear()
        self.sticky_hits = 0
        self._last_seen_time = None
        self._lost_at = None
        self._had_active_lock = False
        self._post_kill_hold = False
        self._last_target_box = None
        if clear_switch_history:
            self._switch_visited.clear()

    @staticmethod
    def _hold_lock_expired(
        lock: "_HoldLockState",
        ts: float,
        hold_release_s: float,
        isolated_timeout_s: float = 0.095,
    ) -> bool:
        if hold_release_s <= 0.0:
            return False
        limit = hold_release_s if (lock.forbidden_track_ids or lock.forbidden_boxes) else min(hold_release_s, isolated_timeout_s)
        dt_gap = ts - lock.last_seen_at
        return dt_gap > limit or dt_gap < -1.0

    def _start_hold_lock(
        self,
        chosen: Candidate,
        chosen_als: set[int],
        aim_candidates: Sequence[Candidate],
        body_box_map: dict[int, tuple[float, float, float, float]],
        alias_map: dict[int, set[int]],
        ts: float,
    ) -> None:
        if chosen.track_id is not None:
            canonical_id = int(chosen.track_id)
        else:
            canonical_id = self._next_hold_canonical_id
            self._next_hold_canonical_id -= 1
        is_body = id(chosen) in body_box_map
        abox = body_box_map[id(chosen)] if is_body else chosen.xyxy
        acx = 0.5 * (abox[0] + abox[2])
        acy = 0.5 * (abox[1] + abox[3])
        aw = max(1.0, abox[2] - abox[0])
        ah = max(1.0, abox[3] - abox[1])

        forbidden: set[int] = set()
        forbidden_boxes: list[tuple[float, float, float, float]] = []
        for cand in aim_candidates:
            if cand is chosen:
                continue
            cbox = body_box_map.get(id(cand), cand.xyxy)
            if _same_entity_overlap(cbox, abox):
                continue
            for tid in alias_map.get(id(cand), ()):
                if tid not in chosen_als:
                    forbidden.add(tid)
            if cand.track_id is not None and cand.track_id not in chosen_als:
                forbidden.add(cand.track_id)
            forbidden_boxes.append((
                0.5 * (cbox[0] + cbox[2]),
                0.5 * (cbox[1] + cbox[3]),
                max(1.0, cbox[2] - cbox[0]),
                max(1.0, cbox[3] - cbox[1]),
            ))

        self._hold_lock = _HoldLockState(
            canonical_id=canonical_id,
            track_id=chosen.track_id,
            alias_ids=set(chosen_als),
            anchor_xyxy=abox,
            anchor_cx=acx,
            anchor_cy=acy,
            anchor_w=aw,
            anchor_h=ah,
            anchor_is_body=is_body,
            last_aim_x=chosen.x,
            last_aim_y=chosen.y,
            last_seen_at=ts,
            forbidden_track_ids=forbidden,
            forbidden_boxes=forbidden_boxes[:16],
        )

    def _update_hold_lock(
        self,
        lock: _HoldLockState,
        chosen: Candidate,
        chosen_als: set[int],
        aim_candidates: Sequence[Candidate],
        body_box_map: dict[int, tuple[float, float, float, float]],
        alias_map: dict[int, set[int]],
        ts: float,
    ) -> None:
        prev_was_body = bool(lock.anchor_is_body)
        prev_body_tid = lock.track_id
        is_body = id(chosen) in body_box_map

        # Replace stale historical aliases instead of accumulating IDs across
        # transient head/body swaps; keep prior body TID only while bridging a
        # brief body-only dropout via its attached head.
        next_aliases = set(chosen_als)
        if chosen.track_id is not None:
            next_aliases.add(chosen.track_id)
        if not is_body and prev_was_body and prev_body_tid is not None:
            next_aliases.add(prev_body_tid)
        lock.alias_ids = next_aliases
        if chosen.track_id is not None:
            lock.track_id = chosen.track_id
        for tid in lock.all_ids():
            lock.forbidden_track_ids.discard(tid)
        lock.forbidden_track_ids.discard(lock.canonical_id)

        dt = ts - lock.last_seen_at
        if is_body or not lock.anchor_is_body:
            cbox = body_box_map[id(chosen)] if is_body else chosen.xyxy
            ccx = 0.5 * (cbox[0] + cbox[2])
            ccy = 0.5 * (cbox[1] + cbox[3])
            cw = max(1.0, cbox[2] - cbox[0])
            ch = max(1.0, cbox[3] - cbox[1])
            if 1e-4 <= dt <= 0.25 and is_body == lock.anchor_is_body:
                raw_vx = (ccx - lock.anchor_cx) / dt
                raw_vy = (ccy - lock.anchor_cy) / dt
                lock.vx_px += 0.45 * (raw_vx - lock.vx_px)
                lock.vy_px += 0.45 * (raw_vy - lock.vy_px)
            lock.anchor_xyxy = cbox
            lock.anchor_cx = ccx
            lock.anchor_cy = ccy
            lock.anchor_w = cw
            lock.anchor_h = ch
            lock.anchor_is_body = is_body
        else:
            # Body flickered out while attached head held the lock: translate the
            # remembered body anchor gently with head motion so full-body re-entry
            # keeps accurate size/IoU without collapsing to head size.
            if 1e-4 <= dt <= 0.25:
                dx_a = chosen.x - lock.last_aim_x
                dy_a = chosen.y - lock.last_aim_y
                raw_vx = dx_a / dt
                raw_vy = dy_a / dt
                lock.vx_px += 0.35 * (raw_vx - lock.vx_px)
                lock.vy_px += 0.35 * (raw_vy - lock.vy_px)
                lock.anchor_cx += dx_a
                lock.anchor_cy += dy_a
                x1, y1, x2, y2 = lock.anchor_xyxy
                lock.anchor_xyxy = (x1 + dx_a, y1 + dy_a, x2 + dx_a, y2 + dy_a)

        lock.last_aim_x = chosen.x
        lock.last_aim_y = chosen.y
        lock.last_seen_at = ts

        own_ids = lock.all_ids()
        chosen_box = body_box_map.get(id(chosen), chosen.xyxy)
        new_forbidden_boxes: list[tuple[float, float, float, float]] = []
        for cand in aim_candidates:
            if cand is chosen:
                continue
            cbox = body_box_map.get(id(cand), cand.xyxy)
            if _same_entity_overlap(cbox, chosen_box) or _same_entity_overlap(cbox, lock.anchor_xyxy):
                continue
            for tid in alias_map.get(id(cand), ()):
                if tid not in own_ids:
                    lock.forbidden_track_ids.add(tid)
            if cand.track_id is not None and cand.track_id not in own_ids:
                lock.forbidden_track_ids.add(cand.track_id)
            new_forbidden_boxes.append((
                0.5 * (cbox[0] + cbox[2]),
                0.5 * (cbox[1] + cbox[3]),
                max(1.0, cbox[2] - cbox[0]),
                max(1.0, cbox[3] - cbox[1]),
            ))
        lock.forbidden_boxes = new_forbidden_boxes[:16]

    def _match_strict_hold(
        self,
        lock: _HoldLockState,
        aim_candidates: Sequence[Candidate],
        body_box_map: dict[int, tuple[float, float, float, float]],
        alias_map: dict[int, set[int]],
        ts: float,
        cam_shift_px: tuple[float, float] = (0.0, 0.0),
    ) -> Optional[Candidate]:
        locked_ids = lock.all_ids()

        def _c_aliases(cand: Candidate) -> set[int]:
            als = set(alias_map.get(id(cand), ()))
            if cand.track_id is not None:
                als.add(cand.track_id)
            return als

        def _c_box(cand: Candidate) -> tuple[float, float, float, float]:
            return body_box_map.get(id(cand), cand.xyxy)

        dt_gap = ts - lock.last_seen_at
        shift_cap = max(36.0, lock.anchor_w * 2.0, lock.anchor_h * 0.9)
        ext_dt = min(max(0.0, dt_gap), 0.20)
        dx_pred = max(-shift_cap, min(shift_cap, lock.vx_px * ext_dt))
        dy_pred = max(-shift_cap, min(shift_cap, lock.vy_px * ext_dt))
        pred_cx = lock.anchor_cx + dx_pred
        pred_cy = lock.anchor_cy + dy_pred
        cam_sx = float(cam_shift_px[0]) if cam_shift_px else 0.0
        cam_sy = float(cam_shift_px[1]) if cam_shift_px else 0.0
        shift_mag = math.hypot(cam_sx, cam_sy)
        cam_exp_cx = lock.anchor_cx - cam_sx
        cam_exp_cy = lock.anchor_cy - cam_sy

        raw_id_matches: list[Candidate] = []
        for cand in aim_candidates:
            als = _c_aliases(cand)
            if (cand.track_id is not None and cand.track_id == lock.track_id) or (als & locked_ids):
                raw_id_matches.append(cand)

        if raw_id_matches:
            jump_limit = (
                max(
                    105.0,
                    min(180.0, lock.anchor_w * 2.4),
                    min(195.0, lock.anchor_h * 1.25),
                    shift_mag * 1.35 + 42.0,
                )
                + max(0.0, dt_gap) * 220.0
            )
            valid_id_matches: list[tuple[float, int, Candidate]] = []
            for cand in raw_id_matches:
                cbox = _c_box(cand)
                ccx = 0.5 * (cbox[0] + cbox[2])
                ccy = 0.5 * (cbox[1] + cbox[3])
                d_pred = math.hypot(ccx - pred_cx, ccy - pred_cy)
                d_anchor = math.hypot(ccx - lock.anchor_cx, ccy - lock.anchor_cy)
                d_cam = math.hypot(ccx - cam_exp_cx, ccy - cam_exp_cy) if shift_mag >= 4.0 else d_anchor
                d_ref = min(d_pred, d_anchor, d_cam)
                is_primary = int(cand.track_id is not None and cand.track_id == lock.track_id)

                # Reject alias-only teleports onto forbidden bystanders AND tracker-swapped teleports onto adjacent people.
                bystander_hijack = False
                if lock.forbidden_boxes and (
                    ((not is_primary) and d_ref > max(48.0, lock.anchor_w * 1.5))
                    or (is_primary and d_ref > max(85.0, lock.anchor_w * 2.1, lock.anchor_h * 1.15))
                ):
                    d_other = min(math.hypot(ccx - fx, ccy - fy) for fx, fy, _, _ in lock.forbidden_boxes)
                    if d_other < max(24.0, lock.anchor_w * 0.80) and d_other < d_ref * 0.58:
                        bystander_hijack = True
                if d_ref > jump_limit or bystander_hijack or ((not is_primary) and d_ref > max(70.0, lock.anchor_w * 2.2) and len(raw_id_matches) >= 2):
                    if _same_entity_overlap(cbox, lock.anchor_xyxy):
                        continue
                    for bad_tid in _c_aliases(cand):
                        lock.alias_ids.discard(bad_tid)
                        if bad_tid != lock.track_id and bad_tid != lock.canonical_id:
                            lock.forbidden_track_ids.add(bad_tid)
                    continue
                valid_id_matches.append((d_ref, -is_primary, cand))

            if valid_id_matches:
                valid_id_matches.sort(key=lambda item: (item[0] - (8.0 if item[1] < 0 else 0.0), item[0]))
                best_cand = valid_id_matches[0][2]
                # Only forbid a colliding duplicate if it does NOT physically overlap the winner
                # (prevents split torso fragments from blacklisting their own primary body TID!).
                if len(valid_id_matches) > 1:
                    best_box = _c_box(best_cand)
                    winner_ids = _c_aliases(best_cand)
                    if best_cand.track_id is not None:
                        winner_ids.add(best_cand.track_id)
                    for _, _, loser in valid_id_matches[1:]:
                        if _same_entity_overlap(_c_box(loser), best_box):
                            continue
                        for bad_tid in _c_aliases(loser):
                            if bad_tid not in winner_ids and bad_tid != lock.canonical_id:
                                lock.alias_ids.discard(bad_tid)
                                lock.forbidden_track_ids.add(bad_tid)
                return best_cand

        max_spatial_gap = 0.18 if lock.track_id is None else 0.28
        if dt_gap < 0.0 or dt_gap > max_spatial_gap:
            return None

        dx = dx_pred
        dy = dy_pred
        pred_box = (
            lock.anchor_xyxy[0] + dx,
            lock.anchor_xyxy[1] + dy,
            lock.anchor_xyxy[2] + dx,
            lock.anchor_xyxy[3] + dy,
        )
        gate = max(28.0, min(95.0, max(lock.anchor_w, lock.anchor_h) * 0.90) + dt_gap * 140.0)
        anchor_area = max(1.0, lock.anchor_w * lock.anchor_h)
        if shift_mag >= 4.0 and dt_gap <= 0.25:
            ray_ux = -cam_sx / shift_mag
            ray_uy = -cam_sy / shift_mag
        else:
            ray_ux = 0.0
            ray_uy = 0.0

        best: Optional[Candidate] = None
        best_rank = float("inf")
        for cand in aim_candidates:
            als = _c_aliases(cand)
            if als & lock.forbidden_track_ids:
                continue

            has_body = id(cand) in body_box_map
            cbox = body_box_map[id(cand)] if has_body else cand.xyxy
            ccx = 0.5 * (cbox[0] + cbox[2])
            ccy = 0.5 * (cbox[1] + cbox[3])
            cw = max(1e-6, cbox[2] - cbox[0])
            ch = max(1e-6, cbox[3] - cbox[1])
            ov = _box_iou(cbox, pred_box)
            ov_anchor = _box_iou(cbox, lock.anchor_xyxy)
            ov_best = max(ov, ov_anchor)
            dist = math.hypot(ccx - pred_cx, ccy - pred_cy)
            d_anchor = math.hypot(ccx - lock.anchor_cx, ccy - lock.anchor_cy)
            d_best = min(dist, d_anchor)
            d_other = float("inf")
            if lock.forbidden_boxes:
                d_other = min(math.hypot(ccx - fx, ccy - fy) for fx, fy, _, _ in lock.forbidden_boxes)
                other_gate = max(48.0, max(cw, ch) * 1.15, dt_gap * 420.0)
                if not (als & locked_ids):
                    if ov_best < 0.20 and d_other <= other_gate and d_other < d_best * 0.92:
                        continue
                elif ov_best < 0.15 and d_other <= max(20.0, min(cw, ch) * 0.65, dt_gap * 220.0) and d_other < d_best * 0.70:
                    continue

            cam_corr_ok = False
            cam_corr_rank = float("inf")
            if shift_mag >= 4.0 and dt_gap <= 0.25:
                dx_s = ccx - lock.anchor_cx
                dy_s = ccy - lock.anchor_cy
                along = dx_s * ray_ux + dy_s * ray_uy
                perp = math.hypot(dx_s - along * ray_ux, dy_s - along * ray_uy)
                max_along = max(gate, min(220.0, shift_mag * 1.45 + 32.0))
                min_along = max(0.0, shift_mag * 0.35 - 24.0)
                max_perp = max(28.0, min(68.0, lock.anchor_w * 1.15))
                along_err = abs(along - shift_mag)
                max_along_err = max(36.0, shift_mag * 0.45 + 18.0)
                fb_clash = (
                    bool(lock.forbidden_boxes)
                    and d_other < max(42.0, min(cw, ch) * 1.1)
                    and d_other < d_best * 0.85
                )
                if min_along <= along <= max_along and along_err <= max_along_err and perp <= max_perp and not fb_clash:
                    cam_corr_ok = True
                    cam_corr_rank = gate + along_err + 1.5 * perp

            matched = False
            rank = d_best
            untagged_in_crowd = bool(lock.forbidden_boxes) and not (als & locked_ids)
            if has_body == lock.anchor_is_body:
                area_c = max(1.0, cw * ch)
                area_ratio = area_c / anchor_area
                ov_min = _box_inter_area(cbox, pred_box) / max(1.0, min(area_c, anchor_area))
                ov_anchor_min = _box_inter_area(cbox, lock.anchor_xyxy) / max(1.0, min(area_c, anchor_area))
                ov_min_best = max(ov_min, ov_anchor_min)
                tight_contain = (
                    ov_min_best >= 0.72
                    and d_best <= max(45.0, min(lock.anchor_w, lock.anchor_h, cw, ch) * 1.6)
                )
                size_ok = (0.25 <= area_ratio <= 4.0) or tight_contain
                if untagged_in_crowd:
                    # In multi-enemy scenes, a brand-new ID must show direct overlap/tight proximity
                    # to either the predicted or last-seen anchor (unless every bystander is far away).
                    crowd_clear = d_other > max(gate, d_best * 1.5)
                    pos_ok = (
                        (ov_best >= 0.14)
                        or (ov_min_best >= 0.30 and tight_contain)
                        or (d_best <= max(28.0, lock.anchor_w * 1.15))
                        or (crowd_clear and d_best <= gate)
                    )
                else:
                    pos_ok = (d_best <= gate) or (ov_best >= 0.15) or tight_contain
                if size_ok and pos_ok:
                    matched = True
                    rank = d_best - max(ov_best, ov_min_best * 0.6) * 40.0
                elif size_ok and (not untagged_in_crowd or cam_corr_rank <= gate + max(28.0, shift_mag * 0.5)) and cam_corr_ok:
                    matched = True
                    rank = cam_corr_rank
            elif lock.anchor_is_body and cand.cls == self.config.head_class:
                head_exp_y = pred_box[1] + 0.18 * lock.anchor_h
                head_dist = math.hypot(cand.x - pred_cx, cand.y - head_exp_y)
                in_upper = (
                    (pred_box[0] - 0.25 * lock.anchor_w) <= cand.x <= (pred_box[2] + 0.25 * lock.anchor_w)
                    and (pred_box[1] - 0.35 * lock.anchor_h) <= cand.y <= (pred_box[1] + 0.55 * lock.anchor_h)
                )
                if in_upper and head_dist <= max(24.0, lock.anchor_w * 0.9, lock.anchor_h * 0.45):
                    matched = True
                    rank = head_dist
            elif (not lock.anchor_is_body) and has_body:
                in_upper = (
                    (cbox[0] - 0.25 * cw) <= pred_cx <= (cbox[2] + 0.25 * cw)
                    and (cbox[1] - 0.35 * ch) <= pred_cy <= (cbox[1] + 0.55 * ch)
                )
                head_dist = math.hypot(ccx - pred_cx, (cbox[1] + 0.18 * ch) - pred_cy)
                if in_upper and head_dist <= max(24.0, cw * 0.9, ch * 0.45):
                    matched = True
                    rank = head_dist

            if matched and rank < best_rank:
                best_rank = rank
                best = cand

        return best

    def _clear_selection(self, ts: Optional[float], aim_active: bool) -> None:
        if aim_active and self._had_active_lock and self._lost_at is None:
            self._lost_at = self._last_seen_time if self._last_seen_time is not None else ts
            self._post_kill_hold = True
        self.last_track_id = None
        self.last_index = None
        self._last_alias_track_ids.clear()
        self.sticky_hits = 0
        self._had_active_lock = False
        self._last_target_box = None
        if not aim_active:
            self._switch_visited.clear()

    @staticmethod
    def _matches_target_signature(
        cand_als: set[int],
        cbox: tuple[float, float, float, float],
        sig_ids: set[int],
        sig_box: Optional[tuple[float, float, float, float]],
    ) -> bool:
        if sig_ids and cand_als and (cand_als & sig_ids):
            return True
        if sig_box is None:
            return False
        vx1, vy1, vx2, vy2 = sig_box
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)
        vcx = 0.5 * (vx1 + vx2)
        vcy = 0.5 * (vy1 + vy2)
        ccx = 0.5 * (cbox[0] + cbox[2])
        ccy = 0.5 * (cbox[1] + cbox[3])
        iou = _box_iou(cbox, sig_box)
        dist = math.hypot(ccx - vcx, ccy - vcy)
        if sig_ids and cand_als:
            return iou >= 0.55 and dist <= max(16.0, min(vw * 0.35, 28.0))
        return iou >= 0.25 or dist <= max(24.0, min(vw * 0.55, vh * 0.30))

    def _record_switch_visit(
        self,
        ids: set[int],
        box: Optional[tuple[float, float, float, float]],
        ts: float,
    ) -> None:
        clean_ids = {int(t) for t in ids if t is not None}
        if not clean_ids and box is None:
            return
        updated: list[tuple[set[int], Optional[tuple[float, float, float, float]], float]] = []
        for e_ids, e_box, e_ts in self._switch_visited:
            if (clean_ids and e_ids and (clean_ids & e_ids)) or (
                e_box is not None
                and box is not None
                and not (clean_ids and e_ids)
                and (_box_iou(e_box, box) >= 0.35)
            ):
                continue
            updated.append((e_ids, e_box, e_ts))
        updated.append((clean_ids, box, ts))
        self._switch_visited = updated[-12:]

    # -------------------------------------------------------------- filtering
    @staticmethod
    def _suppress_duplicates(
        candidates: list[Candidate],
        head_class: int,
        prefer_ids: Optional[set[int]] = None,
    ) -> tuple[list[Candidate], dict[int, set[int]]]:
        """Drop duplicate overlapping detections of the same class while preserving locked entities."""
        if len(candidates) <= 1:
            return candidates, {}
        pref = prefer_ids or set()
        # Locate heads so full-body boxes that own a detected head beat arbitrary split fragments.
        head_boxes = [c.xyxy for c in candidates if c.cls == head_class]

        def _rank_key(cand: Candidate) -> tuple[int, float]:
            is_pref = 1 if (cand.track_id is not None and cand.track_id in pref and cand.confidence >= 0.18) else 0
            area = max(0.0, (cand.xyxy[2] - cand.xyxy[0]) * (cand.xyxy[3] - cand.xyxy[1]))
            # Mild preference (+0.07) for more complete full-body detections over narrow split slices
            # when confidence scores are nearly tied (~0.01-0.05 difference).
            completeness = min(0.08, area / 60000.0) if cand.cls != head_class else 0.0
            has_head_bonus = 0.0
            if cand.cls != head_class and head_boxes:
                bx1, by1, bx2, by2 = cand.xyxy
                for hx1, hy1, hx2, hy2 in head_boxes:
                    hcx = 0.5 * (hx1 + hx2)
                    hcy = 0.5 * (hy1 + hy2)
                    if bx1 - 6.0 <= hcx <= bx2 + 6.0 and by1 - 10.0 <= hcy <= by1 + 0.55 * (by2 - by1):
                        has_head_bonus = 0.06
                        break
            return (is_pref, cand.confidence + completeness + has_head_bonus)

        ordered = sorted(candidates, key=_rank_key, reverse=True)
        kept: list[Candidate] = []
        merged_aliases: dict[int, set[int]] = {}
        for cand in ordered:
            thresh = 0.50 if cand.cls == head_class else 0.52
            area_c = max(1e-6, (cand.xyxy[2] - cand.xyxy[0]) * (cand.xyxy[3] - cand.xyxy[1]))
            dup_of: Optional[Candidate] = None
            for prev in kept:
                if prev.cls == cand.cls:
                    if _box_iou(prev.xyxy, cand.xyxy) >= thresh:
                        dup_of = prev
                        break
                    area_p = max(1e-6, (prev.xyxy[2] - prev.xyxy[0]) * (prev.xyxy[3] - prev.xyxy[1]))
                    inter = _box_inter_area(prev.xyxy, cand.xyxy)
                    ratio = area_c / area_p
                    if inter > 0.0 and 0.22 <= ratio <= 4.5 and (inter / min(area_p, area_c)) >= 0.68:
                        dup_of = prev
                        break
            if dup_of is None:
                kept.append(cand)
            elif cand.track_id is not None:
                merged_aliases.setdefault(dup_of.index, set()).add(int(cand.track_id))
        return kept, merged_aliases

    def _eligible(
        self,
        candidates: Sequence[Candidate],
        prefer_ids: Optional[set[int]] = None,
    ) -> tuple[list[Candidate], dict[int, set[int]]]:
        c = self.config
        active = {c.player_class}
        if not c.disable_headshot:
            active.add(c.head_class)
        if c.hideout_targets:
            active.update(c.hideout_class_ids)

        out: list[Candidate] = []
        for cand in candidates:
            if cand.cls not in active:
                continue
            if cand.w < c.min_box_size or cand.h < c.min_box_size:
                continue
            if cand.confidence < c.min_confidence:
                continue
            if c.border_margin > 0.0:
                x1, y1, x2, y2 = cand.xyxy
                m = c.border_margin
                if x1 <= m or y1 <= m or x2 >= c.capture_width - m or y2 >= c.capture_height - m:
                    continue
            out.append(cand)
        return self._suppress_duplicates(out, c.head_class, prefer_ids=prefer_ids)

    def _apply_visibility(self, candidates: Sequence[Candidate]) -> None:
        c = self.config
        for cand in candidates:
            cand.visible = True
            cand.occluded_by = None
        if c.visibility_mode == "off":
            return
        bodies = [x for x in candidates if x.cls == c.player_class]
        if len(bodies) < 2:
            return
        bodies.sort(key=lambda b: (b.xyxy[3] - b.xyxy[1]) * (b.xyxy[2] - b.xyxy[0]))
        for i, small in enumerate(bodies):
            sx1, sy1, sx2, sy2 = small.xyxy
            area_small = max(1e-6, (sx2 - sx1) * (sy2 - sy1))
            for big in bodies[i + 1:]:
                if not _center_in_box((sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0, big.xyxy):
                    continue
                bx1, by1, bx2, by2 = big.xyxy
                inter_w = max(0.0, min(sx2, bx2) - max(sx1, bx1))
                inter_h = max(0.0, min(sy2, by2) - max(sy1, by1))
                covered = (inter_w * inter_h) / area_small
                if covered >= c.visibility_iou:
                    small.visible = False
                    small.occluded_by = big.index
                    break

    # ---------------------------------------------------------------- scoring
    def _screen_distance(self, cand: Candidate) -> float:
        c = self.config
        return float(
            np.hypot(
                (cand.x - c.center_x) / max(c.capture_width, 1),
                (cand.y - c.center_y) / max(c.capture_height, 1),
            )
        )

    def select(
        self,
        candidates: Sequence[Candidate],
        now: Optional[float] = None,
        aim_active: bool = False,
        strict_lock: bool = False,
        cam_shift_px: tuple[float, float] = (0.0, 0.0),
        switch_target: bool = False,
    ) -> Optional[Candidate]:
        """Return the chosen candidate or ``None``."""

        c = self.config
        ts = time.monotonic() if now is None else float(now)
        strict_lock = bool(strict_lock)
        switch_target = bool(switch_target)
        prev_was_strict = self._was_strict_lock
        prev_was_aim = self._was_aim_active

        if prev_was_strict and not strict_lock:
            self._clear_strict_lock_state()
        elif strict_lock and not prev_was_strict:
            self._hold_lock = None
            if not prev_was_aim:
                self._clear_strict_lock_state()

        self._was_strict_lock = strict_lock
        self._was_aim_active = bool(aim_active)

        if not aim_active:
            self._lost_at = None
            self._had_active_lock = False
            self._post_kill_hold = False
            self._switch_visited.clear()
            self._last_target_box = None
        elif self._switch_visited:
            self._switch_visited = [
                item for item in self._switch_visited if 0.0 <= (ts - item[2]) <= 2.5
            ]

        eff_strength = max(0.10, min(1.00, float(getattr(c, "lock_strength", 0.50))))
        eff_head_hold_ms = float(c.head_hold_ms)
        if eff_strength >= 0.85 and eff_head_hold_ms > 0.0:
            eff_head_hold_ms = max(eff_head_hold_ms, 340.0 if eff_strength >= 0.95 else 300.0)

        # Prune expired head anchors and bone hysteresis states.
        if self._head_anchors and eff_head_hold_ms > 0.0:
            max_age_s = eff_head_hold_ms / 1000.0
            self._head_anchors = {
                tid: anc for tid, anc in self._head_anchors.items() if ts - anc.last_time <= max_age_s
            }
        else:
            self._head_anchors.clear()
        bone_ttl_s = max(0.85, float(getattr(c, "hold_release_ms", 460.0)) / 1000.0 + 0.35)
        if self._bone_states:
            self._bone_states = {
                k: st for k, st in self._bone_states.items() if -1.0 <= (ts - st.last_seen_at) <= bone_ttl_s
            }

        grace_s = max(0.0, float(getattr(c, "lost_grace_ms", 0.0)) / 1000.0)
        if aim_active and grace_s > 0.0 and eff_strength >= 0.85:
            grace_s = max(grace_s, 0.120 if eff_strength >= 0.95 else 0.100)
        hold_release_s = max(0.0, float(getattr(c, "hold_release_ms", 460.0)) / 1000.0)
        prefer_ids: set[int] = set(self._last_alias_track_ids)
        if self.last_track_id is not None:
            prefer_ids.add(self.last_track_id)
        if strict_lock and self._hold_lock is not None:
            prefer_ids |= self._hold_lock.all_ids()
        eligible, merged_aliases = self._eligible(candidates, prefer_ids=prefer_ids)
        if not eligible:
            if switch_target and aim_active:
                self._clear_strict_lock_state()
                return None
            if strict_lock and self._hold_lock is not None:
                dt_empty = ts - self._hold_lock.last_seen_at
                if hold_release_s <= 0.0 or (-1.0 <= dt_empty < hold_release_s):
                    return None
                self._hold_lock = None
            if (
                self.last_track_id is not None
                and self._last_seen_time is not None
                and (ts - self._last_seen_time) <= grace_s
            ):
                return None
            self._clear_selection(ts, aim_active)
            return None

        self._apply_visibility(eligible)
        if c.visibility_mode == "drop":
            if strict_lock and self._hold_lock is not None:
                locked_ids = self._hold_lock.all_ids()
                eligible = [
                    x for x in eligible
                    if x.visible or (x.track_id is not None and x.track_id in locked_ids)
                ]
            else:
                eligible = [x for x in eligible if x.visible]
            if not eligible:
                if strict_lock and self._hold_lock is not None:
                    if not self._hold_lock_expired(self._hold_lock, ts, hold_release_s):
                        return None
                    self._hold_lock = None
                if (
                    self.last_track_id is not None
                    and self._last_seen_time is not None
                    and (ts - self._last_seen_time) <= grace_s
                ):
                    return None
                self._clear_selection(ts, aim_active)
                return None

        bodies = [x for x in eligible if x.cls == c.player_class]
        heads = [x for x in eligible if x.cls == c.head_class]
        hideouts = [x for x in eligible if x.cls in c.hideout_class_ids]

        raw_bone = str(getattr(c, "bone_mode", "head_priority")).strip().lower()
        if raw_bone not in {"head_priority", "head_only", "upper_body"}:
            raw_bone = "head_priority"
        eff_bone = "upper_body" if c.disable_headshot or not c.prefer_head else raw_bone
        head_y_offset = float(getattr(c, "head_y_offset", 0.0))
        head_fb_offset = float(getattr(c, "head_fallback_y_offset", 0.38))

        aim_candidates: list[Candidate] = []
        used_heads: set[int] = set()
        alias_map: dict[int, set[int]] = {}
        body_box_map: dict[int, tuple[float, float, float, float]] = {}

        for body in bodies:
            attached_head: Optional[Candidate] = None
            if eff_bone != "upper_body" and heads:
                attached_head = synthesize_head_from_body(heads, body, c.head_class)

            hold_canon: Optional[int] = (
                self._hold_lock.canonical_id
                if (
                    strict_lock
                    and self._hold_lock is not None
                    and body.track_id is not None
                    and (
                        (body.track_id in self._hold_lock.all_ids())
                        or _same_entity_overlap(body.xyxy, self._hold_lock.anchor_xyxy)
                    )
                )
                else None
            )
            bone_key: Optional[int] = hold_canon if hold_canon is not None else body.track_id
            prev_bone: Optional[_BoneState] = None
            if eff_bone == "head_priority" and bone_key is not None:
                prev_bone = self._bone_states.get(bone_key)
                if prev_bone is None and body.track_id is not None and body.track_id != bone_key:
                    prev_bone = self._bone_states.get(body.track_id)
                if prev_bone is not None and (ts - prev_bone.last_seen_at) > 0.45:
                    prev_bone = None

            if attached_head is None and eff_bone != "upper_body" and body.track_id is not None:
                body_anc = self._head_anchors.get(body.track_id)
                if body_anc is None and hold_canon is not None:
                    body_anc = self._head_anchors.get(hold_canon)
            else:
                body_anc = None

            # Always claim an attached head so weak flickering heads held on body
            # never leak as separate standalone head candidates below.
            if attached_head is not None:
                used_heads.add(attached_head.index)

            if attached_head is not None and body.track_id is not None and eff_head_hold_ms > 0.0 and body.w > 0.0 and body.h > 0.0:
                prev = self._head_anchors.get(body.track_id)
                if prev is None and hold_canon is not None:
                    prev = self._head_anchors.get(hold_canon)
                bw_stab = min(body.w, prev.ref_bw * 1.15) if (prev is not None and prev.ref_bw > 0.0) else body.w
                bh_stab = min(body.h, prev.ref_bh * 1.15) if (prev is not None and prev.ref_bh > 0.0) else body.h
                rel_x = max(-0.35, min(0.35, (attached_head.x - body.x) / max(bw_stab, 1e-6)))
                rel_y = max(-0.55, min(0.0, (attached_head.y - body.y) / max(bh_stab, 1e-6)))
                rel_w = max(0.08, min(0.6, attached_head.w / max(bw_stab, 1e-6)))
                rel_h = max(0.08, min(0.5, attached_head.h / max(bh_stab, 1e-6)))
                if prev is not None:
                    a = 0.45
                    rel_x = prev.rel_x + a * (rel_x - prev.rel_x)
                    rel_y = prev.rel_y + a * (rel_y - prev.rel_y)
                    rel_w = prev.rel_w + a * (rel_w - prev.rel_w)
                    rel_h = prev.rel_h + a * (rel_h - prev.rel_h)
                    ref_bw = prev.ref_bw + 0.35 * (bw_stab - prev.ref_bw)
                    ref_bh = prev.ref_bh + 0.35 * (bh_stab - prev.ref_bh)
                else:
                    ref_bw = body.w
                    ref_bh = body.h
                # Only commit a fresh head anchor when not rejecting a 1-frame weak head on body.
                commit_anchor = (
                    eff_bone != "head_priority"
                    or prev_bone is None
                    or prev_bone.part == "head"
                    or attached_head.confidence >= 0.32
                    or (ts - prev_bone.last_head_det_at) <= 0.11
                )
                if commit_anchor:
                    new_anc = _HeadAnchor(rel_x, rel_y, rel_w, rel_h, ref_bw, ref_bh, ts)
                    self._head_anchors[body.track_id] = new_anc
                    if hold_canon is not None:
                        self._head_anchors[hold_canon] = new_anc

            # Comfort hysteresis for head_priority: prefer head reliably while suppressing
            # 1-frame weak-head snaps and rapid head <-> body ping-pong oscillation.
            body_rel_y = _clamp_rel_y(-c.body_y_offset)
            chosen_mode = "body"
            bone_state: Optional[_BoneState] = None
            if eff_bone == "head_priority":
                if prev_bone is None:
                    head_streak = 1 if attached_head is not None else 0
                    last_head_det = ts if attached_head is not None else -1e9
                    if attached_head is not None and attached_head.confidence >= 0.28:
                        chosen_mode = "head_det"
                    elif body_anc is not None:
                        chosen_mode = "head_anc"
                    else:
                        chosen_mode = "body"
                    init_rel = (
                        _clamp_rel_y((attached_head.y + head_y_offset * attached_head.h - body.y) / max(body.h, 1.0))
                        if chosen_mode == "head_det"
                        else body_rel_y
                    )
                    bone_state = _BoneState(
                        part="head" if chosen_mode.startswith("head") else "body",
                        head_streak=head_streak,
                        last_head_det_at=last_head_det,
                        last_switch_at=-1e9,
                        last_seen_at=ts,
                        last_rel_y=init_rel,
                    )
                else:
                    bone_state = prev_bone
                    if attached_head is not None:
                        bone_state.head_streak = (
                            bone_state.head_streak + 1
                            if (ts - bone_state.last_head_det_at) <= 0.11
                            else 1
                        )
                        bone_state.last_head_det_at = ts
                    elif (ts - bone_state.last_head_det_at) > 0.11:
                        bone_state.head_streak = 0

                    if bone_state.part == "head":
                        if attached_head is not None:
                            chosen_mode = "head_det"
                        elif body_anc is not None:
                            chosen_mode = "head_anc"
                        else:
                            chosen_mode = "body"
                            bone_state.part = "body"
                            bone_state.last_switch_at = ts
                            from_rel = _clamp_rel_y(bone_state.last_rel_y)
                            if abs(body_rel_y - from_rel) * max(body.h, 1.0) > 6.0:
                                bone_state.blend_from_rel_y = from_rel
                                bone_state.blend_start_at = ts
                                bone_state.blend_dur_s = 0.110
                            else:
                                bone_state.blend_dur_s = 0.0
                    else:
                        in_cooldown = (ts - bone_state.last_switch_at) < 0.220
                        promote = False
                        if attached_head is not None:
                            if not in_cooldown:
                                promote = (
                                    attached_head.confidence >= 0.34
                                    or (bone_state.head_streak >= 2 and attached_head.confidence >= 0.16)
                                )
                            else:
                                promote = (
                                    bone_state.head_streak >= 2 and attached_head.confidence >= 0.42
                                )
                        if promote and attached_head is not None:
                            chosen_mode = "head_det"
                            bone_state.part = "head"
                            bone_state.last_switch_at = ts
                            target_rel = _clamp_rel_y(
                                (attached_head.y + head_y_offset * attached_head.h - body.y) / max(body.h, 1.0)
                            )
                            from_rel = _clamp_rel_y(bone_state.last_rel_y)
                            if abs(target_rel - from_rel) * max(body.h, 1.0) > 6.0:
                                bone_state.blend_from_rel_y = from_rel
                                bone_state.blend_start_at = ts
                                bone_state.blend_dur_s = 0.075
                            else:
                                bone_state.blend_dur_s = 0.0
                        else:
                            chosen_mode = "body"
                    bone_state.last_seen_at = ts
                if bone_key is not None and bone_state is not None:
                    self._bone_states[bone_key] = bone_state
                    if body.track_id is not None and body.track_id != bone_key:
                        self._bone_states[body.track_id] = bone_state
            elif attached_head is not None:
                chosen_mode = "head_det"
            elif body_anc is not None:
                chosen_mode = "head_anc"
            elif eff_bone == "head_only":
                chosen_mode = "head_only"
            else:
                chosen_mode = "body"

            if chosen_mode == "head_det" and attached_head is not None:
                tid = body.track_id if body.track_id is not None else attached_head.track_id
                hits = max(body.hits, attached_head.hits)
                raw_aim_y = attached_head.y + head_y_offset * attached_head.h
                if bone_state is not None and body.h > 0.0:
                    target_rel = _clamp_rel_y((raw_aim_y - body.y) / max(body.h, 1.0))
                    aim_y = body.y + _eval_bone_blend(bone_state, ts, target_rel) * body.h
                    bone_state.last_aim_y = aim_y
                else:
                    aim_y = raw_aim_y
                cand_obj = Candidate(
                    index=attached_head.index,
                    x=attached_head.x,
                    y=aim_y,
                    w=attached_head.w,
                    h=attached_head.h,
                    cls=attached_head.cls,
                    confidence=attached_head.confidence,
                    track_id=tid,
                    xyxy=attached_head.xyxy,
                    visible=body.visible,
                    occluded_by=body.occluded_by,
                    hits=hits,
                    aim_part="head",
                    box_x=attached_head.x,
                    box_y=attached_head.y,
                )
                als = {t for t in (body.track_id, attached_head.track_id) if t is not None}
                als |= merged_aliases.get(body.index, set())
                als |= merged_aliases.get(attached_head.index, set())
                alias_map[id(cand_obj)] = als
                body_box_map[id(cand_obj)] = body.xyxy
                aim_candidates.append(cand_obj)
            elif chosen_mode == "head_anc" and body_anc is not None:
                anc = body_anc
                bw_stab = min(body.w, anc.ref_bw * 1.12) if anc.ref_bw > 0.0 else body.w
                bh_stab = min(body.h, anc.ref_bh * 1.12) if anc.ref_bh > 0.0 else body.h
                hx = body.x + anc.rel_x * bw_stab
                hy = body.y + anc.rel_y * bh_stab
                hw = bw_stab * anc.rel_w
                hh = bh_stab * anc.rel_h
                raw_aim_y = hy + head_y_offset * hh
                if bone_state is not None and body.h > 0.0:
                    target_rel = _clamp_rel_y((raw_aim_y - body.y) / max(body.h, 1.0))
                    aim_y = body.y + _eval_bone_blend(bone_state, ts, target_rel) * body.h
                    bone_state.last_aim_y = aim_y
                else:
                    aim_y = raw_aim_y
                cand_obj = Candidate(
                    index=body.index,
                    x=hx,
                    y=aim_y,
                    w=hw,
                    h=hh,
                    cls=c.head_class,
                    confidence=body.confidence,
                    track_id=body.track_id,
                    xyxy=(hx - hw * 0.5, hy - hh * 0.5, hx + hw * 0.5, hy + hh * 0.5),
                    visible=body.visible,
                    occluded_by=body.occluded_by,
                    hits=body.hits,
                    aim_part="head",
                    box_x=hx,
                    box_y=hy,
                )
                als = ({body.track_id} if body.track_id is not None else set()) | merged_aliases.get(body.index, set())
                if als:
                    alias_map[id(cand_obj)] = als
                body_box_map[id(cand_obj)] = body.xyxy
                aim_candidates.append(cand_obj)
            elif chosen_mode == "head_only":
                aim_y = body.y - head_fb_offset * body.h
                est_h = max(8.0, body.h * 0.22)
                est_w = min(max(8.0, body.w * 0.42), est_h * 1.15)
                cand_obj = Candidate(
                    index=body.index,
                    x=body.x,
                    y=aim_y,
                    w=est_w,
                    h=est_h,
                    cls=c.head_class,
                    confidence=body.confidence,
                    track_id=body.track_id,
                    xyxy=(body.x - est_w * 0.5, aim_y - est_h * 0.5, body.x + est_w * 0.5, aim_y + est_h * 0.5),
                    visible=body.visible,
                    occluded_by=body.occluded_by,
                    hits=body.hits,
                    aim_part="head",
                    box_x=body.x,
                    box_y=aim_y,
                )
                als = ({body.track_id} if body.track_id is not None else set()) | merged_aliases.get(body.index, set())
                if als:
                    alias_map[id(cand_obj)] = als
                body_box_map[id(cand_obj)] = body.xyxy
                aim_candidates.append(cand_obj)
            else:
                if bone_state is not None and body.h > 0.0:
                    aim_y = body.y + _eval_bone_blend(bone_state, ts, body_rel_y) * body.h
                    bone_state.last_aim_y = aim_y
                else:
                    aim_y = body.y - c.body_y_offset * body.h
                cand_obj = Candidate(
                    index=body.index,
                    x=body.x,
                    y=aim_y,
                    w=body.w,
                    h=body.h,
                    cls=body.cls,
                    confidence=body.confidence,
                    track_id=body.track_id,
                    xyxy=body.xyxy,
                    visible=body.visible,
                    occluded_by=body.occluded_by,
                    hits=body.hits,
                    aim_part="body",
                    box_x=body.x,
                    box_y=body.y,
                )
                als = ({body.track_id} if body.track_id is not None else set()) | merged_aliases.get(body.index, set())
                if als:
                    alias_map[id(cand_obj)] = als
                body_box_map[id(cand_obj)] = body.xyxy
                aim_candidates.append(cand_obj)

        if eff_bone != "upper_body":
            for head in heads:
                if head.index not in used_heads and not _head_belongs_to_any_body(head, bodies):
                    aim_y = head.y + head_y_offset * head.h
                    cand_h = Candidate(
                        index=head.index,
                        x=head.x,
                        y=aim_y,
                        w=head.w,
                        h=head.h,
                        cls=head.cls,
                        confidence=head.confidence,
                        track_id=head.track_id,
                        xyxy=head.xyxy,
                        visible=head.visible,
                        occluded_by=head.occluded_by,
                        hits=head.hits,
                        aim_part="head",
                        box_x=head.x,
                        box_y=head.y,
                    )
                    als_h = ({head.track_id} if head.track_id is not None else set()) | merged_aliases.get(head.index, set())
                    if als_h:
                        alias_map[id(cand_h)] = als_h
                    aim_candidates.append(cand_h)

        for h in hideouts:
            aim_y = h.y - c.body_y_offset * h.h
            aim_candidates.append(
                Candidate(
                    index=h.index,
                    x=h.x,
                    y=aim_y,
                    w=h.w,
                    h=h.h,
                    cls=h.cls,
                    confidence=h.confidence,
                    track_id=h.track_id,
                    xyxy=h.xyxy,
                    visible=h.visible,
                    occluded_by=h.occluded_by,
                    hits=h.hits,
                    aim_part="hideout",
                    box_x=h.x,
                    box_y=h.y,
                )
            )

        if c.tracker_required:
            confirmed = [cand for cand in aim_candidates if cand.track_id is not None and cand.hits >= 2]
            if strict_lock and self._hold_lock is not None:
                locked_ids = self._hold_lock.all_ids()
                confirmed = [
                    cand for cand in aim_candidates
                    if (cand.track_id is not None and cand.hits >= 2)
                    or (cand.track_id is not None and cand.track_id in locked_ids)
                ]
            if not confirmed:
                if strict_lock and self._hold_lock is not None:
                    if not self._hold_lock_expired(self._hold_lock, ts, hold_release_s):
                        return None
                    self._hold_lock = None
                if (
                    self.last_track_id is not None
                    and self._last_seen_time is not None
                    and (ts - self._last_seen_time) <= grace_s
                ):
                    return None
                self._clear_selection(ts, aim_active)
                return None
            aim_candidates = confirmed

        if not aim_candidates:
            if switch_target and aim_active:
                self._clear_strict_lock_state()
                return None
            if strict_lock and self._hold_lock is not None:
                dt_empty = ts - self._hold_lock.last_seen_at
                if hold_release_s <= 0.0 or (-1.0 <= dt_empty < hold_release_s):
                    return None
                self._hold_lock = None
            if (
                self.last_track_id is not None
                and self._last_seen_time is not None
                and (ts - self._last_seen_time) <= grace_s
            ):
                return None
            self._clear_selection(ts, aim_active)
            return None

        eff_lock = "hard" if c.lock_target else str(getattr(c, "target_lock_mode", "sticky")).strip().lower()
        if eff_lock not in {"sticky", "hard", "nearest"}:
            eff_lock = "sticky"
        if eff_strength >= 0.95 and aim_active and eff_lock == "sticky":
            eff_lock = "hard"

        def _aliases_for(cand: Candidate) -> set[int]:
            als = set(alias_map.get(id(cand), ()))
            if cand.track_id is not None:
                als.add(cand.track_id)
            return als

        def score(cand: Candidate) -> float:
            dist = self._screen_distance(cand)
            conf_bonus = (cand.confidence - 0.5) * 0.04
            sticky_bonus = 0.0
            cand_als = _aliases_for(cand)
            same_track = (
                (self.last_track_id is not None and cand.track_id == self.last_track_id)
                or bool(self._last_alias_track_ids and (cand_als & self._last_alias_track_ids))
            )
            if same_track:
                sticky_bonus = 0.03 if eff_lock == "nearest" else 0.06
            elif cand.index == self.last_index and cand.track_id is None:
                sticky_bonus = 0.01
            confirm_bonus = 0.015 if cand.hits >= 2 else 0.0
            head_pref_bonus = (
                0.025
                if eff_bone == "head_priority" and cand.aim_part == "head" and (cand.hits >= 2 or cand.confidence >= 0.35)
                else 0.0
            )
            occlusion_penalty = 0.0
            if c.visibility_mode == "soft" and not cand.visible:
                occlusion_penalty = 0.08
            return dist - conf_bonus - sticky_bonus - confirm_bonus - head_pref_bonus + occlusion_penalty

        prev: Optional[Candidate] = None
        if switch_target and aim_active:
            cur_cand: Optional[Candidate] = None
            if strict_lock and self._hold_lock is not None:
                cur_cand = self._match_strict_hold(
                    self._hold_lock, aim_candidates, body_box_map, alias_map, ts, cam_shift_px=cam_shift_px
                )
            if cur_cand is None and self.last_track_id is not None:
                cur_cand = next((cand for cand in aim_candidates if cand.track_id == self.last_track_id), None)
            if cur_cand is None and self._last_alias_track_ids:
                cur_cand = next((cand for cand in aim_candidates if _aliases_for(cand) & self._last_alias_track_ids), None)
            if cur_cand is None and self._last_target_box is not None:
                best_box_match: Optional[Candidate] = None
                best_iou = 0.25
                for cand in aim_candidates:
                    iou = _box_iou(body_box_map.get(id(cand), cand.xyxy), self._last_target_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_box_match = cand
                cur_cand = best_box_match

            if cur_cand is not None:
                cur_ids = _aliases_for(cur_cand)
                if strict_lock and self._hold_lock is not None:
                    cur_ids |= self._hold_lock.all_ids()
                cur_box: Optional[tuple[float, float, float, float]] = body_box_map.get(id(cur_cand), cur_cand.xyxy)
            else:
                cur_ids = set(self._last_alias_track_ids)
                if self.last_track_id is not None:
                    cur_ids.add(self.last_track_id)
                if self._hold_lock is not None:
                    cur_ids |= self._hold_lock.all_ids()
                cur_box = (
                    self._hold_lock.anchor_xyxy
                    if (self._hold_lock is not None)
                    else self._last_target_box
                )

            has_current = bool(cur_ids or cur_box is not None)
            if has_current:
                self._record_switch_visit(cur_ids, cur_box, ts)

            def _is_visited(cand: Candidate) -> bool:
                c_als = _aliases_for(cand)
                c_box = body_box_map.get(id(cand), cand.xyxy)
                return any(
                    self._matches_target_signature(c_als, c_box, v_ids, v_box)
                    for v_ids, v_box, _ in self._switch_visited
                )

            def _is_current(cand: Candidate) -> bool:
                if not has_current:
                    return False
                return self._matches_target_signature(
                    _aliases_for(cand),
                    body_box_map.get(id(cand), cand.xyxy),
                    cur_ids,
                    cur_box,
                )

            switch_pool = [cand for cand in aim_candidates if not _is_visited(cand)]
            if switch_pool:
                chosen = min(switch_pool, key=score)
            else:
                wrap_pool = [cand for cand in aim_candidates if not _is_current(cand)]
                if wrap_pool:
                    chosen_wrap: Optional[Candidate] = None
                    for v_ids, v_box, _ in self._switch_visited:
                        matches = [
                            cand for cand in wrap_pool
                            if self._matches_target_signature(
                                _aliases_for(cand),
                                body_box_map.get(id(cand), cand.xyxy),
                                v_ids,
                                v_box,
                            )
                        ]
                        if matches:
                            chosen_wrap = min(matches, key=score)
                            break
                    chosen = chosen_wrap if chosen_wrap is not None else min(wrap_pool, key=score)
                    self._switch_visited.clear()
                    if has_current:
                        self._record_switch_visit(cur_ids, cur_box, ts)
                else:
                    chosen = cur_cand if cur_cand is not None else min(aim_candidates, key=score)
                    self._switch_visited.clear()

            self._clear_strict_lock_state(clear_switch_history=False)
            if strict_lock:
                chosen_als = _aliases_for(chosen)
                self._start_hold_lock(
                    chosen, chosen_als, aim_candidates, body_box_map, alias_map, ts
                )
                chosen.lock_id = self._hold_lock.canonical_id
        elif strict_lock:
            if self._hold_lock is not None:
                chosen = self._match_strict_hold(
                    self._hold_lock, aim_candidates, body_box_map, alias_map, ts, cam_shift_px=cam_shift_px
                )
                if chosen is None:
                    lock = self._hold_lock
                    if self._hold_lock_expired(lock, ts, hold_release_s):
                        dt_since_seen = ts - lock.last_seen_at
                        pool = aim_candidates
                        if hold_release_s > 0.0 and 0.0 <= dt_since_seen < hold_release_s:
                            # Early solo-target expiry: enforce switch delay & radius to stop edge-to-edge whipping
                            # while allowing unrestricted acquisition once the full hold_release_ms window passes.
                            switch_delay_s = max(0.0, float(getattr(c, "switch_delay_ms", 0.0)) / 1000.0)
                            if switch_delay_s > 0.0 and dt_since_seen < switch_delay_s:
                                return None
                            switch_radius = float(getattr(c, "switch_max_radius", 0.0))
                            if 0.0 < switch_radius < 1.0:
                                pool = [cand for cand in aim_candidates if self._screen_distance(cand) <= switch_radius]
                                if not pool:
                                    return None
                        self._clear_strict_lock_state()
                        chosen = min(pool, key=score)
                        chosen_als = _aliases_for(chosen)
                        self._start_hold_lock(
                            chosen, chosen_als, aim_candidates, body_box_map, alias_map, ts
                        )
                        chosen.lock_id = self._hold_lock.canonical_id
                        prev = chosen
                    else:
                        # Keep tracking already-known bystanders across missing-target frames so they
                        # cannot drift into the last lock zone and hijack it, without blacklisting
                        # brand-new enemies appearing elsewhere or the locked target itself.
                        own_ids = lock.all_ids()
                        updated_fb: list[tuple[float, float, float, float]] = []
                        for cand in aim_candidates:
                            als = _aliases_for(cand)
                            if als & own_ids:
                                continue
                            cbox = body_box_map.get(id(cand), cand.xyxy)
                            ccx = 0.5 * (cbox[0] + cbox[2])
                            ccy = 0.5 * (cbox[1] + cbox[3])
                            cw = max(1.0, cbox[2] - cbox[0])
                            ch = max(1.0, cbox[3] - cbox[1])
                            is_known_tid = bool(als & lock.forbidden_track_ids)
                            d_anchor = math.hypot(ccx - lock.anchor_cx, ccy - lock.anchor_cy)
                            d_other = (
                                min(math.hypot(ccx - fx, ccy - fy) for fx, fy, _, _ in lock.forbidden_boxes)
                                if lock.forbidden_boxes
                                else float("inf")
                            )
                            bystander_gate = max(48.0, max(cw, ch) * 1.15, max(0.0, ts - lock.last_seen_at) * 420.0)
                            if is_known_tid or (lock.forbidden_boxes and d_other <= bystander_gate and d_other < d_anchor * 0.85):
                                updated_fb.append((ccx, ccy, cw, ch))
                                if not _same_entity_overlap(cbox, lock.anchor_xyxy):
                                    for tid in als:
                                        if tid != lock.canonical_id and tid != lock.track_id:
                                            lock.forbidden_track_ids.add(tid)
                        if updated_fb:
                            lock.forbidden_boxes = updated_fb[:16]
                        return None
                else:
                    prev = chosen
                    chosen_als = _aliases_for(chosen)
                    self._update_hold_lock(
                        self._hold_lock, chosen, chosen_als, aim_candidates, body_box_map, alias_map, ts
                    )
                    chosen.lock_id = self._hold_lock.canonical_id
            else:
                if self.last_track_id is not None:
                    prev = next((cand for cand in aim_candidates if cand.track_id == self.last_track_id), None)
                if prev is None and self._last_alias_track_ids:
                    prev = next((cand for cand in aim_candidates if _aliases_for(cand) & self._last_alias_track_ids), None)
                chosen = prev if prev is not None else min(aim_candidates, key=score)
                chosen_als = _aliases_for(chosen)
                self._start_hold_lock(
                    chosen, chosen_als, aim_candidates, body_box_map, alias_map, ts
                )
                chosen.lock_id = self._hold_lock.canonical_id
        else:
            if self.last_track_id is not None:
                prev = next((cand for cand in aim_candidates if cand.track_id == self.last_track_id), None)
            if prev is None and self._last_alias_track_ids:
                prev = next((cand for cand in aim_candidates if _aliases_for(cand) & self._last_alias_track_ids), None)

            if prev is not None:
                if eff_lock == "hard" and aim_active:
                    chosen = prev
                else:
                    best = min(aim_candidates, key=score)
                    if best is prev or (best.track_id is not None and best.track_id == prev.track_id):
                        chosen = prev
                    elif eff_lock == "nearest":
                        chosen = prev if self._screen_distance(prev) <= self._screen_distance(best) + 0.025 else best
                    else:
                        # Sticky mode: stay locked unless the player deliberately pulled
                        # the crosshair close onto another enemy.
                        prev_dist = self._screen_distance(prev)
                        best_dist = self._screen_distance(best)
                        pull_thresh = 0.055 if eff_strength >= 0.85 else 0.085
                        gap_thresh = 0.22 if eff_strength >= 0.85 else 0.14
                        hold_radius = 0.26 if eff_strength >= 0.85 else 0.18
                        deliberate_pull = best_dist < pull_thresh and prev_dist > best_dist + gap_thresh
                        if not deliberate_pull and (prev_dist <= best_dist + gap_thresh or prev_dist < hold_radius):
                            chosen = prev
                        else:
                            chosen = best
            else:
                # Previously tracked target disappeared (brief drop or killed).
                if (
                    aim_active
                    and self.last_track_id is not None
                    and eff_lock in {"hard", "sticky"}
                    and self._last_seen_time is not None
                    and (ts - self._last_seen_time) <= grace_s
                ):
                    # Hold briefly so 1-2 frame detector dropouts don't snap to a distant player.
                    return None

                if self.last_track_id is not None:
                    self._clear_selection(ts, aim_active)

                switch_delay_s = max(0.0, float(getattr(c, "switch_delay_ms", 0.0)) / 1000.0)
                if aim_active and self._post_kill_hold and self._lost_at is not None and switch_delay_s > 0.0:
                    if (ts - self._lost_at) < switch_delay_s:
                        return None

                pool = aim_candidates
                switch_radius = float(getattr(c, "switch_max_radius", 0.0))
                if aim_active and self._post_kill_hold and 0.0 < switch_radius < 1.0:
                    pool = [cand for cand in aim_candidates if self._screen_distance(cand) <= switch_radius]
                    if not pool:
                        return None

                chosen = min(pool, key=score)

        self._last_seen_time = ts
        chosen_als = _aliases_for(chosen)
        if chosen is prev or (chosen.track_id == self.last_track_id and chosen.track_id is not None):
            self.sticky_hits += 1
            self._last_alias_track_ids = self._last_alias_track_ids | chosen_als if chosen is prev else chosen_als
        else:
            self.sticky_hits = 1
            self._last_alias_track_ids = chosen_als
        self.last_track_id = chosen.track_id
        self.last_index = chosen.index
        self._last_target_box = body_box_map.get(id(chosen), chosen.xyxy)
        if aim_active:
            self._had_active_lock = True
            self._lost_at = None
            self._post_kill_hold = False
        return chosen
