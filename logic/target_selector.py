"""Candidate filtering, visibility estimation and target selection.

Pure NumPy/std-lib logic shared by the live pipeline and offline tests.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass
class _HeadAnchor:
    rel_x: float
    rel_y: float
    rel_w: float
    rel_h: float
    ref_bw: float
    ref_bh: float
    last_time: float


def active_class_ids(cfg: object) -> tuple[int, ...]:
    ids = {0}
    if getattr(cfg, "hideout_targets", False):
        ids.update((5, 6))
    if not getattr(cfg, "disable_headshot", False):
        ids.add(1)
    return tuple(sorted(ids))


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
        self.sticky_hits = 0
        self._head_anchors: dict[int, _HeadAnchor] = {}
        self._last_seen_time: Optional[float] = None
        self._lost_at: Optional[float] = None
        self._had_active_lock: bool = False
        self._post_kill_hold: bool = False

    def update_config(self, config: SelectorConfig) -> None:
        self.config = config

    def reset(self) -> None:
        self.last_track_id = None
        self.last_index = None
        self.sticky_hits = 0
        self._head_anchors.clear()
        self._last_seen_time = None
        self._lost_at = None
        self._had_active_lock = False
        self._post_kill_hold = False

    def _clear_selection(self, ts: Optional[float], aim_active: bool) -> None:
        if aim_active and self._had_active_lock and self._lost_at is None:
            self._lost_at = self._last_seen_time if self._last_seen_time is not None else ts
            self._post_kill_hold = True
        self.last_track_id = None
        self.last_index = None
        self.sticky_hits = 0
        self._had_active_lock = False

    # -------------------------------------------------------------- filtering
    @staticmethod
    def _suppress_duplicates(candidates: list[Candidate], head_class: int) -> list[Candidate]:
        """Drop duplicate overlapping detections of the same class."""
        if len(candidates) <= 1:
            return candidates
        ordered = sorted(candidates, key=lambda c: c.confidence, reverse=True)
        kept: list[Candidate] = []
        for cand in ordered:
            thresh = 0.55 if cand.cls == head_class else 0.65
            dup = False
            for prev in kept:
                if prev.cls == cand.cls and _box_iou(prev.xyxy, cand.xyxy) >= thresh:
                    dup = True
                    break
            if not dup:
                kept.append(cand)
        return kept

    def _eligible(self, candidates: Sequence[Candidate]) -> list[Candidate]:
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
        return self._suppress_duplicates(out, c.head_class)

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
    ) -> Optional[Candidate]:
        """Return the chosen candidate or ``None``."""

        c = self.config
        ts = time.monotonic() if now is None else float(now)
        if not aim_active:
            self._lost_at = None
            self._had_active_lock = False
            self._post_kill_hold = False

        # Prune expired head anchors.
        if self._head_anchors and c.head_hold_ms > 0.0:
            max_age_s = c.head_hold_ms / 1000.0
            self._head_anchors = {
                tid: anc for tid, anc in self._head_anchors.items() if ts - anc.last_time <= max_age_s
            }
        else:
            self._head_anchors.clear()

        grace_s = max(0.0, float(getattr(c, "lost_grace_ms", 0.0)) / 1000.0)
        eligible = self._eligible(candidates)
        if not eligible:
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
            eligible = [x for x in eligible if x.visible]
            if not eligible:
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

        for body in bodies:
            attached_head: Optional[Candidate] = None
            if eff_bone != "upper_body" and heads:
                attached_head = synthesize_head_from_body(heads, body, c.head_class)

            if attached_head is not None:
                used_heads.add(attached_head.index)
                tid = body.track_id if body.track_id is not None else attached_head.track_id
                hits = max(body.hits, attached_head.hits)
                if body.track_id is not None and c.head_hold_ms > 0.0 and body.w > 0.0 and body.h > 0.0:
                    prev = self._head_anchors.get(body.track_id)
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
                    self._head_anchors[body.track_id] = _HeadAnchor(
                        rel_x, rel_y, rel_w, rel_h, ref_bw, ref_bh, ts
                    )

                aim_y = attached_head.y + head_y_offset * attached_head.h
                aim_candidates.append(
                    Candidate(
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
                )
            elif (
                eff_bone != "upper_body"
                and body.track_id is not None
                and body.track_id in self._head_anchors
            ):
                anc = self._head_anchors[body.track_id]
                bw_stab = min(body.w, anc.ref_bw * 1.12) if anc.ref_bw > 0.0 else body.w
                bh_stab = min(body.h, anc.ref_bh * 1.12) if anc.ref_bh > 0.0 else body.h
                hx = body.x + anc.rel_x * bw_stab
                hy = body.y + anc.rel_y * bh_stab
                hw = bw_stab * anc.rel_w
                hh = bh_stab * anc.rel_h
                aim_y = hy + head_y_offset * hh
                aim_candidates.append(
                    Candidate(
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
                )
            elif eff_bone == "head_only":
                aim_y = body.y - head_fb_offset * body.h
                est_h = max(8.0, body.h * 0.22)
                est_w = min(max(8.0, body.w * 0.42), est_h * 1.15)
                aim_candidates.append(
                    Candidate(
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
                )
            else:
                aim_y = body.y - c.body_y_offset * body.h
                aim_candidates.append(
                    Candidate(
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
                )

        if eff_bone != "upper_body":
            for head in heads:
                if head.index not in used_heads and not _head_belongs_to_any_body(head, bodies):
                    aim_y = head.y + head_y_offset * head.h
                    aim_candidates.append(
                        Candidate(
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
                    )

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
            if not confirmed:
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

        def score(cand: Candidate) -> float:
            dist = self._screen_distance(cand)
            conf_bonus = (cand.confidence - 0.5) * 0.04
            sticky_bonus = 0.0
            if self.last_track_id is not None and cand.track_id == self.last_track_id:
                sticky_bonus = 0.03 if eff_lock == "nearest" else 0.06
            elif cand.index == self.last_index and cand.track_id is None:
                sticky_bonus = 0.01
            confirm_bonus = 0.015 if cand.hits >= 2 else 0.0
            occlusion_penalty = 0.0
            if c.visibility_mode == "soft" and not cand.visible:
                occlusion_penalty = 0.08
            return dist - conf_bonus - sticky_bonus - confirm_bonus + occlusion_penalty

        prev: Optional[Candidate] = None
        if self.last_track_id is not None:
            prev = next((cand for cand in aim_candidates if cand.track_id == self.last_track_id), None)

        if prev is not None:
            if eff_lock == "hard" and aim_active:
                chosen = prev
            else:
                best = min(aim_candidates, key=score)
                if best.track_id == prev.track_id:
                    chosen = prev
                elif eff_lock == "nearest":
                    chosen = prev if self._screen_distance(prev) <= self._screen_distance(best) + 0.025 else best
                else:
                    # Sticky mode: stay locked unless the player deliberately pulled
                    # the crosshair close onto another enemy.
                    prev_dist = self._screen_distance(prev)
                    best_dist = self._screen_distance(best)
                    deliberate_pull = best_dist < 0.085 and prev_dist > best_dist + 0.14
                    if not deliberate_pull and (prev_dist <= best_dist + 0.14 or prev_dist < 0.18):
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
        if chosen.track_id == self.last_track_id and chosen.track_id is not None:
            self.sticky_hits += 1
        else:
            self.sticky_hits = 1
        self.last_track_id = chosen.track_id
        self.last_index = chosen.index
        if aim_active:
            self._had_active_lock = True
            self._lost_at = None
            self._post_kill_hold = False
        return chosen
