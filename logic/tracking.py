"""Lightweight, dependency-free multi-object tracker used by the runtime.

Uses constant-velocity predicted boxes + IoU + normalized centre-distance
fallback so small head boxes and fast strafes (OW2) retain continuous track IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0][None, :], b[:, 1][None, :], b[:, 2][None, :], b[:, 3][None, :]
    ix1, iy1 = np.maximum(ax1, bx1), np.maximum(ay1, by1)
    ix2, iy2 = np.minimum(ax2, bx2), np.minimum(ay2, by2)
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(ax2 - ax1, 0, None) * np.clip(ay2 - ay1, 0, None)
    area_b = np.clip(bx2 - bx1, 0, None) * np.clip(by2 - by1, 0, None)
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


@dataclass
class Track:
    track_id: int
    xyxy: np.ndarray  # last observed box
    cls: int
    confidence: float
    last_time: float
    vx_px: float = 0.0
    vy_px: float = 0.0
    age: int = 1
    missed: int = 0
    hits: int = 1
    predicted_xyxy: Optional[np.ndarray] = None


class SimpleTracker:
    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_age_ms: float = 150.0,
        center_gate: float = 0.85,
        velocity_smoothing: float = 0.45,
        min_gate_px: float = 28.0,
    ):
        self.iou_threshold = iou_threshold
        self.max_age_ms = max_age_ms
        self.center_gate = center_gate
        self.velocity_smoothing = velocity_smoothing
        self.min_gate_px = min_gate_px
        self.tracks: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def _predict(self, track: Track, now: float) -> np.ndarray:
        dt = max(0.0, min(0.10, now - track.last_time))
        if dt <= 0.0 or (track.vx_px == 0.0 and track.vy_px == 0.0):
            track.predicted_xyxy = track.xyxy
            return track.xyxy
        w = max(1.0, float(track.xyxy[2] - track.xyxy[0]))
        h = max(1.0, float(track.xyxy[3] - track.xyxy[1]))
        max_shift = max(self.min_gate_px, max(w, h) * 1.25)
        dx = max(-max_shift, min(max_shift, track.vx_px * dt))
        dy = max(-max_shift, min(max_shift, track.vy_px * dt))
        pred = np.array(
            [track.xyxy[0] + dx, track.xyxy[1] + dy, track.xyxy[2] + dx, track.xyxy[3] + dy],
            dtype=np.float32,
        )
        track.predicted_xyxy = pred
        return pred

    def update(
        self,
        boxes_xyxy: np.ndarray,
        classes: Sequence[int],
        confidences: Sequence[float],
        now: float,
        indices: Optional[Sequence[int]] = None,
        cam_shift_px: tuple[float, float] = (0.0, 0.0),
    ) -> list[Optional[int]]:
        """Associate detections with tracks; returns track id per input box."""

        boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        n = len(boxes)
        result: list[Optional[int]] = [None] * n
        self.last_hits: list[int] = [1] * n
        if n == 0:
            self._expire(now)
            return result

        self._expire(now)
        active = list(self.tracks)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        cam_sx = float(cam_shift_px[0]) if cam_shift_px else 0.0
        cam_sy = float(cam_shift_px[1]) if cam_shift_px else 0.0
        shift_mag = float(np.hypot(cam_sx, cam_sy))
        if shift_mag >= 4.0:
            # Camera turned right/down (+sx, +sy) -> world targets shift (-sx, -sy) on screen.
            ray_ux = -cam_sx / shift_mag
            ray_uy = -cam_sy / shift_mag
        else:
            ray_ux = 0.0
            ray_uy = 0.0

        cam_comp_tracks: set[int] = set()
        if active:
            pred_boxes = np.stack([self._predict(t, now) for t in active]).astype(np.float32)
            iou = _iou_matrix(boxes, pred_boxes)

            centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
            t_centres = np.stack(
                [(pred_boxes[:, 0] + pred_boxes[:, 2]) / 2, (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2],
                axis=1,
            )
            dist = np.linalg.norm(centres[:, None, :] - t_centres[None, :, :], axis=2)

            det_areas = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
            trk_areas = np.maximum(1.0, (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1]))
            diag = np.maximum(
                self.min_gate_px,
                np.maximum(pred_boxes[:, 2] - pred_boxes[:, 0], pred_boxes[:, 3] - pred_boxes[:, 1]),
            )
            gate = dist / diag[None, :]
            area_ratio = det_areas[:, None] / trk_areas[None, :]

            pairs: list[tuple[float, int, int]] = []
            for ti, track in enumerate(active):
                d_ti = float(diag[ti])
                for di in range(n):
                    if int(classes[di]) != track.cls:
                        continue
                    ratio = float(area_ratio[di, ti])
                    if ratio < 0.35 or ratio > 2.8:
                        continue
                    g = float(gate[di, ti])
                    ov = float(iou[di, ti])
                    dx_screen = float(centres[di, 0] - t_centres[ti, 0])
                    dy_screen = float(centres[di, 1] - t_centres[ti, 1])
                    along = (dx_screen * ray_ux + dy_screen * ray_uy) if shift_mag >= 4.0 else 0.0
                    perp = (
                        float(np.hypot(dx_screen - along * ray_ux, dy_screen - along * ray_uy))
                        if shift_mag >= 4.0
                        else 0.0
                    )

                    if g <= self.center_gate:
                        if ov >= self.iou_threshold:
                            score = ov + (1.0 - min(g, 1.0)) * 0.25
                            pairs.append((score, di, ti))
                            continue
                        elif 0.45 <= ratio <= 2.2:
                            if shift_mag >= 12.0 and along < -max(14.0, shift_mag * 0.55):
                                # Displacement runs opposite to a large expected screen shift from camera rotation:
                                # keep only as last-resort fallback below valid forward camera-shift matches.
                                pairs.append((0.005, di, ti))
                                continue
                            score = (1.0 - g / max(self.center_gate, 1e-6)) * (self.iou_threshold * 0.9)
                            if score > 0.0:
                                pairs.append((score, di, ti))
                                continue

                    if shift_mag >= 4.0 and 0.40 <= ratio <= 2.5:
                        max_along = max(d_ti * self.center_gate, min(260.0, shift_mag * 2.1 + 28.0))
                        max_err = max(self.min_gate_px * 1.4, d_ti * 1.0, shift_mag * 0.90)
                        max_perp = max(self.min_gate_px, d_ti * 0.85)
                        if 0.0 < along <= max_along and abs(along - shift_mag) <= max_err and perp <= max_perp:
                            # Prefer actual shift proximity while keeping score below direct overlaps.
                            norm_err = (abs(along - shift_mag) + 1.5 * perp) / max(max_along, 1.0)
                            score = max(0.02, (1.0 - min(norm_err, 0.95)) * (self.iou_threshold * 0.75))
                            pairs.append((score, di, ti))

            pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
            for _, di, ti in pairs:
                if di in matched_dets or ti in matched_tracks:
                    continue
                matched_dets.add(di)
                matched_tracks.add(ti)
                track = active[ti]
                used_cam_comp = float(gate[di, ti]) > self.center_gate
                if used_cam_comp:
                    cam_comp_tracks.add(ti)
                old_cx = float((track.xyxy[0] + track.xyxy[2]) * 0.5)
                old_cy = float((track.xyxy[1] + track.xyxy[3]) * 0.5)
                new_cx = float((boxes[di, 0] + boxes[di, 2]) * 0.5)
                new_cy = float((boxes[di, 1] + boxes[di, 3]) * 0.5)
                step_dx = new_cx - old_cx
                step_dy = new_cy - old_cy
                along_step = (step_dx * ray_ux + step_dy * ray_uy) if shift_mag >= 4.0 else 0.0
                cam_induced = bool(
                    used_cam_comp or (shift_mag >= 4.0 and along_step >= max(8.0, 0.40 * shift_mag))
                )
                dt = max(1e-4, now - track.last_time)
                if dt < 0.15:
                    if cam_induced:
                        track.vx_px *= 0.35
                        track.vy_px *= 0.35
                    else:
                        raw_vx = step_dx / dt
                        raw_vy = step_dy / dt
                        a = self.velocity_smoothing
                        track.vx_px += a * (raw_vx - track.vx_px)
                        track.vy_px += a * (raw_vy - track.vy_px)
                track.xyxy = boxes[di].copy()
                track.confidence = float(confidences[di])
                track.last_time = now
                track.missed = 0
                track.hits += 1
                track.age += 1
                result[di] = track.track_id
                self.last_hits[di] = track.hits

        for di in range(n):
            if di in matched_dets:
                continue
            track = Track(
                track_id=self._next_id,
                xyxy=boxes[di].copy(),
                cls=int(classes[di]),
                confidence=float(confidences[di]),
                last_time=now,
            )
            self._next_id += 1
            self.tracks.append(track)
            result[di] = track.track_id
            self.last_hits[di] = 1

        for ti, track in enumerate(active):
            if ti not in matched_tracks:
                track.missed += 1
                track.age += 1
                track.vx_px *= 0.85
                track.vy_px *= 0.85
        return result

    def _expire(self, now: float) -> None:
        self.tracks = [
            t for t in self.tracks
            if (now - t.last_time) * 1000.0 <= self.max_age_ms
        ]
