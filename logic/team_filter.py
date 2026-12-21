"""Pure-NumPy runtime visual team & viewmodel filter.

YOLO weights in ``models/sunxds_0.8.0.pt`` detect ``player`` and ``head`` classes
without distinguishing enemies from allies.  This module inspects lightweight
overhead / border pixel strips in the raw BGR frame to suppress teammates and
obvious first-person weapon viewmodels when pure vision needs team awareness.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np


SUPPORTED_TEAM_FILTERS = {
    "auto",
    "off",
    "ow2_enemy_red",
    "ow2_enemy_purple",
    "ow2_enemy_yellow",
    "cs2_ally_overhead",
}


def resolve_team_filter_mode(mode: str, detected_game: Optional[str]) -> str:
    norm = str(mode or "off").strip().lower()
    if norm not in SUPPORTED_TEAM_FILTERS:
        norm = "off"
    if norm == "auto":
        game = str(detected_game or "").strip().lower()
        if game == "ow2":
            return "ow2_enemy_red"
        if game == "cs2":
            return "cs2_ally_overhead"
        return "off"
    return norm


def _bgr_to_hsv_masks(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(hue_deg, maxc, diff)`` for a uint8 BGR slice."""
    if bgr.size == 0:
        empty_f = np.empty(bgr.shape[:2], dtype=np.float32)
        return empty_f, empty_f, empty_f
    f = bgr.astype(np.float32, copy=False)
    b = f[..., 0]
    g = f[..., 1]
    r = f[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    diff = maxc - minc

    hue = np.zeros_like(maxc)
    nz = diff > 1e-3
    inv = np.where(nz, 60.0 / np.where(nz, diff, 1.0), 0.0)

    mask_r = nz & (maxc == r)
    mask_g = nz & (maxc == g) & (~mask_r)
    mask_b = nz & (~mask_r) & (~mask_g)

    hue[mask_r] = (inv[mask_r] * (g[mask_r] - b[mask_r])) % 360.0
    hue[mask_g] = inv[mask_g] * (b[mask_g] - r[mask_g]) + 120.0
    hue[mask_b] = inv[mask_b] * (r[mask_b] - g[mask_b]) + 240.0
    return hue, maxc, diff


def _count_enemy_ally_pixels(bgr: np.ndarray, mode: str) -> tuple[int, int]:
    """Count saturated enemy-colored and ally-colored pixels in a BGR ROI."""
    if bgr.size == 0:
        return 0, 0
    hue, maxc, diff = _bgr_to_hsv_masks(bgr)
    b = bgr[..., 0].astype(np.int16, copy=False)
    g = bgr[..., 1].astype(np.int16, copy=False)
    r = bgr[..., 2].astype(np.int16, copy=False)

    vivid = (maxc >= 90.0) & (diff >= 42.0) & (diff >= 0.34 * np.maximum(maxc, 1.0))
    if not np.any(vivid):
        return 0, 0

    if mode == "ow2_enemy_purple":
        enemy_mask = vivid & (hue >= 265.0) & (hue <= 338.0) & (r >= g + 22) & (b >= g + 22)
    elif mode == "ow2_enemy_yellow":
        enemy_mask = vivid & (hue >= 36.0) & (hue <= 68.0) & (r >= b + 40) & (g >= b + 35)
    else:  # ow2_enemy_red
        enemy_mask = vivid & ((hue <= 20.0) | (hue >= 336.0)) & (r >= g + 35) & (r >= b + 35)

    # Overwatch friendly outline & nameplates are bright cyan/sky-blue.
    ally_mask = vivid & (hue >= 172.0) & (hue <= 242.0) & (b >= r + 24)
    return int(np.count_nonzero(enemy_mask)), int(np.count_nonzero(ally_mask))


def _is_cs2_ally_overhead(image_bgr: np.ndarray, box_xyxy: Sequence[float]) -> bool:
    """Detect CS2 cyan/green overhead teammate chevron & nameplate above a body."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)

    half_w = max(10.0, 0.34 * bw)
    sx1 = max(0, int(round(cx - half_w)))
    sx2 = min(img_w, int(round(cx + half_w)))
    sy1 = max(0, int(round(y1 - max(12.0, 0.42 * bh))))
    sy2 = min(img_h, int(round(y1 + max(4.0, 0.10 * bh))))
    if sx2 - sx1 < 4 or sy2 - sy1 < 4:
        return False

    roi = image_bgr[sy1:sy2, sx1:sx2]
    hue, maxc, diff = _bgr_to_hsv_masks(roi)
    b = roi[..., 0].astype(np.int16, copy=False)
    g = roi[..., 1].astype(np.int16, copy=False)
    r = roi[..., 2].astype(np.int16, copy=False)

    vivid = (maxc >= 105.0) & (diff >= 42.0) & (diff >= 0.32 * np.maximum(maxc, 1.0))
    # CS2 teammate triangles range from teal/greenish-cyan (145) to bright cyan-blue (225).
    ally_mask = vivid & (hue >= 145.0) & (hue <= 228.0) & ((b >= r + 18) | (g >= r + 24))
    ally_count = int(np.count_nonzero(ally_mask))
    total = int(roi.shape[0] * roi.shape[1])
    if ally_count < 8 or total <= 0:
        return False

    ratio = ally_count / float(total)
    # Guard against uniformly colored blue sky filling the entire strip.
    if ratio > 0.65:
        return False
    # Red crosshair/killfeed tint shouldn't override a clear ally tag.
    red_mask = vivid & ((hue <= 18.0) | (hue >= 340.0)) & (r >= g + 35) & (r >= b + 35)
    red_count = int(np.count_nonzero(red_mask))
    return ally_count >= max(8, red_count * 2)


def classify_ow2_box(image_bgr: np.ndarray, box_xyxy: Sequence[float], mode: str) -> str:
    """Return ``'enemy'``, ``'ally'``, or ``'unknown'`` for an OW2 player box."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    ix1 = max(0, int(round(x1 - 3)))
    ix2 = min(img_w, int(round(x2 + 3)))
    iy1 = max(0, int(round(y1 - 3)))
    iy2 = min(img_h, int(round(y2 + 3)))

    enemy_total = 0
    ally_total = 0

    # 1. Overhead healthbar + nameplate band (strongest & cleanest signal).
    oh_y1 = max(0, int(round(y1 - max(10.0, 0.34 * bh))))
    oh_y2 = min(img_h, int(round(y1 + max(2.0, 0.04 * bh))))
    if ix2 > ix1 and oh_y2 > oh_y1:
        e_oh, a_oh = _count_enemy_ally_pixels(image_bgr[oh_y1:oh_y2, ix1:ix2], mode)
        enemy_total += e_oh * 2
        ally_total += a_oh * 2

    # 2. Outer perimeter strips of the bounding box (outlines without center clothing).
    pad_x = max(3, min(14, int(round(0.16 * bw))))
    pad_y = max(3, min(14, int(round(0.12 * bh))))
    if ix2 - ix1 > 6 and iy2 - iy1 > 6:
        strips = (
            image_bgr[iy1:min(iy2, iy1 + pad_y), ix1:ix2],
            image_bgr[max(iy1, iy2 - pad_y):iy2, ix1:ix2],
            image_bgr[iy1:iy2, ix1:min(ix2, ix1 + pad_x)],
            image_bgr[iy1:iy2, max(ix1, ix2 - pad_x):ix2],
        )
        for strip in strips:
            e_s, a_s = _count_enemy_ally_pixels(strip, mode)
            enemy_total += e_s
            ally_total += a_s

    if enemy_total >= max(5, int(ally_total * 1.4)):
        return "enemy"
    if ally_total >= max(8, int(enemy_total * 2.2)) and enemy_total <= 4:
        return "ally"
    return "unknown"


def _classify_ow2_isolated_head(image_bgr: np.ndarray, head_xyxy: Sequence[float], mode: str) -> str:
    """Inspect overhead nameplate and head halo for an isolated OW2 head box."""
    img_h, img_w = image_bgr.shape[:2]
    hx1, hy1, hx2, hy2 = (float(v) for v in head_xyxy)
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)

    ix1 = max(0, int(round(hx1 - max(8.0, 1.1 * hw))))
    ix2 = min(img_w, int(round(hx2 + max(8.0, 1.1 * hw))))
    oh_y1 = max(0, int(round(hy1 - max(14.0, 2.6 * hh))))
    oh_y2 = min(img_h, int(round(hy1 + max(3.0, 0.25 * hh))))

    enemy_total = 0
    ally_total = 0
    if ix2 > ix1 and oh_y2 > oh_y1:
        e_oh, a_oh = _count_enemy_ally_pixels(image_bgr[oh_y1:oh_y2, ix1:ix2], mode)
        enemy_total += e_oh * 2
        ally_total += a_oh * 2

    bx1 = max(0, int(round(hx1 - 4)))
    bx2 = min(img_w, int(round(hx2 + 4)))
    by1 = max(0, int(round(hy1 - 4)))
    by2 = min(img_h, int(round(hy2 + 4)))
    if bx2 > bx1 and by2 > by1:
        e_h, a_h = _count_enemy_ally_pixels(image_bgr[by1:by2, bx1:bx2], mode)
        enemy_total += e_h
        ally_total += a_h

    if enemy_total >= max(5, int(ally_total * 1.4)):
        return "enemy"
    if ally_total >= max(8, int(enemy_total * 2.2)) and enemy_total <= 4:
        return "ally"
    return "unknown"


def is_likely_viewmodel(
    box_xyxy: Sequence[float],
    has_attached_head: bool,
    img_w: int,
    img_h: int,
) -> bool:
    """Detect bottom-corner first-person weapon/arm boxes lacking a head."""
    if has_attached_head or img_w <= 0 or img_h <= 0:
        return False
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    touches_bottom = y2 >= img_h - 3.0
    if not touches_bottom:
        return False
    edge_corner = x1 <= 4.0 or x2 >= img_w - 4.0
    wide_weapon = bw >= img_w * 0.36 and cy >= img_h * 0.62
    flat_gun = (bw / max(bh, 1.0)) >= 1.75 and bh >= img_h * 0.16 and cy >= img_h * 0.65
    corner_gun = edge_corner and bh >= img_h * 0.30 and abs(cx - img_w * 0.5) >= img_w * 0.18
    return wide_weapon or flat_gun or corner_gun


def filter_ally_and_viewmodel_indices(
    boxes_xyxy: Sequence[Sequence[float]],
    classes: Sequence[int],
    image_bgr: Optional[np.ndarray],
    mode: str = "off",
    player_class: int = 0,
    head_class: int = 1,
    filter_viewmodel: bool = True,
) -> set[int]:
    """Return detection indices that should be suppressed as allies or viewmodels.

    When a ``player`` box is suppressed, any ``head`` box lying in its upper
    region is suppressed alongside it so the aimbot never falls back to a
    teammate's floating head box.
    """
    n = len(boxes_xyxy)
    if n == 0:
        return set()

    has_image = (
        image_bgr is not None
        and isinstance(image_bgr, np.ndarray)
        and image_bgr.ndim == 3
        and image_bgr.shape[2] >= 3
        and image_bgr.shape[0] > 0
        and image_bgr.shape[1] > 0
    )
    img_h, img_w = (image_bgr.shape[0], image_bgr.shape[1]) if has_image else (0, 0)

    head_indices = [i for i in range(n) if int(classes[i]) == head_class]
    suppressed: set[int] = set()
    attached_all_heads: set[int] = set()

    for i in range(n):
        if int(classes[i]) != player_class:
            continue
        b = boxes_xyxy[i]
        bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        bw = max(1e-6, bx2 - bx1)
        bh = max(1e-6, by2 - by1)

        attached_heads: list[int] = []
        for hi in head_indices:
            hb = boxes_xyxy[hi]
            hx1, hy1, hx2, hy2 = float(hb[0]), float(hb[1]), float(hb[2]), float(hb[3])
            hcx = 0.5 * (hx1 + hx2)
            hcy = 0.5 * (hy1 + hy2)
            hh = max(1e-6, hy2 - hy1)
            upper_tol = max(0.18 * bh, 0.75 * hh)
            horiz_ok = (bx1 - 0.15 * bw) <= hcx <= (bx2 + 0.15 * bw)
            vert_ok = (by1 - upper_tol) <= hcy <= (by1 + 0.55 * bh) and hy2 >= (by1 - max(8.0, 0.25 * hh))
            inter_w = max(0.0, min(hx2, bx2) - max(hx1, bx1))
            inter_h = max(0.0, min(hy2, by2) - max(hy1, by1))
            overlap_ok = (inter_w * inter_h) > 0.0 and hcy <= by1 + 0.55 * bh
            if horiz_ok and (vert_ok or overlap_ok):
                attached_heads.append(hi)
                attached_all_heads.add(hi)

        is_suppressed = False
        if filter_viewmodel and has_image and is_likely_viewmodel(b, bool(attached_heads), img_w, img_h):
            is_suppressed = True

        if not is_suppressed and has_image and mode != "off":
            if mode == "cs2_ally_overhead":
                if _is_cs2_ally_overhead(image_bgr, b):
                    is_suppressed = True
            elif mode in {"ow2_enemy_red", "ow2_enemy_purple", "ow2_enemy_yellow"}:
                if classify_ow2_box(image_bgr, b, mode) == "ally":
                    is_suppressed = True

        if is_suppressed:
            suppressed.add(i)
            for hi in attached_heads:
                suppressed.add(hi)

    # Also filter isolated teammate head boxes when the player body box dropped out.
    if has_image and mode != "off":
        for hi in head_indices:
            if hi in suppressed or hi in attached_all_heads:
                continue
            hb = boxes_xyxy[hi]
            hx1, hy1, hx2, hy2 = float(hb[0]), float(hb[1]), float(hb[2]), float(hb[3])
            hw = max(1.0, hx2 - hx1)
            hh = max(1.0, hy2 - hy1)
            hcx = 0.5 * (hx1 + hx2)
            if mode == "cs2_ally_overhead":
                est_w = max(hw * 2.2, hh * 2.0)
                est_h = hh * 5.0
                pseudo_body = (hcx - est_w * 0.5, hy1, hcx + est_w * 0.5, hy1 + est_h)
                if _is_cs2_ally_overhead(image_bgr, pseudo_body):
                    suppressed.add(hi)
            elif mode in {"ow2_enemy_red", "ow2_enemy_purple", "ow2_enemy_yellow"}:
                if _classify_ow2_isolated_head(image_bgr, hb, mode) == "ally":
                    suppressed.add(hi)

    return suppressed
