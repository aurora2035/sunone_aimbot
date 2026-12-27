"""Pure-NumPy runtime visual team, occlusion & viewmodel filter.

YOLO weights in ``models/sunxds_0.8.0.pt`` detect ``player`` and ``head`` classes
without distinguishing enemies from allies.  This module inspects lightweight
overhead / interior HUD / border pixel strips in the raw BGR frame, links heads
to their best-owning body, removes nested split-box fragments on teammates,
tracks short-term spatio-temporal teammate memory across 1-frame icon/nameplate
flickers, and suppresses enemies that are completely physically blocked behind a
foreground ally torso so teammates do not interfere with detection or aiming.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional, Sequence

import numpy as np


SUPPORTED_TEAM_FILTERS = {
    "auto",
    "off",
    "generic_ally",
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
        return "generic_ally"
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
    else:  # ow2_enemy_red / generic_ally / cs2
        # OW2 enemy outlines & nameplates sit in bright neon-crimson/magenta-red
        # (hue >= 332 or hue <= 6.0) with high red channel luminance (R >= 155).
        # Warm brown/terracotta/painted walls (hue 7..20 or R < 155) must hit
        # ultra-high brightness/saturation before counting as enemy cues.
        neon_core = (
            ((hue <= 6.0) | (hue >= 332.0))
            & (r >= 155)
            & (diff >= 0.38 * np.maximum(maxc, 1.0))
            & (r - np.maximum(g, b) >= 46)
        )
        warm_bright = (
            (hue <= 20.0)
            & (r >= 188)
            & (diff >= 0.50 * np.maximum(maxc, 1.0))
            & (r - np.maximum(g, b) >= 58)
        )
        enemy_mask = vivid & (neon_core | warm_bright)

    # Friendly outlines/nameplates are bright cyan/sky-blue; party/group mates can be mint-teal-cyan.
    sky_cyan = vivid & (hue >= 166.0) & (hue <= 242.0) & (b >= r + 24)
    mint_party = (
        (maxc >= 175.0)
        & (g >= 175)
        & (b >= 155)
        & (g >= r + 24)
        & (b >= r + 12)
        & (hue >= 132.0)
        & (hue < 166.0)
    )
    ally_mask = sky_cyan | mint_party
    return int(np.count_nonzero(enemy_mask)), int(np.count_nonzero(ally_mask))


def _wallhack_glow_pixels(roi: np.ndarray) -> tuple[int, int]:
    """Count bright glowing cyan / mint-teal wallhack teammate pixels inside a ROI.

    Distinguishes uniform glowing wallhack silhouettes (high G AND high B) from
    dark-blue enemy armor/clothing (low G, e.g. BGR (200, 80, 30)).
    """
    if roi.size == 0:
        return 0, 0
    hue, maxc, diff = _bgr_to_hsv_masks(roi)
    b = roi[..., 0].astype(np.int16, copy=False)
    g = roi[..., 1].astype(np.int16, copy=False)
    r = roi[..., 2].astype(np.int16, copy=False)
    cyan_glow = (
        (b >= 175)
        & (g >= 155)
        & (np.minimum(b, g) - r >= 45)
        & (hue >= 166.0)
        & (hue <= 210.0)
    )
    mint_glow = (
        (g >= 175)
        & (b >= 155)
        & (g >= r + 24)
        & (b >= r + 12)
        & (hue >= 132.0)
        & (hue < 166.0)
    )
    return int(np.count_nonzero(cyan_glow | mint_glow)), int(roi.shape[0] * roi.shape[1])


def _suppress_painted_wall_red(roi: np.ndarray, e_cnt: int) -> int:
    """Attenuate false enemy counts produced by flat painted terracotta/red walls."""
    if e_cnt <= 0 or roi.size == 0 or roi.shape[0] * roi.shape[1] <= 0:
        return e_cnt
    total = int(roi.shape[0] * roi.shape[1])
    ratio = e_cnt / float(total)
    if ratio <= 0.36:
        return e_cnt
    r = roi[..., 2].astype(np.int16, copy=False)
    g = roi[..., 1].astype(np.int16, copy=False)
    b = roi[..., 0].astype(np.int16, copy=False)
    ultra_bright = int(np.count_nonzero((r >= 202) & (r - np.maximum(g, b) >= 65)))
    if ultra_bright <= max(8, int(e_cnt * 0.14)):
        return 0
    return e_cnt


def _count_cs2_ally_strip(roi: np.ndarray, high_purity_only: bool = False) -> tuple[int, int]:
    """Count CS2 ally cyan/teal/bright-green HUD pixels vs red enemy/crosshair tint."""
    if roi.size == 0:
        return 0, 0
    hue, maxc, diff = _bgr_to_hsv_masks(roi)
    b = roi[..., 0].astype(np.int16, copy=False)
    g = roi[..., 1].astype(np.int16, copy=False)
    r = roi[..., 2].astype(np.int16, copy=False)

    vivid = (maxc >= 105.0) & (diff >= 42.0) & (diff >= 0.32 * np.maximum(maxc, 1.0))
    if not np.any(vivid):
        return 0, 0

    # Strict neon green protects against natural green foliage / map walls.
    vivid_green = (maxc >= 125.0) & (diff >= 56.0) & (diff >= 0.42 * np.maximum(maxc, 1.0))
    if high_purity_only:
        vivid_cyan = (maxc >= 125.0) & (diff >= 52.0) & (diff >= 0.38 * np.maximum(maxc, 1.0))
        vivid_green = (maxc >= 140.0) & (diff >= 68.0) & (diff >= 0.48 * np.maximum(maxc, 1.0))
    else:
        vivid_cyan = vivid

    cyan_blue = vivid_cyan & (hue >= 142.0) & (hue <= 232.0) & ((b >= r + 18) | (g >= r + 24))
    bright_green = vivid_green & (hue >= 98.0) & (hue < 142.0) & (g >= r + 36) & (g >= b + 20)
    ally_mask = cyan_blue | bright_green
    red_mask = vivid & ((hue <= 18.0) | (hue >= 340.0)) & (r >= g + 35) & (r >= b + 35)
    return int(np.count_nonzero(ally_mask)), int(np.count_nonzero(red_mask))


def _is_cs2_ally_overhead(image_bgr: np.ndarray, box_xyxy: Sequence[float]) -> bool:
    """Detect CS2 cyan/teal/green overhead teammate chevron & chest-HUD markers."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)

    half_w = max(10.0, 0.34 * bw)
    sx1 = max(0, int(round(cx - half_w)))
    sx2 = min(img_w, int(round(cx + half_w)))
    sy1 = max(0, int(round(y1 - max(12.0, 0.45 * bh))))
    sy2 = min(img_h, int(round(y1 + max(4.0, 0.12 * bh))))

    min_px = 3 if bh < 65.0 else (5 if bh < 110.0 else 7)
    above_ratio = 0.0

    if sx2 - sx1 >= 4 and sy2 - sy1 >= 4:
        roi = image_bgr[sy1:sy2, sx1:sx2]
        ally_count, red_count = _count_cs2_ally_strip(roi, high_purity_only=False)
        total = int(roi.shape[0] * roi.shape[1])
        if total > 0:
            above_ratio = ally_count / float(total)
            if ally_count >= min_px:
                # Guard against uniform sky/green backdrop filling the entire overhead strip.
                if above_ratio <= 0.58 and ally_count >= max(min_px, red_count * 2):
                    return True

    # Only fall back to upper-interior chest HUD when the overhead zone above y1 is clipped
    # at the top capture edge (and never when a sky/backdrop already filled the overhead strip).
    ix1 = max(0, int(round(cx - max(8.0, 0.28 * bw))))
    ix2 = min(img_w, int(round(cx + max(8.0, 0.28 * bw))))
    iy1 = max(0, int(round(y1)))
    iy2 = min(img_h, int(round(y1 + max(8.0, 0.30 * bh))))
    if y1 <= 12.0 and above_ratio <= 0.45 and ix2 - ix1 >= 6 and iy2 - iy1 >= 6:
        in_roi = image_bgr[iy1:iy2, ix1:ix2]
        in_ally, in_red = _count_cs2_ally_strip(in_roi, high_purity_only=True)
        in_total = int(in_roi.shape[0] * in_roi.shape[1])
        if in_ally >= max(min_px + 1, 5) and in_total > 0:
            in_ratio = in_ally / float(in_total)
            if in_ratio <= 0.38 and in_ally >= max(5, in_red * 2):
                return True

    return False


def _yellow_wallhack_ally_check(image_bgr: np.ndarray, box_xyxy: Sequence[float], mode: str) -> bool:
    """Detect OW2 critical/healing behind-wall teammates glowing yellow with orange chevron / pink '+' badge."""
    if mode not in {"ow2_enemy_red", "ow2_enemy_purple", "generic_ally"}:
        return False
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)

    in_x1 = max(0, int(round(x1 + 0.12 * bw)))
    in_x2 = min(img_w, int(round(x2 - 0.12 * bw)))
    in_y1 = max(0, int(round(y1 + 0.08 * bh)))
    in_y2 = min(img_h, int(round(y2 - 0.08 * bh)))
    if in_x2 - in_x1 < 8 or in_y2 - in_y1 < 10:
        return False

    tor = image_bgr[in_y1:in_y2, in_x1:in_x2]
    tor_area = int(tor.shape[0] * tor.shape[1])
    if tor_area <= 0:
        return False
    hue, maxc, diff = _bgr_to_hsv_masks(tor)
    b = tor[..., 0].astype(np.int16, copy=False)
    g = tor[..., 1].astype(np.int16, copy=False)
    r = tor[..., 2].astype(np.int16, copy=False)
    yellow_mask = (maxc >= 165.0) & (diff >= 55.0) & (hue >= 32.0) & (hue <= 74.0) & (r >= b + 45) & (g >= b + 40)
    lime_mask = (maxc >= 185.0) & (diff >= 68.0) & (hue > 74.0) & (hue <= 116.0) & (g >= b + 65) & (g >= r + 10)
    lime_px = int(np.count_nonzero(lime_mask))
    yellow_px = int(np.count_nonzero(yellow_mask)) + lime_px
    if yellow_px < max(36, int(tor_area * 0.14)):
        return False

    # Require zero enemy crimson outline on outer perimeter rim (prevents matching yellow skins in combat).
    e_rim = 0
    e_sides = 0
    rim_x = max(2, min(8, int(round(0.10 * bw))))
    rim_y = max(2, min(8, int(round(0.08 * bh))))
    bx1, bx2 = max(0, int(round(x1 - 2))), min(img_w, int(round(x2 + 2)))
    by1, by2 = max(0, int(round(y1 - 2))), min(img_h, int(round(y2 + 2)))
    if bx2 - bx1 > 6 and by2 - by1 > 6:
        top_sl = image_bgr[by1:min(by2, by1 + rim_y), bx1:bx2]
        er_top, _ = _count_enemy_ally_pixels(top_sl, mode)
        e_rim += _suppress_painted_wall_red(top_sl, er_top)
        side_y1 = max(by1, int(round(y1 + 0.18 * bh)))
        for sl in (
            image_bgr[side_y1:by2, bx1:min(bx2, bx1 + rim_x)],
            image_bgr[side_y1:by2, max(bx1, bx2 - rim_x):bx2],
        ):
            er, _ = _count_enemy_ally_pixels(sl, mode)
            er_s = _suppress_painted_wall_red(sl, er)
            e_rim += er_s
            e_sides += er_s
    # Only chartreuse/lime wallhack allies (hue > 74, impossible for warm yellow fire blasts) may
    # override a top-overlapping objective circle ring when torso flanks have no crimson outline.
    lime_solid_glow = (lime_px >= max(100, int(tor_area * 0.35))) and (e_sides <= 12)
    if (e_rim > 14) and not lime_solid_glow:
        return False

    oh_x1 = max(0, int(round(cx - max(14.0, 0.45 * bw))))
    oh_x2 = min(img_w, int(round(cx + max(14.0, 0.45 * bw))))
    oh_y1 = max(0, int(round(y1 - max(18.0, 0.35 * bh))))
    oh_y2 = min(img_h, int(round(y1 + 4.0)))
    oh_yel = 0
    if oh_x2 > oh_x1 and oh_y2 > oh_y1:
        oh_sl = image_bgr[oh_y1:oh_y2, oh_x1:oh_x2]
        eo_oh, ao_oh = _count_enemy_ally_pixels(oh_sl, mode)
        if mode in {"ow2_enemy_red", "generic_ally"}:
            eo_oh = _suppress_painted_wall_red(oh_sl, eo_oh)
        if eo_oh >= 6 and eo_oh >= max(6, ao_oh * 2) and not lime_solid_glow:
            return False
        h_o, mc_o, df_o = _bgr_to_hsv_masks(oh_sl)
        bo = oh_sl[..., 0].astype(np.int16, copy=False)
        go = oh_sl[..., 1].astype(np.int16, copy=False)
        ro = oh_sl[..., 2].astype(np.int16, copy=False)
        oh_yel = int(np.count_nonzero((mc_o >= 145.0) & (df_o >= 50.0) & (h_o >= 18.0) & (h_o <= 66.0) & (ro >= bo + 42) & (go >= bo + 18)))

    return oh_yel >= 8 or yellow_px >= max(100, int(tor_area * 0.26)) or lime_solid_glow


def _has_verified_ow2_enemy_cue(image_bgr: np.ndarray, xyxy: Sequence[float], mode: str, *, is_head: bool) -> bool:
    """Confirm low-confidence (< 0.20) distant candidates exhibit crisp enemy HP bar/name/outline pixels."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)

    if (
        (bw > 135.0 or bh > 195.0)
        and not is_head
    ):
        return False

    reach = min(42.0, max(16.0, 2.2 * bh)) if is_head else min(44.0, max(16.0, 0.70 * bh))
    hw_scan = max(14.0, 1.4 * bw) if is_head else max(16.0, 0.75 * bw)
    ox1 = max(0, int(round(cx - hw_scan)))
    ox2 = min(img_w, int(round(cx + hw_scan)))
    oy1 = max(0, int(round(y1 - reach)))
    oy2 = min(img_h, int(round(y1 + max(4.0, 0.12 * bh))))

    e_bar, a_bar = 0, 0
    if ox2 > ox1 and oy2 > oy1:
        sl = image_bgr[oy1:oy2, ox1:ox2]
        e_bar, a_bar = _count_enemy_ally_pixels(sl, mode)
        if mode in {"ow2_enemy_red", "generic_ally"}:
            e_bar = _suppress_painted_wall_red(sl, e_bar)
    # Vertical/diagonal crisp high-purity OW2 crimson check helper (distinguishes red HP bars/outlines
    # from warm desert sand/wood on Route-66-style maps and orange torch flames).
    oh_y1 = max(0, int(round(y1 - reach)))
    oh_y2 = min(img_h, int(round(y1 + max(4.0, 0.12 * bh))))
    ora_oh = 0
    if ox2 > ox1 and oh_y2 > oh_y1:
        sl_c = image_bgr[oh_y1:oh_y2, ox1:ox2]
        hc, mcc, dfc = _bgr_to_hsv_masks(sl_c)
        bc = sl_c[..., 0].astype(np.int16, copy=False)
        gc = sl_c[..., 1].astype(np.int16, copy=False)
        rc = sl_c[..., 2].astype(np.int16, copy=False)
        crisp_oh = int(
            np.count_nonzero(
                ((hc <= 12.0) | (hc >= 334.0))
                & (rc >= 150)
                & (rc - np.maximum(gc, bc) >= 52)
            )
        )
        ora_oh = int(
            np.count_nonzero(
                (hc >= 12.0)
                & (hc <= 40.0)
                & (dfc >= 40.0)
                & (rc > gc)
                & (gc > bc)
            )
        )
    else:
        crisp_oh = 0

    # 1. Overhead enemy HP bar / red nameplate confirmation (must not be ally-dominated or orange fire).
    if a_bar <= max(10, e_bar) and crisp_oh >= (12 if is_head else 16) and (crisp_oh >= 24 or ora_oh < max(120, crisp_oh * 15)):
        return True
    if e_bar >= 4 and e_bar >= max(4, a_bar * 2) and crisp_oh >= 8 and (crisp_oh >= 22 or ora_oh < max(120, crisp_oh * 12)):
        return True

    # Reject giant headless low-conf boxes lacking any crisp overhead enemy HP bar/nameplate
    # (prevents walls, large spray decals, and nearby red-skin weapons from bypassing conf gate).
    if (not is_head) and (bw > 95.0 or bh > 115.0):
        return False

    # 2. High-purity enemy crimson outline verification (suppresses dead bodies lying on red/orange sand).
    bx1, bx2 = max(0, int(round(x1 - 2))), min(img_w, int(round(x2 + 2)))
    by1, by2 = max(0, int(round(y1 - 2))), min(img_h, int(round(y2 + 2)))
    if bx2 > bx1 and by2 > by1:
        roi = image_bgr[by1:by2, bx1:bx2]
        e_in, a_in = _count_enemy_ally_pixels(roi, mode)
        if mode in {"ow2_enemy_red", "generic_ally"}:
            e_in = _suppress_painted_wall_red(roi, e_in)
        if a_in > max(12, e_in):
            return False
        h_in, mc_in, df_in = _bgr_to_hsv_masks(roi)
        b_i = roi[..., 0].astype(np.int16, copy=False)
        g_i = roi[..., 1].astype(np.int16, copy=False)
        r_i = roi[..., 2].astype(np.int16, copy=False)
        crisp_mask = (
            ((h_in <= 12.0) | (h_in >= 334.0))
            & (r_i >= 145)
            & (df_in >= 0.42 * np.maximum(mc_in, 1.0))
            & (r_i - np.maximum(g_i, b_i) >= 55)
        )
        orange_mask = (
            (h_in >= 14.0)
            & (h_in <= 38.0)
            & (df_in >= 45.0)
            & (r_i > g_i)
            & (g_i > b_i)
        )
        crisp_in = int(np.count_nonzero(crisp_mask))
        orange_in = int(np.count_nonzero(orange_mask))
        area = max(1, int(roi.shape[0] * roi.shape[1]))

        if mode == "ow2_enemy_red":
            if not is_head:
                green_wh = int(
                    np.count_nonzero(
                        (h_in >= 72.0)
                        & (h_in <= 138.0)
                        & (g_i >= 185)
                        & (g_i >= b_i + 60)
                        & (df_in >= 65.0)
                    )
                )
                if green_wh >= max(28, int(area * 0.14)) and crisp_oh < 12:
                    return False
                rh_r, rw_r = roi.shape[:2]
                if rh_r >= 16 and rw_r >= 12:
                    mid_x = max(1, rw_r // 2)
                    split_y = max(1, (rh_r * 45) // 100)
                    left_c = int(np.count_nonzero(crisp_mask[:, :mid_x]))
                    right_c = int(np.count_nonzero(crisp_mask[:, mid_x:]))
                    upper_c = int(np.count_nonzero(crisp_mask[:split_y, :]))
                    lower_c = int(np.count_nonzero(crisp_mask[split_y:, :]))
                    if (upper_c < 4 or left_c < 4 or right_c < 4) and crisp_oh < 10:
                        return False
                    if (orange_in >= 60 or ora_oh >= 120) and lower_c < max(10, upper_c // 5) and crisp_oh < 22:
                        return False
            px = max(2, min(8, int(bw * 0.22)))
            py = max(2, min(8, int(bh * 0.18)))
            rim = np.zeros(roi.shape[:2], dtype=bool)
            rim[:py, :] = True
            rim[-py:, :] = True
            rim[:, :px] = True
            rim[:, -px:] = True
            rim_crisp = int(np.count_nonzero(rim & crisp_mask))
            min_in = 14 if is_head else 30
            min_rim = 8 if is_head else 24
            if (
                crisp_in >= min_in
                and rim_crisp >= min_rim
                and (crisp_in / float(area)) >= 0.045
                and (crisp_in >= max(14, int(orange_in * 0.40)))
            ):
                return True
        elif e_in >= 6 and e_in >= max(6, a_in * 2):
            return True
    return False


def _has_ow2_center_ally_plate(image_bgr: np.ndarray, box_xyxy: Sequence[float], mode: str) -> bool:
    """Detect central cyan ally name/chevron + white HP bar even when a side UI diamond (e.g. Escort P) floats nearby."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)

    cx1 = max(0, int(round(cx - max(20.0, 0.44 * bw))))
    cx2 = min(img_w, int(round(cx + max(20.0, 0.44 * bw))))
    cy1 = max(0, int(round(y1 - min(78.0, max(44.0, 0.65 * bh)))))
    cy2 = min(img_h, int(round(min(y2, y1 + min(34.0, 0.25 * bh)))))
    if cx2 - cx1 < 12 or cy2 - cy1 < 10:
        return False

    c_sl = image_bgr[cy1:cy2, cx1:cx2]
    e_cent, a_cent = _count_enemy_ally_pixels(c_sl, mode)
    if mode in {"ow2_enemy_red", "generic_ally"}:
        e_cent = _suppress_painted_wall_red(c_sl, e_cent)
    c_area = int(c_sl.shape[0] * c_sl.shape[1])
    if c_area <= 0 or a_cent < 24:
        return False
    # True enemy nameplate above white Zarya bubble / translucent VFX dominates small cyan smudges.
    if e_cent >= max(80, a_cent * 3) and a_cent < 120:
        return False
    a_ratio = a_cent / float(c_area)
    if a_ratio > 0.50:
        return False

    # Require crisp white OW2 ally HP bar blocks OR overwhelmingly pure central cyan name text
    # without strong crimson body side outlines (protecting real enemies crossed by blue beams).
    b = c_sl[..., 0].astype(np.int16, copy=False)
    g = c_sl[..., 1].astype(np.int16, copy=False)
    r = c_sl[..., 2].astype(np.int16, copy=False)
    maxc = np.maximum(np.maximum(b, g), r)
    minc = np.minimum(np.minimum(b, g), r)
    white_px = int(np.count_nonzero((minc >= 205) & ((maxc - minc) <= 28)))

    e_side = 0
    sy1 = max(0, int(round(y1 + 0.16 * bh)))
    sy2 = min(img_h, int(round(y2 - 0.16 * bh)))
    if sy2 > sy1 and bw >= 12.0:
        pad = max(3, min(11, int(round(0.14 * bw))))
        for sx1, sx2 in (
            (max(0, int(round(x1))), min(img_w, int(round(x1 + pad)))),
            (max(0, int(round(x2 - pad))), min(img_w, int(round(x2)))),
        ):
            if sx2 > sx1:
                side_sl = image_bgr[sy1:sy2, sx1:sx2]
                es, _ = _count_enemy_ally_pixels(side_sl, mode)
                if mode in {"ow2_enemy_red", "generic_ally"}:
                    es = _suppress_painted_wall_red(side_sl, es)
                e_side += es

    if white_px >= 65 and a_cent >= 28 and e_side <= max(180, a_cent // 2):
        return True
    # Decisive OW2 stacked white HP bar + vivid cyan teammate name strictly above y1:
    # ignores warm orange walls / pink hair / annotations sitting lower near the hero's head.
    if y1 >= 16.0 and white_px >= 160 and a_cent >= 140:
        up_end = max(cy1 + 1, int(round(y1 - 2.0)))
        up_sl = image_bgr[cy1:up_end, cx1:cx2]
        if up_sl.shape[0] >= 12 and up_sl.shape[1] >= 12:
            eu, au = _count_enemy_ally_pixels(up_sl, mode)
            if mode in {"ow2_enemy_red", "generic_ally"}:
                eu = _suppress_painted_wall_red(up_sl, eu)
            bu = up_sl[..., 0].astype(np.int16, copy=False)
            gu = up_sl[..., 1].astype(np.int16, copy=False)
            ru = up_sl[..., 2].astype(np.int16, copy=False)
            mcu = np.maximum(np.maximum(bu, gu), ru)
            mnu = np.minimum(np.minimum(bu, gu), ru)
            w_mask = (mnu >= 205) & ((mcu - mnu) <= 28)
            wu = int(np.count_nonzero(w_mask))
            if wu >= 180 and au >= 150 and eu <= max(160, int(au * 1.1)):
                return True
            if wu >= 160 and au >= 140:
                row_w = np.count_nonzero(w_mask, axis=1)
                w_rows = np.flatnonzero(row_w >= 8)
                if w_rows.size >= 3:
                    # Check white bar band (pure white, negligible red) + cyan name band just below it.
                    wb_y1 = max(0, int(w_rows[0]))
                    wb_y2 = min(up_sl.shape[0], int(w_rows[-1]) + 1)
                    wb_e, _ = _count_enemy_ally_pixels(up_sl[wb_y1:wb_y2, :], mode)
                    nb_y1 = min(up_sl.shape[0], wb_y2)
                    nb_y2 = min(up_sl.shape[0], wb_y2 + 24)
                    if wb_e <= 40 and nb_y2 - nb_y1 >= 4:
                        nb_e, nb_a = _count_enemy_ally_pixels(up_sl[nb_y1:nb_y2, :], mode)
                        if mode in {"ow2_enemy_red", "generic_ally"}:
                            nb_e = _suppress_painted_wall_red(up_sl[nb_y1:nb_y2, :], nb_e)
                        if nb_a >= 120 and nb_e <= max(60, int(nb_a * 0.65)):
                            return True
    if a_cent >= 220 and e_side <= max(45, a_cent // 4):
        return True
    return False


def _below_box_ally_name_check(
    image_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    mode: str,
    *,
    is_head: bool = False,
    min_ally_px: int = 22,
) -> bool:
    """Detect cyan teammate names below hero portraits / targets at the bottom of the capture window."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)

    zones: list[tuple[int, int, int, int]] = []
    # 1a. Immediate tight strip directly beneath portrait/box (avoids warm floor pixels further down).
    bx1 = max(0, int(round(cx - max(36.0, 0.90 * bw))))
    bx2 = min(img_w, int(round(cx + max(36.0, 0.90 * bw))))
    by1 = max(0, int(round(y2 - 2.0)))
    zones.append((bx1, by1, bx2, min(img_h, int(round(y2 + max(48.0, 0.52 * bh))))))
    # 1b. Extended strip directly below portrait/box closing any gap to bottom-of-window Zone 2.
    by2 = min(img_h, int(round(y2 + max(72.0, 1.15 * bh if is_head else 0.80 * bh))))
    zones.append((bx1, by1, bx2, by2))

    # 2. Capture-window bottom strip below lower-half portraits/targets (e.g. hero gallery / bottom HUD names)
    if y2 >= img_h * 0.42:
        wx1 = max(0, int(round(cx - max(52.0, 0.95 * bw))))
        wx2 = min(img_w, int(round(cx + max(52.0, 0.95 * bw))))
        wy1 = max(int(round(y2 - 2.0)), img_h - max(48, int(round(img_h * 0.13))))
        wy2 = img_h
        zones.append((wx1, wy1, wx2, wy2))

    # 3. Bottom-docked 2D hero-select cards spanning all the way to the bottom edge (y2 >= img_h - 8),
    #    where teammate names (blue/cyan text) sit inside the lower ~28% of the card itself.
    if (not is_head) and y2 >= img_h - 8.0 and bh >= img_h * 0.40:
        ix1 = max(0, int(round(x1 + 0.06 * bw)))
        ix2 = min(img_w, int(round(x2 - 0.06 * bw)))
        iy1 = max(0, int(round(y2 - max(60.0, 0.28 * bh))))
        iy2 = img_h
        zones.append((ix1, iy1, ix2, iy2))

    req_a = max(22, int(min_ally_px))
    for zx1, zy1, zx2, zy2 in zones:
        if zx2 - zx1 < 12 or zy2 - zy1 < 8:
            continue
        sl = image_bgr[zy1:zy2, zx1:zx2]
        area = int(sl.shape[0] * sl.shape[1])
        if area <= 0:
            continue
        e_b, a_b = _count_enemy_ally_pixels(sl, mode)
        if mode in {"ow2_enemy_red", "generic_ally"}:
            e_b = _suppress_painted_wall_red(sl, e_b)
        ratio = a_b / float(area)
        if a_b >= req_a and ratio <= 0.56 and e_b <= max(10, a_b // 5):
            return True
    return False


def _is_ow2_ally_select_portrait_head(
    image_bgr: np.ndarray,
    head_xyxy: Sequence[float],
    mode: str,
    min_edge: int = 25,
) -> bool:
    """Detect OW2 hero-select teammate portrait heads wrapped by a symmetric cyan hexagon frame."""
    img_h, img_w = image_bgr.shape[:2]
    hx1, hy1, hx2, hy2 = (float(v) for v in head_xyxy)
    bw = max(1.0, hx2 - hx1)
    bh = max(1.0, hy2 - hy1)
    if bw < 48.0 or bh < 52.0:
        return False

    sy1 = max(0, int(round(hy1 + 0.22 * bh)))
    sy2 = min(img_h, int(round(hy2 + 6.0)))
    lx1, lx2 = max(0, int(round(hx1 - 8.0))), min(img_w, int(round(hx1 + 14.0)))
    rx1, rx2 = max(0, int(round(hx2 - 14.0))), min(img_w, int(round(hx2 + 8.0)))
    if sy2 - sy1 < 12 or lx2 - lx1 < 6 or rx2 - rx1 < 6:
        return False
    _, a_left = _count_enemy_ally_pixels(image_bgr[sy1:sy2, lx1:lx2], mode)
    _, a_right = _count_enemy_ally_pixels(image_bgr[sy1:sy2, rx1:rx2], mode)
    req_edge = max(25, int(min_edge))
    if a_left < req_edge or a_right < req_edge:
        return False

    return _below_box_ally_name_check(image_bgr, head_xyxy, mode, is_head=True, min_ally_px=65)


def classify_ow2_box(image_bgr: np.ndarray, box_xyxy: Sequence[float], mode: str) -> str:
    """Return ``'enemy'``, ``'ally'``, or ``'unknown'`` for an OW2 player box."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)

    ix1 = max(0, int(round(x1 - 3)))
    ix2 = min(img_w, int(round(x2 + 3)))
    iy1 = max(0, int(round(y1 - 3)))
    iy2 = min(img_h, int(round(y2 + 3)))

    e_oh = 0
    a_oh = 0
    oh_area = 0
    oh_src_area = 0

    # 1. Overhead healthbar + nameplate band (primary tight band for enemy & ally;
    #    extended high-altitude band catches elevated OW2 teammate chevrons/nameplates
    #    even for small/crouched boxes down to 16px without reaching into distant boxes).
    oh_y1 = max(0, int(round(y1 - max(10.0, 0.36 * bh))))
    oh_y2 = min(img_h, int(round(y1 + max(3.0, 0.05 * bh))))
    if ix2 > ix1 and oh_y2 > oh_y1:
        oh_slice = image_bgr[oh_y1:oh_y2, ix1:ix2]
        e_oh, a_oh = _count_enemy_ally_pixels(oh_slice, mode)
        oh_area = int(oh_slice.shape[0] * oh_slice.shape[1])
        oh_src_area = oh_area
        if mode in {"ow2_enemy_red", "generic_ally"}:
            e_oh = _suppress_painted_wall_red(oh_slice, e_oh)

    e_hi = 0
    a_hi = 0
    hi_area = 0
    hi_reach = min(84.0, max(54.0, 1.55 * bh)) if bh < 65.0 else min(82.0, max(48.0, 0.72 * bh))
    hi_y1 = max(0, int(round(y1 - hi_reach)))
    hi_y2 = min(img_h, int(round(y1 + 2.0)))
    hi_x1 = max(0, int(round(cx - (max(26.0, bw * 0.90) if bh < 65.0 else max(3.0 + 0.5 * bw, bw * 0.58)))))
    hi_x2 = min(img_w, int(round(cx + (max(26.0, bw * 0.90) if bh < 65.0 else max(3.0 + 0.5 * bw, bw * 0.58)))))
    if bh >= 16.0 and hi_x2 > hi_x1 and hi_y2 > hi_y1:
        hi_slice = image_bgr[hi_y1:hi_y2, hi_x1:hi_x2]
        e_hi, a_hi = _count_enemy_ally_pixels(hi_slice, mode)
        hi_area = int(hi_slice.shape[0] * hi_slice.shape[1])
        if mode in {"ow2_enemy_red", "generic_ally"}:
            e_hi = _suppress_painted_wall_red(hi_slice, e_hi)
        hi_ratio = (a_hi / float(hi_area)) if hi_area > 0 else 0.0
        if a_hi >= 6 and e_hi <= max(6, a_hi // 6) and hi_ratio <= 0.65 and a_hi >= e_hi * 2:
            if a_hi > a_oh:
                a_oh = a_hi
                oh_src_area = hi_area
            if e_hi <= 2:
                e_oh = min(e_oh, e_hi)

    # 2. Outer perimeter strips of the bounding box (outlines without center clothing).
    e_edge = 0
    a_edge = 0
    pad_x = max(3, min(14, int(round(0.16 * bw))))
    pad_y = max(3, min(14, int(round(0.12 * bh))))
    if ix2 - ix1 > 6 and iy2 - iy1 > 6:
        strips = [
            image_bgr[iy1:min(iy2, iy1 + pad_y), ix1:ix2],
            image_bgr[max(iy1, iy2 - pad_y):iy2, ix1:ix2],
            image_bgr[iy1:iy2, ix1:min(ix2, ix1 + pad_x)],
            image_bgr[iy1:iy2, max(ix1, ix2 - pad_x):ix2],
        ]
        # When top edge is clipped by capture boundary, sample upper shoulder edges too.
        if y1 <= 8.0 and (iy2 - iy1) > 16:
            sh_y2 = min(iy2, iy1 + max(8, int(round(0.45 * bh))))
            strips.append(image_bgr[iy1:sh_y2, ix1:min(ix2, ix1 + max(pad_x + 2, int(round(0.22 * bw))))])
            strips.append(image_bgr[iy1:sh_y2, max(ix1, ix2 - max(pad_x + 2, int(round(0.22 * bw)))):ix2])
        for strip in strips:
            e_s, a_s = _count_enemy_ally_pixels(strip, mode)
            if mode in {"ow2_enemy_red", "generic_ally"}:
                e_s = _suppress_painted_wall_red(strip, e_s)
            e_edge += e_s
            a_edge += a_s

    min_oh_ally = 4 if bh < 65.0 else 6
    min_oh_enemy = 4 if bh < 65.0 else 5

    # Strong central ally nameplate + white HP bar beats corner-floating Escort P / HUD icons.
    if bh >= 32.0 and _has_ow2_center_ally_plate(image_bgr, box_xyxy, mode):
        return "ally"

    # Suppress false positive cyan sky filling almost the entire overhead ROI with zero edge outline.
    if oh_src_area > 0 and (a_oh / float(oh_src_area)) > 0.72 and a_edge < 4:
        a_oh = 0

    # 3. Wallhack / shield glowing cyan or mint-teal silhouette fill inside the torso.
    if (ix2 - ix1) >= 10 and (iy2 - iy1) >= 10:
        in_x1 = max(0, int(round(x1 + 0.10 * bw)))
        in_x2 = min(img_w, int(round(x2 - 0.10 * bw)))
        in_y1 = max(0, int(round(y1 + 0.08 * bh)))
        in_y2 = min(img_h, int(round(y2 - 0.08 * bh)))
        if in_x2 > in_x1 and in_y2 > in_y1:
            glow_px, glow_area = _wallhack_glow_pixels(image_bgr[in_y1:in_y2, in_x1:in_x2])
            if (
                (e_oh <= 6 and e_edge <= 18 and glow_px >= max(16, int(glow_area * 0.08)))
                or (e_oh < 18 and glow_area > 0 and glow_px >= max(80, int(glow_area * 0.40)) and glow_px >= (e_oh + e_edge) * 6)
            ):
                return "ally"

    # 3b. Critical/healing/group behind-wall teammate glowing bright yellow or lime-chartreuse.
    if bh >= 16.0 and _yellow_wallhack_ally_check(image_bgr, box_xyxy, mode):
        return "ally"

    # Strong non-sky overhead teammate nameplate/chevron overrides red-costume trims
    # unless crisp overhead enemy HP pixels AND strong enemy red outline indicate a real enemy
    # crossing a blue weapon beam/barrier.
    if a_oh >= 16 and e_oh <= max(8, a_oh // 6) and e_edge <= max(45, a_oh * 2):
        return "ally"

    # Bottom-docked 2D hero-select / HUD teammate portrait card with cyan name printed at bottom edge:
    # check before red scarf/lipstick perimeter rules so warm cosmetics do not trigger an enemy match.
    if (
        bh >= img_h * 0.40
        and y2 >= img_h - 8.0
        and (
            (e_oh <= 12 and _below_box_ally_name_check(image_bgr, box_xyxy, mode, is_head=False))
            or _below_box_ally_name_check(image_bgr, box_xyxy, mode, is_head=False, min_ally_px=120)
        )
    ):
        return "ally"

    # Clear overhead red enemy HP bar beats cyan/blue floor lighting on lower legs
    # (center ally white-bar/name plate was already ruled out above).
    if e_oh >= 18 and a_oh <= max(8, e_oh // 8):
        return "enemy"
    if e_oh >= min_oh_enemy and (
        (a_oh <= 2 and a_edge <= max(22, e_oh * 3))
        or (e_oh >= max(4, int(a_oh * 1.5)) and a_edge <= max(10, e_oh * 2))
    ):
        return "enemy"
    if a_oh >= min_oh_ally and (
        (e_oh <= 2 and e_edge <= max(24, a_oh * 4))
        or (a_oh >= max(4, int(e_oh * 1.8)) and e_edge <= max(12, a_oh * 2))
    ):
        return "ally"

    enemy_total = e_oh * 3 + e_edge
    ally_total = a_oh * 3 + a_edge

    if enemy_total >= max(6, int(ally_total * 1.45)):
        return "enemy"
    if e_oh <= 4 and e_edge <= 18 and _below_box_ally_name_check(image_bgr, box_xyxy, mode, is_head=False):
        return "ally"
    if ally_total >= max(8 if bh < 65.0 else 10, int(enemy_total * 1.85)):
        return "ally"
    return "unknown"


def _classify_ow2_isolated_head(image_bgr: np.ndarray, head_xyxy: Sequence[float], mode: str) -> str:
    """Inspect overhead nameplate and head halo for an isolated OW2 head box."""
    img_h, img_w = image_bgr.shape[:2]
    hx1, hy1, hx2, hy2 = (float(v) for v in head_xyxy)
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)
    hcx = 0.5 * (hx1 + hx2)

    pad_x = min(32.0, max(8.0, 0.9 * hw))
    ix1 = max(0, int(round(hx1 - pad_x)))
    ix2 = min(img_w, int(round(hx2 + pad_x)))
    oh_y1 = max(0, int(round(hy1 - min(52.0, max(14.0, 2.2 * hh)))))
    oh_y2 = min(img_h, int(round(hy1 + min(12.0, max(3.0, 0.25 * hh)))))

    e_oh = 0
    a_oh = 0
    oh_area = 0
    if ix2 > ix1 and oh_y2 > oh_y1:
        oh_slice = image_bgr[oh_y1:oh_y2, ix1:ix2]
        e_oh, a_oh = _count_enemy_ally_pixels(oh_slice, mode)
        oh_area = int(oh_slice.shape[0] * oh_slice.shape[1])
        if mode in {"ow2_enemy_red", "generic_ally"}:
            e_oh = _suppress_painted_wall_red(oh_slice, e_oh)

    # Extended wide nameplate scan for wallhack/crouched/small isolated heads whose blue nameplate floats higher.
    hi_y1 = max(0, int(round(hy1 - min(82.0, max(48.0, 6.8 * hh)))))
    hi_y2 = min(img_h, int(round(hy1 + 2.0)))
    hi_x1 = max(0, int(round(hcx - min(76.0, max(24.0, 2.4 * hw)))))
    hi_x2 = min(img_w, int(round(hcx + min(76.0, max(24.0, 2.4 * hw)))))
    e_hi = 0
    a_hi = 0
    hi_area = 0
    if hi_x2 > hi_x1 and hi_y2 > hi_y1:
        hi_slice = image_bgr[hi_y1:hi_y2, hi_x1:hi_x2]
        e_hi, a_hi = _count_enemy_ally_pixels(hi_slice, mode)
        hi_area = int(hi_slice.shape[0] * hi_slice.shape[1])
        if mode in {"ow2_enemy_red", "generic_ally"}:
            e_hi = _suppress_painted_wall_red(hi_slice, e_hi)

    e_halo = 0
    a_halo = 0
    bx1 = max(0, int(round(hx1 - 4)))
    bx2 = min(img_w, int(round(hx2 + 4)))
    by1 = max(0, int(round(hy1 - 4)))
    by2 = min(img_h, int(round(hy2 + 4)))
    if bx2 > bx1 and by2 > by1:
        halo_sl = image_bgr[by1:by2, bx1:bx2]
        e_halo, a_halo = _count_enemy_ally_pixels(halo_sl, mode)
        if mode in {"ow2_enemy_red", "generic_ally"}:
            e_halo = _suppress_painted_wall_red(halo_sl, e_halo)

    if oh_area > 0 and (a_oh / float(oh_area)) > 0.72 and a_halo < 3:
        a_oh = 0

    if a_hi >= 16 and (hi_area <= 0 or (a_hi / float(hi_area)) <= 0.58) and e_hi <= max(4, a_hi // 8) and e_halo <= 6:
        return "ally"
    if (e_oh <= 6 or (a_oh >= 16 and e_oh <= a_oh // 2)) and _below_box_ally_name_check(image_bgr, head_xyxy, mode, is_head=True):
        return "ally"
    if e_oh <= 64 and _is_ow2_ally_select_portrait_head(image_bgr, head_xyxy, mode, min_edge=25):
        return "ally"
    if hw >= 48.0 and hh >= 52.0 and _is_ow2_ally_select_portrait_head(image_bgr, head_xyxy, mode, min_edge=55):
        # Even if a foreground hero character overlaps the top edge (e_oh > 64), a symmetric
        # bright cyan hexagon frame + cyan teammate name underneath identifies a 2D hero portrait.
        return "ally"

    if e_oh >= 4 and e_oh >= max(4, int(a_oh * 1.5)):
        return "enemy"
    if a_oh >= 4 and a_oh >= max(4, int(e_oh * 1.8)) and e_halo <= max(8, a_oh * 2):
        return "ally"

    enemy_total = e_oh * 3 + e_halo
    ally_total = a_oh * 3 + a_halo

    if enemy_total >= max(5, int(ally_total * 1.45)):
        return "enemy"
    if e_oh <= 4 and e_halo <= 14 and _below_box_ally_name_check(image_bgr, head_xyxy, mode, is_head=True):
        return "ally"
    if ally_total >= max(7, int(enemy_total * 1.85)):
        return "ally"
    return "unknown"


def _classify_generic_player_box(image_bgr: np.ndarray, box_xyxy: Sequence[float]) -> str:
    """High-precision generic ally classifier when game profile is uncalibrated."""
    if _is_cs2_ally_overhead(image_bgr, box_xyxy):
        return "ally"
    res = classify_ow2_box(image_bgr, box_xyxy, "ow2_enemy_red")
    return res


def _classify_generic_isolated_head(image_bgr: np.ndarray, head_xyxy: Sequence[float]) -> str:
    hx1, hy1, hx2, hy2 = (float(v) for v in head_xyxy)
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)
    hcx = 0.5 * (hx1 + hx2)
    est_w = max(hw * 2.2, hh * 2.0)
    est_h = hh * 5.0
    pseudo_body = (hcx - est_w * 0.5, hy1, hcx + est_w * 0.5, hy1 + est_h)
    if _is_cs2_ally_overhead(image_bgr, pseudo_body):
        return "ally"
    return _classify_ow2_isolated_head(image_bgr, head_xyxy, "ow2_enemy_red")


def classify_player_box(image_bgr: np.ndarray, box_xyxy: Sequence[float], mode: str) -> str:
    """Return ``'ally'``, ``'enemy'``, or ``'unknown'`` for a body box."""
    if mode == "cs2_ally_overhead":
        return "ally" if _is_cs2_ally_overhead(image_bgr, box_xyxy) else "unknown"
    if mode in {"ow2_enemy_red", "ow2_enemy_purple", "ow2_enemy_yellow"}:
        return classify_ow2_box(image_bgr, box_xyxy, mode)
    if mode == "generic_ally":
        return _classify_generic_player_box(image_bgr, box_xyxy)
    return "unknown"


def classify_isolated_head(image_bgr: np.ndarray, head_xyxy: Sequence[float], mode: str) -> str:
    """Return ``'ally'``, ``'enemy'``, or ``'unknown'`` for a standalone head box."""
    hx1, hy1, hx2, hy2 = (float(v) for v in head_xyxy)
    hw = max(1.0, hx2 - hx1)
    hh = max(1.0, hy2 - hy1)
    hcx = 0.5 * (hx1 + hx2)
    if mode == "cs2_ally_overhead":
        est_w = max(hw * 2.2, hh * 2.0)
        est_h = hh * 5.0
        pseudo_body = (hcx - est_w * 0.5, hy1, hcx + est_w * 0.5, hy1 + est_h)
        return "ally" if _is_cs2_ally_overhead(image_bgr, pseudo_body) else "unknown"
    if mode in {"ow2_enemy_red", "ow2_enemy_purple", "ow2_enemy_yellow"}:
        return _classify_ow2_isolated_head(image_bgr, head_xyxy, mode)
    if mode == "generic_ally":
        return _classify_generic_isolated_head(image_bgr, head_xyxy)
    return "unknown"


def is_likely_viewmodel(
    box_xyxy: Sequence[float],
    has_attached_head: bool,
    img_w: int,
    img_h: int,
    conf: float = 1.0,
) -> bool:
    """Detect first-person weapon/arm boxes and giant headless low-conf decals."""
    if has_attached_head or img_w <= 0 or img_h <= 0:
        return False
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    # First-person right-hand gun / arm / glove sweeping across the lower-right capture frame
    # (in 640x640 crops, upper barrel & hand often terminate at y2=400..560 above img_h).
    right_arm_gun = (
        x2 >= img_w - 6.0
        and y2 >= img_h * 0.58
        and cx >= img_w * 0.68
        and bw >= img_w * 0.11
        and bh >= img_h * 0.24
    )
    left_arm_gun = (
        x1 <= 6.0
        and y2 >= img_h * 0.65
        and cx <= img_w * 0.32
        and bw >= img_w * 0.12
        and bh >= img_h * 0.24
    )
    # Huge headless low-confidence region (wall spray decals + nearby HUD/weapon overlap).
    giant_headless_decal = (
        conf < 0.34
        and max(bw, bh) >= img_h * 0.38
        and min(bw, bh) >= img_w * 0.22
    )
    if right_arm_gun or left_arm_gun or giant_headless_decal:
        return True

    touches_bottom = y2 >= img_h - 3.0
    if not touches_bottom:
        return False
    edge_corner = x1 <= 4.0 or x2 >= img_w - 4.0
    wide_weapon = bw >= img_w * 0.36 and cy >= img_h * 0.62
    flat_gun = (bw / max(bh, 1.0)) >= 1.75 and bh >= img_h * 0.16 and cy >= img_h * 0.65
    corner_gun = edge_corner and bh >= img_h * 0.30 and abs(cx - img_w * 0.5) >= img_w * 0.18
    # Small low-confidence weapon muzzle/arm/HUD stubs pinned in the bottom-left/right corner.
    low_corner_stub = (
        conf < 0.42
        and bh < img_h * 0.28
        and bw < img_w * 0.26
        and ((x2 <= img_w * 0.28) or (x1 >= img_w * 0.72))
    )
    return wide_weapon or flat_gun or corner_gun or low_corner_stub


def _is_likely_static_prop_or_hud(
    box_xyxy: Sequence[float],
    has_attached_head: bool,
    img_w: int,
    img_h: int,
    conf: float,
) -> bool:
    """Filter low-confidence extreme aspect-ratio map props, doorframes, or border HUD bars."""
    if has_attached_head or img_w <= 0 or img_h <= 0 or conf >= 0.48:
        return False
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    aspect = bh / bw
    # Very narrow vertical wall-slit / lamppost / doorframe edge artifact.
    if aspect >= 4.2 and bw <= 28.0:
        return True
    # Very flat horizontal strip pinned right at the top or bottom border (scoreboard/UI bar/beam).
    if aspect <= 0.58 and (y1 <= 2.5 or y2 >= img_h - 2.5):
        return True
    return False


def _box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _box_inter_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = _box_inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _head_to_body_fit(head_xyxy: Sequence[float], body_xyxy: Sequence[float]) -> float:
    """Return fit score (> 0) if ``head_xyxy`` belongs to ``body_xyxy``, else -1."""
    hx1, hy1, hx2, hy2 = (float(v) for v in head_xyxy)
    bx1, by1, bx2, by2 = (float(v) for v in body_xyxy)
    bw = max(1e-6, bx2 - bx1)
    bh = max(1e-6, by2 - by1)
    hw = max(1e-6, hx2 - hx1)
    hh = max(1e-6, hy2 - hy1)
    if hw > max(bw * 1.45, 28.0) or hh > max(bh * 1.20, 28.0):
        return -1.0
    hcx = 0.5 * (hx1 + hx2)
    hcy = 0.5 * (hy1 + hy2)
    bcx = 0.5 * (bx1 + bx2)

    upper_tol = max(0.18 * bh, 0.75 * hh)
    horiz_ok = (bx1 - 0.15 * bw) <= hcx <= (bx2 + 0.15 * bw)
    vert_ok = (by1 - upper_tol) <= hcy <= (by1 + 0.55 * bh) and hy2 >= (by1 - max(8.0, 0.25 * hh))
    inter = _box_inter_area(head_xyxy, body_xyxy)
    overlap_ok = inter > 0.0 and hcy <= by1 + 0.55 * bh
    if not (horiz_ok and (vert_ok or overlap_ok)):
        return -1.0
    head_area = max(1e-6, (hx2 - hx1) * hh)
    cov = inter / head_area
    center_dist = abs(hcx - bcx) / bw
    return cov * 2.0 + _box_iou(head_xyxy, body_xyxy) + max(0.0, 1.0 - center_dist)


@dataclass
class _AllyTrack:
    xyxy: np.ndarray
    last_time: float
    confirmed_at: float
    vx_px: float = 0.0
    vy_px: float = 0.0
    hits: int = 1
    is_head_only: bool = False


class AllyMemory:
    """Short-lived spatio-temporal teammate memory.

    When an ally's overhead marker blinks out for a few frames (smoke, muzzle
    flash, top-border clipping), this keeps suppressing that moving silhouette
    using constant-velocity box prediction, while strictly preventing zombie
    zones: only direct visual confirmation extends ``confirmed_at``, and any
    clear enemy color detection at that location evicts the zone immediately.
    """

    def __init__(self, single_ttl_s: float = 0.20, confirmed_ttl_s: float = 0.38):
        self.single_ttl_s = float(single_ttl_s)
        self.confirmed_ttl_s = float(confirmed_ttl_s)
        self._tracks: list[_AllyTrack] = []

    def reset(self) -> None:
        self._tracks.clear()

    def _prune(self, now: float) -> None:
        kept: list[_AllyTrack] = []
        for t in self._tracks:
            ttl = self.confirmed_ttl_s if t.hits >= 2 else self.single_ttl_s
            if 0.0 <= (now - t.confirmed_at) <= ttl:
                kept.append(t)
        self._tracks = kept

    @staticmethod
    def _predict_box(track: _AllyTrack, now: float) -> np.ndarray:
        dt = max(0.0, min(0.18, now - track.last_time))
        if dt <= 0.0 or (track.vx_px == 0.0 and track.vy_px == 0.0):
            return track.xyxy
        w = max(1.0, float(track.xyxy[2] - track.xyxy[0]))
        h = max(1.0, float(track.xyxy[3] - track.xyxy[1]))
        max_shift = max(24.0, max(w, h) * 1.1)
        dx = max(-max_shift, min(max_shift, track.vx_px * dt))
        dy = max(-max_shift, min(max_shift, track.vy_px * dt))
        return np.array(
            [track.xyxy[0] + dx, track.xyxy[1] + dy, track.xyxy[2] + dx, track.xyxy[3] + dy],
            dtype=np.float32,
        )

    @staticmethod
    def _matches_pair(box: Sequence[float], pred: np.ndarray, is_head_candidate: bool, track_head_only: bool) -> float:
        bx1, by1, bx2, by2 = (float(v) for v in box)
        px1, py1, px2, py2 = (float(v) for v in pred)
        bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
        bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)

        # Standalone head blinking above a tracked ally body.
        if is_head_candidate and not track_head_only:
            if (px1 - 0.15 * pw) <= bcx <= (px2 + 0.15 * pw) and (py1 - 0.25 * ph) <= bcy <= (py1 + 0.45 * ph):
                if bw <= pw * 0.85 and bh <= ph * 0.60:
                    return 0.85

        area_b = bw * bh
        area_p = pw * ph
        ratio = area_b / max(area_p, 1.0)
        if ratio < 0.42 or ratio > 2.35:
            return -1.0

        ov = _box_iou((bx1, by1, bx2, by2), pred)
        if ov >= 0.30:
            return 1.0 + ov

        diag = max(24.0, max(pw, ph))
        dist = float(np.hypot(bcx - pcx, bcy - pcy)) / diag
        if dist <= 0.48:
            return 0.50 + (0.48 - dist)
        return -1.0

    def evict_matching(self, box_xyxy: Sequence[float], now: float) -> None:
        self._prune(now)
        if not self._tracks:
            return
        kept: list[_AllyTrack] = []
        for t in self._tracks:
            pred = self._predict_box(t, now)
            if self._matches_pair(box_xyxy, pred, False, t.is_head_only) < 0.0:
                kept.append(t)
        self._tracks = kept

    def record_confirmed(self, box_xyxy: Sequence[float], now: float, is_head_only: bool = False) -> None:
        self._prune(now)
        arr = np.asarray(box_xyxy, dtype=np.float32)
        best_idx = -1
        best_score = -1.0
        for idx, t in enumerate(self._tracks):
            if t.is_head_only != is_head_only:
                continue
            pred = self._predict_box(t, now)
            s = self._matches_pair(arr, pred, False, t.is_head_only)
            if s > best_score:
                best_score = s
                best_idx = idx
        if best_idx >= 0:
            t = self._tracks[best_idx]
            dt = max(1e-4, now - t.last_time)
            if 0.001 <= dt <= 0.25:
                old_cx = 0.5 * float(t.xyxy[0] + t.xyxy[2])
                old_cy = 0.5 * float(t.xyxy[1] + t.xyxy[3])
                new_cx = 0.5 * float(arr[0] + arr[2])
                new_cy = 0.5 * float(arr[1] + arr[3])
                t.vx_px += 0.45 * (((new_cx - old_cx) / dt) - t.vx_px)
                t.vy_px += 0.45 * (((new_cy - old_cy) / dt) - t.vy_px)
            t.xyxy = arr.copy()
            t.last_time = now
            t.confirmed_at = now
            t.hits = min(t.hits + 1, 64)
        else:
            self._tracks.append(
                _AllyTrack(xyxy=arr.copy(), last_time=now, confirmed_at=now, hits=1, is_head_only=is_head_only)
            )

    def matches(self, box_xyxy: Sequence[float], now: float, is_head_candidate: bool = False) -> bool:
        self._prune(now)
        if not self._tracks:
            return False
        best_idx = -1
        best_score = -1.0
        for idx, t in enumerate(self._tracks):
            pred = self._predict_box(t, now)
            s = self._matches_pair(box_xyxy, pred, is_head_candidate, t.is_head_only)
            if s > best_score:
                best_score = s
                best_idx = idx
        if best_idx >= 0:
            # Update track pose smoothly without extending ``confirmed_at``.
            t = self._tracks[best_idx]
            if not (is_head_candidate and not t.is_head_only):
                t.xyxy = np.asarray(box_xyxy, dtype=np.float32).copy()
                t.last_time = now
            return True
        return False


def _is_ow2_revive_soul_badge(
    image_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    mode: str,
) -> bool:
    """Detect low-conf OW2 circular Mercy-revive / portrait badges with bright white rings."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    aspect = bw / bh
    if aspect < 0.72 or aspect > 1.38 or bw < 14.0 or bh < 14.0:
        return False

    ix1 = max(0, int(round(x1 - 2)))
    ix2 = min(img_w, int(round(x2 + 2)))
    iy1 = max(0, int(round(y1 - 2)))
    iy2 = min(img_h, int(round(y2 + 2)))
    if ix2 - ix1 < 10 or iy2 - iy1 < 10:
        return False

    roi = image_bgr[iy1:iy2, ix1:ix2]
    e_cnt, _ = _count_enemy_ally_pixels(roi, mode)
    if e_cnt > 1:
        return False

    pad_x = max(2, min(8, int(round(0.16 * bw))))
    pad_y = max(2, min(8, int(round(0.16 * bh))))
    strips = [
        roi[:pad_y, :],
        roi[-pad_y:, :],
        roi[:, :pad_x],
        roi[:, -pad_x:],
    ]
    white_px = 0
    total_px = 0
    for strip in strips:
        if strip.size == 0:
            continue
        b = strip[..., 0].astype(np.int16, copy=False)
        g = strip[..., 1].astype(np.int16, copy=False)
        r = strip[..., 2].astype(np.int16, copy=False)
        maxc = np.maximum(np.maximum(r, g), b)
        minc = np.minimum(np.minimum(r, g), b)
        white = (minc >= 195) & (maxc >= 215) & ((maxc - minc) <= 36)
        white_px += int(np.count_nonzero(white))
        total_px += int(strip.shape[0] * strip.shape[1])

    return total_px > 0 and (white_px / float(total_px)) >= 0.14


def _is_ow2_damage_arc(
    image_bgr: np.ndarray,
    box_xyxy: Sequence[float],
) -> bool:
    """Detect low-conf OW2 red directional damage-indicator arcs over a bright hit flash."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    scale = img_h / 640.0
    if bw > 36.0 * scale or bh > 40.0 * scale:
        return False
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    mx = 0.5 * img_w
    my = 0.5 * img_h
    dist = float(np.hypot(cx - mx, cy - my))
    if dist < 68.0 * scale or dist > 180.0 * scale:
        return False

    ix1 = max(0, int(round(x1 + min(3.0, bw * 0.15))))
    ix2 = min(img_w, int(round(x2 - min(3.0, bw * 0.15))))
    iy1 = max(0, int(round(y1 + min(3.0, bh * 0.15))))
    iy2 = min(img_h, int(round(y2 - min(3.0, bh * 0.15))))
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        return False
    roi = image_bgr[iy1:iy2, ix1:ix2]
    mean_b, mean_g, mean_r = (float(v) for v in roi.mean(axis=(0, 1)))
    if mean_r < 175.0 or mean_g < 95.0 or mean_b < 95.0:
        return False
    gray = roi.max(axis=2)
    if float(np.count_nonzero(gray < 95)) / float(max(1, gray.size)) > 0.08:
        return False

    # Confirm bright white hit-flash corridor between the arc and screen center.
    ux = (mx - cx) / max(1.0, dist)
    uy = (my - cy) / max(1.0, dist)
    white_hits = 0
    total_pts = 0
    for frac in (0.25, 0.40, 0.55, 0.70, 0.85):
        px = int(round(cx + ux * dist * frac))
        py = int(round(cy + uy * dist * frac))
        for ox in (-12, 0, 12):
            sx = max(0, min(img_w - 1, int(round(px + ox * scale))))
            sy = max(0, min(img_h - 1, py))
            b_v, g_v, r_v = (int(image_bgr[sy, sx, 0]), int(image_bgr[sy, sx, 1]), int(image_bgr[sy, sx, 2]))
            total_pts += 1
            if min(b_v, g_v, r_v) >= 200:
                white_hits += 1
    return total_pts > 0 and (white_hits / float(total_pts)) >= 0.45


def _is_ow2_payload_hud_icon(
    image_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    mode: str,
) -> bool:
    """Detect standalone low-conf OW2 payload/objective text boxes (e.g. '护送') beneath a solid red P diamond."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    aspect = bw / bh
    if bw < 8.0 or bh < 12.0 or bw > 64.0 or bh > 52.0 or aspect < 0.35 or aspect > 2.2:
        return False

    ax1 = max(0, int(round(cx - max(20.0, bw))))
    ax2 = min(img_w, int(round(cx + max(20.0, bw))))
    ay1 = max(0, int(round(y1 - 62.0)))
    ay2 = min(img_h, int(round(y1 + 2.0)))
    if ax2 - ax1 < 12 or ay2 - ay1 < 14:
        return False

    above = image_bgr[ay1:ay2, ax1:ax2]
    e_above, a_above = _count_enemy_ally_pixels(above, mode)
    if e_above < 180 or a_above > 30:
        return False

    # Require a tall solid diamond blob (>= 12 rows of dense red) rather than a thin 4-8px enemy HP bar,
    # and no white ally HP bar inside the band.
    b = above[..., 0].astype(np.int16, copy=False)
    g = above[..., 1].astype(np.int16, copy=False)
    r = above[..., 2].astype(np.int16, copy=False)
    maxc = np.maximum(np.maximum(b, g), r)
    minc = np.minimum(np.minimum(b, g), r)
    white_px = int(np.count_nonzero((minc >= 210) & ((maxc - minc) <= 24)))
    if white_px > 24:
        return False

    red_dense = (r >= 150) & (r - b >= 40) & (r - g >= 40)
    row_counts = np.count_nonzero(red_dense, axis=1)
    tall_rows = int(np.count_nonzero(row_counts >= 6))
    if tall_rows < 12:
        return False

    # Ensure there is no real red-outlined body extending downward beneath the icon.
    by1 = min(img_h, int(round(y2 + 3.0)))
    by2 = min(img_h, int(round(y2 + max(24.0, bh * 1.4))))
    if by2 - by1 >= 8:
        below = image_bgr[by1:by2, max(0, int(round(x1 - 4))):min(img_w, int(round(x2 + 4)))]
        e_below, _ = _count_enemy_ally_pixels(below, mode)
        if mode in {"ow2_enemy_red", "generic_ally"}:
            e_below = _suppress_painted_wall_red(below, e_below)
        if e_below > 14:
            return False

    return True


def filter_ally_and_viewmodel_with_reasons(
    boxes_xyxy: Sequence[Sequence[float]],
    classes: Sequence[int],
    image_bgr: Optional[np.ndarray],
    mode: str = "off",
    player_class: int = 0,
    head_class: int = 1,
    filter_viewmodel: bool = True,
    ignore_ally_occluded: bool = True,
    memory: Optional[AllyMemory] = None,
    now: Optional[float] = None,
    confidences: Optional[Sequence[float]] = None,
) -> dict[int, str]:
    """Return mapping ``{detection_index: reason}`` for suppressed detections.

    Reasons include ``"viewmodel"``, ``"ally"``, ``"ally_head"``, ``"ally_fragment"``,
    ``"ally_memory"``, ``"ally_memory_head"``, ``"ally_occluded"``, and ``"hud_icon"``.
    """
    n = len(boxes_xyxy)
    if n == 0:
        return {}

    ts = time.monotonic() if now is None else float(now)
    has_image = (
        image_bgr is not None
        and isinstance(image_bgr, np.ndarray)
        and image_bgr.ndim == 3
        and image_bgr.shape[2] >= 3
        and image_bgr.shape[0] > 0
        and image_bgr.shape[1] > 0
    )
    img_h, img_w = (image_bgr.shape[0], image_bgr.shape[1]) if has_image else (0, 0)

    player_indices = [i for i in range(n) if int(classes[i]) == player_class]
    head_indices = [i for i in range(n) if int(classes[i]) == head_class]

    # 1. Assign each head to at most one best-fitting player body so adjacent
    #    allies and enemies never steal each other's heads.
    head_owner: dict[int, int] = {}
    owned_heads: dict[int, list[int]] = {i: [] for i in player_indices}
    for hi in head_indices:
        hb = boxes_xyxy[hi]
        best_owner = -1
        best_fit = -1.0
        for pi in player_indices:
            fit = _head_to_body_fit(hb, boxes_xyxy[pi])
            if fit > best_fit:
                best_fit = fit
                best_owner = pi
        if best_owner >= 0:
            head_owner[hi] = best_owner
            owned_heads[best_owner].append(hi)

    reasons: dict[int, str] = {}
    body_status: dict[int, str] = {}
    confirmed_ally_bodies: list[Sequence[float]] = []

    # 2. Classify each player body against viewmodel & visual team cues.
    for pi in player_indices:
        b = boxes_xyxy[pi]
        b_conf = 1.0
        if confidences is not None and pi < len(confidences):
            try:
                b_conf = float(confidences[pi])
            except (TypeError, ValueError):
                b_conf = 1.0

        if has_image and mode != "off":
            status = classify_player_box(image_bgr, b, mode)
        else:
            status = "unknown"

        if (
            filter_viewmodel
            and has_image
            and (not owned_heads[pi])
            and is_likely_viewmodel(b, False, img_w, img_h, conf=b_conf)
        ):
            # Only spare a true close-range corner enemy if it shows an unmistakable compact
            # overhead red HP bar above the top edge (not weapon paint inside the box).
            has_real_oh_hp = False
            if (
                status == "enemy"
                and mode.startswith("ow2_")
                and b_conf >= 0.35
                and b[1] >= 12.0
                and (b[2] - b[0]) < img_w * 0.28
                and (b[2] < img_w - 6.0 or b_conf >= 0.48)
            ):
                oh_y1 = max(0, int(round(float(b[1]) - max(18.0, 0.22 * (b[3] - b[1])))))
                oh_y2 = min(img_h, int(round(float(b[1]) - 2.0)))
                oh_x1 = max(0, int(round(float(b[0]) + 0.15 * (b[2] - b[0]))))
                oh_x2 = min(img_w, int(round(float(b[2]) - 0.15 * (b[2] - b[0]))))
                if oh_x2 > oh_x1 + 4 and oh_y2 > oh_y1 + 2:
                    oh_roi = image_bgr[oh_y1:oh_y2, oh_x1:oh_x2]
                    eo, ao = _count_enemy_ally_pixels(oh_roi, mode)
                    eo = _suppress_painted_wall_red(oh_roi, eo)
                    if eo >= 14 and eo >= max(14, ao * 3):
                        has_real_oh_hp = True
            if not has_real_oh_hp:
                body_status[pi] = "viewmodel"
                reasons[pi] = "viewmodel"
                continue

        if (
            has_image
            and status == "unknown"
            and mode != "off"
            and _is_likely_static_prop_or_hud(b, bool(owned_heads[pi]), img_w, img_h, conf=b_conf)
        ):
            body_status[pi] = "hud_icon"
            reasons[pi] = "prop_hud"
            continue

        if (
            has_image
            and mode.startswith("ow2_")
            and not owned_heads[pi]
        ):
            if status == "unknown" and b_conf < 0.29 and _is_ow2_revive_soul_badge(image_bgr, b, mode):
                body_status[pi] = "hud_icon"
                reasons[pi] = "hud_icon"
                continue
            if b_conf < 0.44 and _is_ow2_payload_hud_icon(image_bgr, b, mode):
                body_status[pi] = "hud_icon"
                reasons[pi] = "hud_icon"
                continue
            if b_conf < 0.36 and _is_ow2_damage_arc(image_bgr, b):
                body_status[pi] = "hud_icon"
                reasons[pi] = "hud_icon"
                continue
        body_status[pi] = status
        if status == "ally":
            reasons[pi] = "ally"
            confirmed_ally_bodies.append(b)
        elif status == "enemy" and memory is not None:
            memory.evict_matching(b, ts)

    # 3. Record directly confirmed allies into spatio-temporal memory.
    if memory is not None:
        for pi in player_indices:
            if body_status.get(pi) == "ally":
                memory.record_confirmed(boxes_xyxy[pi], ts, is_head_only=False)

    # 4. Suppress nested body-split fragments AND headless protruding limb/weapon fragments
    #    attached to a confirmed ally box, and recover 1-frame icon dropouts via AllyMemory.
    ally_bodies_for_occ = list(confirmed_ally_bodies)
    for pi in player_indices:
        if pi in reasons:
            continue
        p_st = body_status.get(pi)
        b_conf_p = 1.0
        if confidences is not None and pi < len(confidences):
            try:
                b_conf_p = float(confidences[pi])
            except (TypeError, ValueError):
                b_conf_p = 1.0
        allow_lowconf_red_frag = (
            p_st == "enemy"
            and mode.startswith("ow2_")
            and not owned_heads[pi]
            and b_conf_p < 0.38
        )
        if p_st != "unknown" and not allow_lowconf_red_frag:
            continue
        b = boxes_xyxy[pi]
        b_area = max(1e-6, _box_area(b))
        bw = max(1.0, float(b[2]) - float(b[0]))
        bh = max(1.0, float(b[3]) - float(b[1]))
        is_frag = False
        for ab in confirmed_ally_bodies:
            ab_area = max(1e-6, _box_area(ab))
            inter_ab = _box_inter_area(b, ab)
            if allow_lowconf_red_frag:
                # Preserve Step 7 ally_occluded for tiny enemy bodies buried completely inside an ally torso.
                if ab_area >= b_area * 1.8 and (inter_ab / b_area) >= 0.78:
                    continue
                ab_w = max(1.0, float(ab[2]) - float(ab[0]))
                ab_h = max(1.0, float(ab[3]) - float(ab[1]))
                iy = max(0.0, min(float(b[3]), float(ab[3])) - max(float(b[1]), float(ab[1])))
                y_cov = iy / max(1.0, min(bh, ab_h))
                h_gap = max(0.0, max(float(b[0]), float(ab[0])) - min(float(b[2]), float(ab[2])))
                overlaps_ally = (inter_ab / b_area) >= 0.32 and b_area <= ab_area * 1.15
                attached_side = (
                    b_area <= ab_area * 1.15
                    and bw <= ab_w * 0.90
                    and y_cov >= 0.50
                    and h_gap <= min(26.0, max(10.0, ab_w * 0.22))
                    and float(b[1]) >= float(ab[1]) - max(12.0, 0.14 * ab_h)
                )
                if overlaps_ally or attached_side:
                    # Verify b does not own an independent clear red enemy overhead bar outside ab.
                    has_clear_enemy_oh = False
                    if has_image:
                        ox1 = max(0, int(round(float(b[0]) - 2)))
                        ox2 = min(img_w, int(round(float(b[2]) + 2)))
                        oy1 = max(0, int(round(float(b[1]) - max(14.0, 0.26 * bh))))
                        oy2 = min(img_h, int(round(float(b[1]) + 2.0)))
                        if ox2 > ox1 and oy2 > oy1 and float(b[1]) < float(ab[1]) + 4.0:
                            oh_b = image_bgr[oy1:oy2, ox1:ox2].copy()
                            # Mask out overlap with ab's red gear/trim before testing clear enemy HP bar
                            mx1 = max(ox1, int(round(float(ab[0]) - 4))) - ox1
                            mx2 = min(ox2, int(round(float(ab[2]) + 4))) - ox1
                            my1 = max(oy1, int(round(float(ab[1]) - 4))) - oy1
                            my2 = min(oy2, int(round(float(ab[3]) + 4))) - oy1
                            if mx2 > mx1 and my2 > my1:
                                oh_b[my1:my2, mx1:mx2] = 0
                            e_clr, a_clr = _count_enemy_ally_pixels(oh_b, mode)
                            if mode in {"ow2_enemy_red", "generic_ally"}:
                                e_clr = _suppress_painted_wall_red(oh_b, e_clr)
                            if e_clr >= 6 and e_clr > a_clr * 2:
                                has_clear_enemy_oh = True
                    if not has_clear_enemy_oh:
                        is_frag = True
                        break
                continue
            if (inter_ab / b_area) >= 0.62:
                is_frag = True
                break
            if not owned_heads[pi]:
                ab_w = max(1.0, float(ab[2]) - float(ab[0]))
                ab_h = max(1.0, float(ab[3]) - float(ab[1]))
                if b_area <= ab_area * 1.15 and bw <= ab_w * 1.10:
                    iy = max(0.0, min(float(b[3]), float(ab[3])) - max(float(b[1]), float(ab[1])))
                    y_cov = iy / max(1.0, min(bh, ab_h))
                    h_gap = max(0.0, max(float(b[0]), float(ab[0])) - min(float(b[2]), float(ab[2])))
                    if y_cov >= 0.45 and h_gap <= min(28.0, max(10.0, ab_w * 0.28)):
                        is_frag = True
                        break
        if is_frag:
            reasons[pi] = "ally_fragment"
            body_status[pi] = "ally"
            continue
        if p_st == "unknown" and memory is not None and mode != "off" and memory.matches(b, ts, is_head_candidate=False):
            reasons[pi] = "ally_memory"
            body_status[pi] = "ally"
            ally_bodies_for_occ.append(b)

    # 5. Cascade suppression from suppressed bodies to their owned heads.
    for hi in head_indices:
        owner = head_owner.get(hi, -1)
        if owner in reasons:
            reasons[hi] = reasons[owner]

    # 6. Classify remaining standalone heads (when ally body box dropped out).
    if has_image and mode != "off":
        for hi in head_indices:
            if hi in reasons or hi in head_owner:
                continue
            hb = boxes_xyxy[hi]
            h_conf = 1.0
            if confidences is not None and hi < len(confidences):
                try:
                    h_conf = float(confidences[hi])
                except (TypeError, ValueError):
                    h_conf = 1.0
            bw_h = max(1.0, float(hb[2]) - float(hb[0]))
            bh_h = max(1.0, float(hb[3]) - float(hb[1]))
            status = classify_isolated_head(image_bgr, hb, mode)
            if status == "ally":
                reasons[hi] = "ally_head"
                if memory is not None:
                    memory.record_confirmed(hb, ts, is_head_only=True)
            elif (
                mode.startswith("ow2_")
                and confidences is not None
                and max(bw_h, bh_h) >= max(115.0, img_w * 0.22)
                and h_conf < 0.65
            ):
                # Standalone giant closeup head/hand without any body box at low-to-mid conf
                # is a 2D/hero-select portrait icon, never a mid-fight gameplay head.
                reasons[hi] = "hud_icon"
            elif status == "enemy":
                if memory is not None:
                    memory.evict_matching(hb, ts)
            elif memory is not None and memory.matches(hb, ts, is_head_candidate=True):
                reasons[hi] = "ally_memory_head"
            elif mode.startswith("ow2_") and confidences is not None and hi < len(confidences):
                if h_conf < 0.56:
                    # Standalone OW2 head without any body box or enemy outline
                    # is typically a 2D hero portrait icon or static statue/spray decal.
                    reasons[hi] = "hud_icon"

    # 7. Suppress enemies completely blocked behind a foreground ally torso (no
    #    exposed head outside the foreground ally body), so shooting/aiming doesn't
    #    drag into teammates' backs.
    if ignore_ally_occluded and ally_bodies_for_occ:
        for pi in player_indices:
            if pi in reasons:
                continue
            b = boxes_xyxy[pi]
            b_area = max(1e-6, _box_area(b))
            # Check if this body has an exposed head clearly outside foreground allies.
            has_exposed_head = False
            for hi in owned_heads.get(pi, ()):
                if hi in reasons:
                    continue
                hb = boxes_xyxy[hi]
                hcx = 0.5 * (float(hb[0]) + float(hb[2]))
                hcy = 0.5 * (float(hb[1]) + float(hb[3]))
                if not any(
                    float(ab[0]) <= hcx <= float(ab[2]) and float(ab[1]) <= hcy <= float(ab[3])
                    for ab in ally_bodies_for_occ
                ):
                    has_exposed_head = True
                    break
            if has_exposed_head:
                continue

            for ab in ally_bodies_for_occ:
                a_area = _box_area(ab)
                if a_area >= b_area * 1.8 and (_box_inter_area(b, ab) / b_area) >= 0.78:
                    reasons[pi] = "ally_occluded"
                    for hi in owned_heads.get(pi, ()):
                        reasons.setdefault(hi, "ally_occluded")
                    break

    # 8. Headless (< 0.38) and head-backed (< 0.24) OW2 visual verification: keep tiny/occluded targets
    #    that show crisp enemy red nameplate / HP bar / full-silhouette outline; drop props, shadows, and decals.
    if has_image and mode.startswith("ow2_") and confidences is not None:
        head_verified_cache: dict[int, bool] = {}

        def _is_verified_head(hi_idx: int) -> bool:
            if hi_idx in head_verified_cache:
                return head_verified_cache[hi_idx]
            try:
                hc = float(confidences[hi_idx]) if hi_idx < len(confidences) else 1.0
            except (TypeError, ValueError):
                hc = 1.0
            if hc >= 0.24:
                ok_h = True
            else:
                ok_h = _has_verified_ow2_enemy_cue(image_bgr, boxes_xyxy[hi_idx], mode, is_head=True)
            head_verified_cache[hi_idx] = ok_h
            return ok_h

        for i in range(n):
            if i in reasons or i >= len(confidences):
                continue
            try:
                c_val = float(confidences[i])
            except (TypeError, ValueError):
                continue
            cls_i = int(classes[i])
            if cls_i == player_class:
                trusted_heads = []
                for hi in owned_heads.get(i, ()):
                    if hi in reasons or not _is_verified_head(hi):
                        continue
                    try:
                        hc_i = float(confidences[hi]) if hi < len(confidences) else 1.0
                    except (TypeError, ValueError):
                        hc_i = 1.0
                    if hc_i >= 0.34:
                        trusted_heads.append(hi)
                has_kept_head = bool(trusted_heads)
                conf_gate = 0.24 if has_kept_head else 0.48
                if c_val >= conf_gate:
                    continue
                verified = has_kept_head or _has_verified_ow2_enemy_cue(image_bgr, boxes_xyxy[i], mode, is_head=False)
                if verified and not has_kept_head and c_val >= 0.34:
                    # For mid-conf headless detections (0.34..0.48, e.g. wall sprays/graffiti decals),
                    # require overhead red HP/nameplate OR hollow crisp silhouette rim rather than flat red fill.
                    bx_l, by_l, bx_r, by_b = (float(v) for v in boxes_xyxy[i])
                    bh_l = max(1.0, by_b - by_l)
                    bw_l = max(1.0, bx_r - bx_l)
                    ohy1 = max(0, int(round(by_l - max(12.0, 0.32 * bh_l))))
                    ohy2 = min(img_h, int(round(by_l - 1.0)))
                    ohx1 = max(0, int(round(bx_l - 3.0)))
                    ohx2 = min(img_w, int(round(bx_r + 3.0)))
                    e_oh_chk = 0
                    if ohx2 > ohx1 and ohy2 > ohy1:
                        oh_s = image_bgr[ohy1:ohy2, ohx1:ohx2]
                        e_oh_chk, _ = _count_enemy_ally_pixels(oh_s, mode)
                        if mode in {"ow2_enemy_red", "generic_ally"}:
                            e_oh_chk = _suppress_painted_wall_red(oh_s, e_oh_chk)
                    if e_oh_chk < 6:
                        rx1 = max(0, int(round(bx_l + 0.28 * bw_l)))
                        rx2 = min(img_w, int(round(bx_r - 0.28 * bw_l)))
                        ry1 = max(0, int(round(by_l + 0.25 * bh_l)))
                        ry2 = min(img_h, int(round(by_b - 0.25 * bh_l)))
                        if rx2 - rx1 >= 4 and ry2 - ry1 >= 4:
                            e_ctr, _ = _count_enemy_ally_pixels(image_bgr[ry1:ry2, rx1:rx2], mode)
                            ctr_ratio = e_ctr / float((rx2 - rx1) * (ry2 - ry1))
                            if ctr_ratio >= 0.10:
                                verified = False
                if not verified:
                    reasons[i] = "low_conf_unverified"
                    for hi in owned_heads.get(i, ()):
                        reasons.setdefault(hi, "low_conf_unverified")
            elif cls_i == head_class:
                if c_val >= 0.24:
                    continue
                owner = head_owner.get(i, -1)
                if owner >= 0 and owner not in reasons:
                    try:
                        owner_conf = float(confidences[owner]) if owner < len(confidences) else 1.0
                    except (TypeError, ValueError):
                        owner_conf = 1.0
                    if owner_conf >= 0.24:
                        continue
                if not _is_verified_head(i):
                    reasons[i] = "low_conf_unverified"

    return reasons


def filter_ally_and_viewmodel_indices(
    boxes_xyxy: Sequence[Sequence[float]],
    classes: Sequence[int],
    image_bgr: Optional[np.ndarray],
    mode: str = "off",
    player_class: int = 0,
    head_class: int = 1,
    filter_viewmodel: bool = True,
    ignore_ally_occluded: bool = True,
    memory: Optional[AllyMemory] = None,
    now: Optional[float] = None,
    confidences: Optional[Sequence[float]] = None,
) -> set[int]:
    """Return detection indices that should be suppressed as allies or viewmodels."""
    return set(
        filter_ally_and_viewmodel_with_reasons(
            boxes_xyxy,
            classes,
            image_bgr,
            mode=mode,
            player_class=player_class,
            head_class=head_class,
            filter_viewmodel=filter_viewmodel,
            ignore_ally_occluded=ignore_ally_occluded,
            memory=memory,
            now=now,
            confidences=confidences,
        ).keys()
    )
