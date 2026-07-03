"""
Visualization utilities for lane detection overlays.
"""

import cv2
import numpy as np
import time
from typing import Tuple


def apply_lane_overlay(
    frame:     np.ndarray,
    prob_map:  np.ndarray,
    threshold: float = 0.45,
    mode:      str   = "colored",
    fill_poly: bool  = True,
) -> Tuple[np.ndarray, float]:
    from utils.smoothing import LaneTracker
    tracker = LaneTracker(
        prob_ema_alpha=0.0,
        poly_ema_alpha=0.0,
        threshold=threshold,
        fill_poly=fill_poly,
        overlay_mode=mode,
    )
    out, mean_conf, _ = tracker.process(frame, prob_map)
    return out, mean_conf


def enhance_night_frame(frame: np.ndarray) -> np.ndarray:
    """
    Stronger night-only enhancement for dashcam lane detection.

    Active ONLY when scene mode is `night`.  It suppresses lamp/headlight glare,
    lifts lane-paint contrast in the headlight cone, and avoids changing the
    normal daytime/auto/rain modes.
    """
    if frame is None or frame.size == 0:
        return frame

    img = cv2.medianBlur(frame, 3)

    # Clamp/inpaint small bright lamp glare before contrast boosting.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    glare = ((v > 232) & (s < 120)).astype(np.uint8) * 255
    glare = cv2.morphologyEx(glare, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    glare = cv2.dilate(glare, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    if int((glare > 0).sum()) > 0:
        # Inpaint only small highlights; if glare is huge, cap instead of expensive inpaint.
        frac = float((glare > 0).mean())
        if frac < 0.08:
            img = cv2.inpaint(img, glare, 3, cv2.INPAINT_TELEA)
        else:
            vv = v.astype(np.float32)
            vv[glare > 0] = 218
            img = cv2.cvtColor(cv2.merge((h, s, np.clip(vv, 0, 255).astype(np.uint8))), cv2.COLOR_HSV2BGR)

    # Luminance denoise + CLAHE.  LAB keeps colour cues for yellow/white lanes.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.bilateralFilter(l, 5, 35, 35)
    clahe = cv2.createCLAHE(clipLimit=3.1, tileGridSize=(8, 8))
    l = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    # Gamma lift: stronger than v6 but still conservative to avoid noise wash-out.
    gamma = 1.48
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    img = cv2.LUT(img, table)

    # Headlight-cone contrast: boost only the road half, not the black sky.
    hgt, wid = img.shape[:2]
    road_mask = np.zeros((hgt, wid), dtype=np.float32)
    cv2.fillPoly(road_mask, [np.array([
        [int(0.02 * wid), hgt - 1],
        [int(0.34 * wid), int(0.43 * hgt)],
        [int(0.66 * wid), int(0.43 * hgt)],
        [int(0.98 * wid), hgt - 1],
    ], dtype=np.int32)], 1.0)
    road_mask = cv2.GaussianBlur(road_mask, (0, 0), 9.0)[..., None]
    sharp = cv2.addWeighted(img, 1.32, cv2.GaussianBlur(img, (0, 0), 1.1), -0.32, 0)
    img = img.astype(np.float32) * (1.0 - road_mask) + sharp.astype(np.float32) * road_mask
    return np.clip(img, 0, 255).astype(np.uint8)


def night_road_roi_mask(h: int, w: int, top: float = 0.40) -> np.ndarray:
    """Soft trapezoid ROI for night scenes; suppresses sky/glare-only regions."""
    roi = np.zeros((h, w), dtype=np.float32)
    pts = np.array([
        [int(0.02 * w), h - 1],
        [int(0.34 * w), int(top * h)],
        [int(0.66 * w), int(top * h)],
        [int(0.98 * w), h - 1],
    ], dtype=np.int32)
    cv2.fillPoly(roi, [pts], 1.0)
    # Vertical reliability taper: far night lanes are unreliable.
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    taper = np.clip((yy - (top - 0.04)) / max(1e-6, (1.0 - (top - 0.04))), 0.0, 1.0)
    roi = roi * (0.30 + 0.70 * taper)
    roi = cv2.GaussianBlur(roi, (0, 0), 5.0)
    return np.clip(roi, 0.0, 1.0)


def refine_night_probability(frame: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """
    Night-only probability cleanup after model/CV fusion.

    It keeps evidence in the road/headlight cone, attenuates high sky/glare
    noise, and reinforces white/yellow paint edges.  Call this ONLY for
    scene mode = night.
    """
    if frame is None or prob is None or prob.size == 0:
        return prob
    h, w = prob.shape[:2]
    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    prob = np.clip(prob.astype(np.float32, copy=False), 0.0, 1.0)

    roi = night_road_roi_mask(h, w, top=0.39)

    # Paint likelihood for night: white/yellow markings inside headlight cone.
    hls = cv2.cvtColor(small, cv2.COLOR_BGR2HLS)
    H, L, S = cv2.split(hls)
    white = ((L > 92) & (S < 178)).astype(np.float32)
    yellow = ((H >= 7) & (H <= 52) & (S > 24) & (L > 36)).astype(np.float32)
    paint = np.maximum(white, yellow) * roi

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8)).apply(gray)
    med = float(np.median(gray))
    edges = cv2.Canny(gray, int(max(12, 0.45 * med)), int(min(170, max(52, 1.65 * med))))
    edges = (edges.astype(np.float32) / 255.0) * roi
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)), iterations=1)

    edge_near_paint = paint * cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7)), iterations=1)
    # Avoid broad bright headlight patches becoming lane masks: require either
    # a lane-like edge or paint very close to one.
    evidence = cv2.GaussianBlur(np.maximum(edge_near_paint * 0.82, edges * 0.76), (0, 0), 1.05)
    evidence = np.maximum(evidence, cv2.GaussianBlur(paint * 0.22, (0, 0), 0.8))

    # Suppress sky/outside-ROI noise but keep model confidence where ROI says road.
    refined = prob * (0.16 + 0.84 * roi)
    refined = np.maximum(refined, evidence)

    # Do not let weak far-horizon noise produce very long filled polygons.
    horizon = np.zeros_like(refined, dtype=np.float32)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    horizon[:] = np.clip((y - 0.34) / 0.18, 0.0, 1.0)
    refined *= (0.42 + 0.58 * horizon)

    return np.clip(cv2.GaussianBlur(refined, (0, 0), 0.85), 0.0, 1.0)


def enhance_rain_frame(frame: np.ndarray) -> np.ndarray:
    """
    Rain/fog-only enhancement for wet-road lane detection.

    Active ONLY when scene mode is `rain`.  It improves low-contrast white
    lane paint on wet asphalt, reduces small rain streak noise, and avoids the
    strong night gamma/glare logic.
    """
    if frame is None or frame.size == 0:
        return frame

    # Remove small raindrop/streak noise while preserving lane edges.
    img = cv2.medianBlur(frame, 3)
    img = cv2.bilateralFilter(img, 5, 42, 42)

    # Wet-road/fog contrast lift in luminance only.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

    # Mild local contrast/sharpening in the road ROI.
    hgt, wid = img.shape[:2]
    road_mask = np.zeros((hgt, wid), dtype=np.float32)
    cv2.fillPoly(road_mask, [np.array([
        [int(0.00 * wid), hgt - 1],
        [int(0.28 * wid), int(0.30 * hgt)],
        [int(0.72 * wid), int(0.30 * hgt)],
        [int(1.00 * wid), hgt - 1],
    ], dtype=np.int32)], 1.0)
    road_mask = cv2.GaussianBlur(road_mask, (0, 0), 8.0)[..., None]
    sharp = cv2.addWeighted(img, 1.24, cv2.GaussianBlur(img, (0, 0), 1.25), -0.24, 0)
    img = img.astype(np.float32) * (1.0 - road_mask) + sharp.astype(np.float32) * road_mask

    # Very small brightness lift for dark rainy clips.
    gray_mean = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
    if gray_mean < 88:
        gamma = 1.18
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
        img = cv2.LUT(np.clip(img, 0, 255).astype(np.uint8), table).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def rain_road_roi_mask(h: int, w: int, top: float = 0.31, bottom: float = 0.88) -> np.ndarray:
    """Soft ROI for rain/fog scenes.  It keeps wet-road lane evidence while
    attenuating sky/trees and the motorcycle/dashboard foreground area."""
    roi = np.zeros((h, w), dtype=np.float32)
    pts = np.array([
        [int(0.00 * w), int(bottom * h)],
        [int(0.25 * w), int(top * h)],
        [int(0.75 * w), int(top * h)],
        [int(1.00 * w), int(bottom * h)],
    ], dtype=np.int32)
    cv2.fillPoly(roi, [pts], 1.0)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    # Fade in below the horizon and fade out near the foreground vehicle.
    top_taper = np.clip((yy - (top - 0.04)) / max(1e-6, (0.54 - top)), 0.0, 1.0)
    bottom_taper = np.clip((bottom + 0.04 - yy) / 0.14, 0.0, 1.0)
    roi = roi * top_taper * bottom_taper
    roi = cv2.GaussianBlur(roi, (0, 0), 5.5)
    return np.clip(roi, 0.0, 1.0)


def refine_rain_probability(frame: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """
    Rain-only probability cleanup after model/CV fusion.

    It reinforces high-contrast white/yellow lane paint on wet asphalt, rejects
    broad reflective patches, and suppresses the bottom foreground motorcycle /
    dashboard region so the drivable fill does not cover the vehicle.
    """
    if frame is None or prob is None or prob.size == 0:
        return prob
    h, w = prob.shape[:2]
    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    prob = np.clip(prob.astype(np.float32, copy=False), 0.0, 1.0)

    roi = rain_road_roi_mask(h, w, top=0.30, bottom=0.88)

    hls = cv2.cvtColor(small, cv2.COLOR_BGR2HLS)
    H, L, S = cv2.split(hls)
    # Rain: white paint often has lower luminance and higher saturation because
    # wet asphalt reflects colour/noise. Keep thresholds permissive but bounded.
    white = ((L > 112) & (S < 150)).astype(np.float32)
    yellow = ((H >= 9) & (H <= 48) & (S > 28) & (L > 48)).astype(np.float32)
    paint = np.maximum(white, yellow) * roi

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    med = float(np.median(gray))
    edges = cv2.Canny(gray, int(max(22, 0.52 * med)), int(min(175, max(70, 1.55 * med))))
    edges = (edges.astype(np.float32) / 255.0) * roi

    # Keep lane-like thin paint/edges; reduce broad road reflection.
    line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
    edges = cv2.dilate(edges, line_kernel, iterations=1)
    paint_edge = paint * cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 9)), iterations=1)
    evidence = np.maximum(edges * 0.72, paint_edge * 0.86)
    evidence = np.maximum(evidence, cv2.GaussianBlur(paint * 0.20, (0, 0), 0.9))

    refined = prob * (0.20 + 0.80 * roi)
    refined = np.maximum(refined, cv2.GaussianBlur(evidence, (0, 0), 0.95))

    # Hard attenuation of the bottom foreground region.  This fixes motorcycle
    # clips where handlebar/mirror edges were drawn as lane/fill support.
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    bottom_fade = np.clip((0.92 - yy) / 0.10, 0.0, 1.0)
    refined *= (0.18 + 0.82 * bottom_fade)

    return np.clip(cv2.GaussianBlur(refined, (0, 0), 0.75), 0.0, 1.0)


def auto_enhance(frame: np.ndarray, mode: str = "auto") -> np.ndarray:
    """Apply scene enhancement.

    Important v6 behaviour: night enhancement is active ONLY when
    `mode == "night"`.  `auto` no longer silently applies night processing to
    dark videos, because that changed the behaviour of other scene modes.
    """
    if mode == "night":
        return enhance_night_frame(frame)
    if mode == "rain":
        return enhance_rain_frame(frame)
    return frame


def effective_threshold_for_scene(threshold: float, mode: str = "auto") -> float:
    """Return the tracking threshold actually used for a scene mode.

    Night videos have lower model confidence; clamping prevents a high sidebar
    threshold such as 0.90 from killing all night lanes.  Other modes are
    unchanged.
    """
    th = float(threshold)
    if mode == "night":
        # Strong night mode is intentionally more sensitive, even when the
        # Streamlit slider is high (for example 0.80/0.90).  Other modes keep
        # the user value unchanged.
        return float(np.clip(min(th, 0.30), 0.18, 0.30))
    if mode == "rain":
        # Rain/fog mode is lower-confidence than daytime. Clamp only in rain
        # mode so high sidebar thresholds do not erase wet-road lane paint.
        return float(np.clip(min(th, 0.38), 0.22, 0.38))
    return th


def effective_display_length_for_scene(display_length: float, mode: str = "auto") -> float:
    """Night only: shorten the unreliable far/top part of the lane."""
    dl = float(display_length)
    if mode == "night":
        # At night, only the near/mid lane markings are trustworthy.
        return float(np.clip(min(dl, 0.55), 0.35, 0.55))
    if mode == "rain":
        # Rain/fog/wet-road clips are unreliable far ahead and may contain a
        # motorcycle/dashboard foreground. Keep the displayed lane shorter.
        return float(np.clip(min(dl, 0.65), 0.35, 0.65))
    return dl


def cv_fusion_weight_for_scene(mode: str = "auto") -> float:
    """Scene-specific CV assist strength."""
    if mode == "night":
        return 0.86
    if mode == "rain":
        return 0.82
    return 0.72


def challenge_cv_overlay(
    frame: np.ndarray,
    mode: str = "night",
    state: dict = None,
    fill_poly: bool = False,
    overlay_mode: str = "colored",
) -> Tuple[np.ndarray, float, int]:
    """Draw visible lane segments for difficult night/rain videos.

    This intentionally avoids the segmentation fill/polynomial tracker.  The
    TuSimple model is weak on the provided night/rain clips, so this path only
    draws near-road white/yellow line segments supported by both edges and lane
    paint.  It is conservative but visible and avoids fake sky/road polygons.
    """
    if frame is None or frame.size == 0:
        return frame, 0.0, 0

    scene = (mode or "night").strip().lower()
    h0, w0 = frame.shape[:2]
    scale = min(1.0, 960.0 / float(max(h0, w0)))
    if scale < 0.999:
        small = cv2.resize(frame, (int(round(w0 * scale)), int(round(h0 * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = frame.copy()
    h, w = small.shape[:2]

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.8 if scene == "night" else 2.5, tileGridSize=(8, 8)).apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    H, L, S = cv2.split(hls)
    if scene == "rain":
        paint = (((L > 115) & (S < 145)) | ((H >= 8) & (H <= 48) & (S > 25) & (L > 45))).astype(np.uint8) * 255
        top, bottom = 0.50, 0.92
        y_min_frac = 0.60
    else:
        paint = (((L > 105) & (S < 130)) | ((H >= 8) & (H <= 45) & (S > 30) & (L > 45))).astype(np.uint8) * 255
        top, bottom = 0.55, 0.98
        y_min_frac = 0.66

    roi = np.zeros((h, w), dtype=np.uint8)
    pts = np.array([
        [int(0.02 * w), int(bottom * h)],
        [int(0.24 * w), int(top * h)],
        [int(0.76 * w), int(top * h)],
        [int(0.98 * w), int(bottom * h)],
    ], dtype=np.int32)
    cv2.fillPoly(roi, [pts], 255)
    paint = cv2.bitwise_and(paint, roi)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 140)
    edges = cv2.bitwise_and(edges, paint)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=14,
        minLineLength=max(18, int(0.035 * h)),
        maxLineGap=max(20, int(0.040 * h)),
    )

    y_top_draw = int((0.74 if scene == "rain" else 0.74) * h)
    y_bot_draw = int((0.90 if scene == "rain" else 0.90) * h)

    def x_at_y(line, y):
        x1, y1, x2, y2 = [float(v) for v in line]
        if abs(y2 - y1) < 1e-6:
            return None
        return x1 + (x2 - x1) * (float(y) - y1) / (y2 - y1)

    prev_lines = {}
    prev_missed = {}
    if state is not None:
        prev_lines = state.setdefault("challenge_lines", {})
        prev_missed = state.setdefault("challenge_missed", {"left": 0, "right": 0})

    candidates = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0, :]:
            dx = int(x2) - int(x1)
            dy = int(y2) - int(y1)
            if abs(dy) < 10:
                continue
            slope = dx / float(dy)
            if abs(slope) < 0.10 or abs(slope) > 2.2:
                continue
            if max(int(y1), int(y2)) < y_min_frac * h:
                continue
            length = float((dx * dx + dy * dy) ** 0.5)
            xs = np.linspace(x1, x2, 20).astype(np.int32).clip(0, w - 1)
            ys = np.linspace(y1, y2, 20).astype(np.int32).clip(0, h - 1)
            support = float((paint[ys, xs] > 0).mean())
            min_support = 0.30 if scene == "rain" else 0.26
            if support < min_support:
                continue
            yb = max(int(y1), int(y2))
            xb = int(x1) if int(y1) == yb else int(x2)
            side = "left" if xb < 0.52 * w else "right"
            raw_line = np.array([x1, y1, x2, y2], dtype=np.float32)
            xt = x_at_y(raw_line, y_top_draw)
            xb_fixed = x_at_y(raw_line, y_bot_draw)
            if xt is None or xb_fixed is None:
                continue
            if xt < -0.10 * w or xt > 1.10 * w or xb_fixed < -0.10 * w or xb_fixed > 1.10 * w:
                continue
            xt = float(np.clip(xt, 0, w - 1))
            xb_fixed = float(np.clip(xb_fixed, 0, w - 1))
            lean = xb_fixed - xt
            if side == "left":
                if lean > -0.018 * w or xb_fixed > 0.54 * w or xt > 0.66 * w:
                    continue
                target_x = (0.34 if scene == "night" else 0.24) * w
                center_weight = 0.70 if scene == "night" else 0.25
                center_penalty = abs(xb_fixed - target_x)
            else:
                if lean < 0.018 * w or xb_fixed < 0.46 * w or xt < 0.34 * w:
                    continue
                if scene == "night" and xb_fixed > 0.84 * w and xt > 0.66 * w:
                    continue
                target_x = (0.68 if scene == "night" else 0.78) * w
                center_weight = 0.95 if scene == "night" else 0.25
                center_penalty = abs(xb_fixed - target_x)
            anchor_line = np.array([xt, y_top_draw, xb_fixed, y_bot_draw], dtype=np.float32)

            continuity_penalty = 0.0
            if side in prev_lines and prev_missed.get(side, 0) <= 3:
                # Keep the selected Hough segment close to the previous lane.
                # This rejects short reflections/headlights that score well for
                # one frame but appear far from the stabilized lane anchor.
                continuity_penalty = float(np.max(np.abs(anchor_line[[0, 2]] - prev_lines[side][[0, 2]])))
            score = length + 1.0 * yb + 70.0 * support - center_weight * center_penalty - 1.15 * continuity_penalty
            candidates.append((score, side, anchor_line, length))

    selected = []
    for side in ("left", "right"):
        side_candidates = sorted([c for c in candidates if c[1] == side], key=lambda c: c[0], reverse=True)
        if side_candidates:
            selected.append(side_candidates[0])

    if state is not None:
        alpha = 0.90 if scene == "rain" else 0.88
        max_step = (0.030 if scene == "rain" else 0.026) * w
        smoothed = []
        prev = prev_lines
        missed = prev_missed
        selected_by_side = {side: (score, line, length) for score, side, line, length in selected}
        for side in ("left", "right"):
            if side in selected_by_side:
                score, line, length = selected_by_side[side]
                if side in prev:
                    jump = float(np.max(np.abs(line[[0, 2]] - prev[side][[0, 2]]))) / max(float(w), 1.0)
                    if jump > 0.16:
                        line = prev[side].copy()
                        missed[side] = min(missed.get(side, 0) + 1, 8)
                    else:
                        limited = prev[side].copy()
                        limited[[0, 2]] = prev[side][[0, 2]] + np.clip(
                            line[[0, 2]] - prev[side][[0, 2]], -max_step, max_step
                        )
                        limited[[1, 3]] = line[[1, 3]]
                        line = limited
                        line = alpha * prev[side] + (1.0 - alpha) * line
                        missed[side] = 0
                else:
                    missed[side] = 0
                prev[side] = line.copy()
                smoothed.append((score, side, line, length))
            elif side in prev and missed.get(side, 0) < 8:
                missed[side] = missed.get(side, 0) + 1
                keep = max(0.0, 1.0 - missed[side] / 9.0)
                smoothed.append((0.0, side, prev[side].copy(), keep * 0.28 * h))
            else:
                missed[side] = missed.get(side, 0) + 1
        selected = smoothed

    style = (overlay_mode or "colored").strip().lower()
    out = small.copy()
    line_by_side = {side: line for _, side, line, _ in selected}
    fill_pts = None
    if fill_poly and "left" in line_by_side and "right" in line_by_side:
        left = line_by_side["left"]
        right = line_by_side["right"]
        y_fill_top = int(max(left[1], right[1], (0.75 if scene == "rain" else 0.75) * h))
        y_fill_bot = int(min(left[3], right[3], (0.92 if scene == "rain" else 0.91) * h))
        if y_fill_bot > y_fill_top + 8:
            ys = np.linspace(y_fill_top, y_fill_bot, 18, dtype=np.float32)
            left_pts = []
            right_pts = []
            for y in ys:
                xl = x_at_y(left, y)
                xr = x_at_y(right, y)
                if xl is None or xr is None:
                    continue
                xl = float(np.clip(xl, 0, w - 1))
                xr = float(np.clip(xr, 0, w - 1))
                if xr - xl < 0.12 * w or xr - xl > 0.88 * w:
                    continue
                left_pts.append([xl, float(y)])
                right_pts.append([xr, float(y)])
            if len(left_pts) >= 6 and len(right_pts) >= 6:
                fill_pts = np.vstack([np.asarray(left_pts), np.asarray(right_pts)[::-1]]).astype(np.int32)

    total_length = float(sum(float(length) for _, _, _, length in selected))

    if style in {"heatmap", "binary"}:
        mask = np.zeros((h, w), dtype=np.uint8)
        if fill_pts is not None:
            cv2.fillPoly(mask, [fill_pts.reshape(-1, 1, 2)], 120 if style == "heatmap" else 170)
        for _, _side, line, length in selected:
            x1, y1, x2, y2 = np.round(line).astype(int).tolist()
            val = int(np.clip(110 + 145 * (length / max(1.0, 0.32 * h)), 130, 255))
            cv2.line(mask, (x1, y1), (x2, y2), val, max(5, int(0.008 * w)), cv2.LINE_AA)
        if style == "heatmap":
            heat = cv2.GaussianBlur(mask, (0, 0), 2.0)
            heat3 = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
            alpha = (np.clip(heat.astype(np.float32) / 255.0, 0.0, 1.0) * 0.58)[..., None]
            out = np.clip(small.astype(np.float32) * (1.0 - alpha) + heat3.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        else:
            hard = (mask > 45).astype(np.uint8) * 255
            m3 = cv2.cvtColor(hard, cv2.COLOR_GRAY2BGR)
            out = cv2.addWeighted(small, 0.70, m3, 0.30, 0)
        conf = float(np.clip(total_length / max(1.0, 0.42 * h), 0.0, 1.0))
        if scale < 0.999:
            out = cv2.resize(out, (w0, h0), interpolation=cv2.INTER_LINEAR)
        return out, conf, len(selected)

    if fill_pts is not None:
        fill = np.zeros_like(out)
        cv2.fillPoly(fill, [fill_pts.reshape(-1, 1, 2)], (0, 185, 0))
        alpha = 0.16 if scene == "rain" else 0.13
        mask = (fill[:, :, 1] > 0).astype(np.float32)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.2)[..., None] * alpha
        out = np.clip(out.astype(np.float32) * (1.0 - mask) + np.array([0, 185, 0], dtype=np.float32) * mask, 0, 255).astype(np.uint8)

    for _, side, line, length in selected:
        x1, y1, x2, y2 = np.round(line).astype(int).tolist()
        color = (0, 150, 255) if side == "left" else (255, 110, 0)
        cv2.line(out, (x1, y1), (x2, y2), color, max(4, int(0.006 * w)), cv2.LINE_AA)

    conf = float(np.clip(total_length / max(1.0, 0.42 * h), 0.0, 1.0))
    if scale < 0.999:
        out = cv2.resize(out, (w0, h0), interpolation=cv2.INTER_LINEAR)
    return out, conf, len(selected)


class FPSCounter:
    def __init__(self, window: int = 15):
        self._times = []
        self._window = window

    def tick(self) -> float:
        now = time.time()
        self._times.append(now)
        self._times = self._times[-self._window:]
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


def draw_hud(
    frame:      np.ndarray,
    fps:        float,
    confidence: float,
    lane_count: int,
    mode:       str,
) -> np.ndarray:
    out = frame.copy()
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (260, 96), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    font  = cv2.FONT_HERSHEY_SIMPLEX
    white = (230, 230, 230)
    green = (80, 220, 80)
    red   = (80, 80, 220)
    cc    = green if confidence > 0.6 else red
    cv2.putText(out, f"FPS: {fps:5.1f}",       (8, 22), font, 0.55, white, 1, cv2.LINE_AA)
    cv2.putText(out, f"Lanes: {lane_count}",    (8, 44), font, 0.55, white, 1, cv2.LINE_AA)
    cv2.putText(out, f"Conf: {confidence:.2f}", (8, 66), font, 0.55, cc,    1, cv2.LINE_AA)
    cv2.putText(out, f"Mode: {mode}",           (8, 88), font, 0.45, white, 1, cv2.LINE_AA)
    return out
