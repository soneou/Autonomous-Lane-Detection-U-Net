"""
Temporal smoothing & coloured lane rendering for lane detection inference.

ROOT-CAUSE FIX LOG (v4 – stabilized drivable pair and road-mode selection)
═══════════════════════════════════════════════════════════════
The heatmap mode worked because it paints raw probability values directly —
no threshold, no segmentation, no track extraction.  The colored mode was
going through a scanline tracker that had **three compounding bugs** that
made it discard almost every real lane:

  BUG 1 – max_track_gap = row_step*4 = 24 px  (was *4)
    US highway dashes are 3 m long with 9 m gaps.  At any realistic
    driving distance the projected inter-dash gap is 100–800 px, so the
    tracker broke the track at EVERY gap and restarted a new tiny one.
    Each tiny track had fewer points than min_points → discarded.
    FIX: raise to row_step * 20  (~120 px at 720p).

  BUG 2 – min_vspan = max(35, 0.12*H) = 86 px  (was 0.12)
    A 3 m dash at 30 m distance projects to ~70 px vertically.  Anything
    beyond ~20 m was thrown away by this filter even if the track was good.
    FIX: lower to max(15, int(0.03*H))  (~22 px at 720p).

  BUG 3 – _safe_polyline_from_points double-rejected lanes
    • "xspan > 0.70*w" rejected ANY diagonal lane (real lanes cross
      hundreds of pixels horizontally when viewed from a dashcam).
    • "max |dx_step| > 0.18*w" rejected road curves.
    Both checks were there to prevent "crazy extrapolation" but they
    ended up killing perfectly valid lanes.  The cure is to clamp the
    polynomial to the OBSERVED y-span (y_min..y_max) instead of
    extrapolating to the full image, which avoids crazy curves without
    needing these brittle geometric reject checks.
    FIX: remove both checks; clamping already prevents extrapolation.

  BONUS – use connected-component mask directly as fallback
    Instead of the scanline tracker alone, we now also run connected-
    component analysis on the cleaned mask and use the component centrelines
    when the tracker gives a lane count that is lower than the component
    count.  This means the colored mode "sees" the same lane blobs as the
    heatmap mode.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Optional, List, Tuple, Dict, Any


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Probability-map EMA smoother
# ─────────────────────────────────────────────────────────────────────────────

class ProbMapSmoother:
    """Exponential moving average over consecutive probability maps."""

    def __init__(self, alpha: float = 0.55):
        self.alpha = float(alpha)
        self._prev: Optional[np.ndarray] = None

    def reset(self):
        self._prev = None

    def update(self, prob: np.ndarray) -> np.ndarray:
        prob = prob.astype(np.float32, copy=False)
        if self._prev is None or self._prev.shape != prob.shape or self.alpha <= 0:
            self._prev = prob.copy()
            return prob
        smoothed = self.alpha * self._prev + (1.0 - self.alpha) * prob
        self._prev = smoothed.astype(np.float32, copy=False)
        return self._prev


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Per-lane polynomial tracker
# ─────────────────────────────────────────────────────────────────────────────

class LanePolyTracker:
    """
    Fits degree-2 polynomial x = f(y) to each lane and EMA-smooths the
    coefficients across frames for temporal stability.
    """

    def __init__(self, poly_deg: int = 2, ema_alpha: float = 0.50,
                 max_lanes: int = 8):
        self.poly_deg = poly_deg
        self.alpha    = float(ema_alpha)
        self.max_lanes = max_lanes
        self._prev: List[Optional[np.ndarray]] = [None] * max_lanes

    def reset(self):
        self._prev = [None] * self.max_lanes

    def fit_points(self, pts: np.ndarray) -> Optional[np.ndarray]:
        """pts: (N,2) float array with columns [x, y]."""
        if pts is None or len(pts) < max(6, self.poly_deg + 2):
            return None
        xs = pts[:, 0].astype(np.float64)
        ys = pts[:, 1].astype(np.float64)
        if (ys.max() - ys.min()) < 12:
            return None
        try:
            coeffs = np.polyfit(ys, xs, self.poly_deg)
            return coeffs if np.all(np.isfinite(coeffs)) else None
        except Exception:
            return None

    def smooth_poly(self, coeffs: np.ndarray, idx: int) -> np.ndarray:
        slot = idx % self.max_lanes
        prev = self._prev[slot]
        if self.alpha <= 0 or prev is None or prev.shape != coeffs.shape:
            self._prev[slot] = coeffs.copy()
            return coeffs
        sm = self.alpha * prev + (1.0 - self.alpha) * coeffs
        self._prev[slot] = sm
        return sm

    def poly_to_points(
        self,
        coeffs: np.ndarray,
        h: int, w: int,
        y_min: int, y_max: int,
        step: int = 4,
    ) -> np.ndarray:
        """
        Evaluate polynomial ONLY within [y_min, y_max] — the observed span.
        This prevents extrapolation into sky or car hood without needing
        any geometric sanity checks on the polynomial shape.
        """
        y0 = max(0, int(y_min))
        y1 = min(h - 1, int(y_max))
        if y1 <= y0:
            return np.empty((0, 1, 2), dtype=np.int32)
        ys = np.arange(y0, y1 + 1, max(1, step), dtype=np.float64)
        xs = np.polyval(coeffs, ys)
        xs = np.clip(xs, 0, w - 1)
        valid = np.isfinite(xs)
        ys, xs = ys[valid], xs[valid]
        if len(ys) < 2:
            return np.empty((0, 1, 2), dtype=np.int32)
        return np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Morphological clean-up
# ─────────────────────────────────────────────────────────────────────────────

def morphological_cleanup(
    prob: np.ndarray,
    threshold: float = 0.45,
    open_kernel: int = 3,
    close_kernel: int = 9,
) -> np.ndarray:
    """
    Threshold → open (remove isolated noise) → close (fill gaps).
    Uses a tall close kernel to bridge vertical gaps between dashes.
    """
    binary = (prob > threshold).astype(np.uint8)
    if open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (open_kernel, open_kernel))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    if close_kernel > 1:
        # Tall rectangle bridges the gaps between dashed lane markers
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, close_kernel))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    return binary.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Connected-component lane extractor (primary path)
# ─────────────────────────────────────────────────────────────────────────────

LANE_COLORS = [
    (  0, 255, 255),   # cyan
    (  0, 215, 255),   # gold
    (255,   0, 255),   # magenta
    (  0, 220,   0),   # green
    (255, 128,   0),   # orange
    (128, 255, 128),   # light green
    (255, 255,   0),   # yellow
    (  0, 128, 255),   # sky blue
]

# Sample-video style ego-lane colours (BGR): warm/red left boundary, blue right boundary.
EGO_LANE_COLORS = [
    (  0, 110, 255),
    (255, 120,   0),
]

OVERLAY_ALPHA = 0.90
POLYGON_ALPHA = 0.28
LANE_WIDTH_PX = 14

_MIN_BLOB_AREA = 60   # px²  – ignore tiny noise blobs


def _component_lanes(
    clean_mask: np.ndarray,
    prob:       np.ndarray,
    h: int, w: int,
    max_lanes:  int = 8,
) -> List[Dict[str, Any]]:
    """
    Extract per-lane centreline tracks from connected components of the
    cleaned binary mask, using the raw probability map for weighted centroid
    estimation.  This mirrors what the heatmap mode "sees" and is therefore
    the correct primary lane source for the colored mode.
    """
    mask_u8 = (clean_mask > 0).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8)

    y_top = int(0.36 * h)   # ignore sky

    lanes: List[Dict[str, Any]] = []

    for lbl in range(1, n_lbl):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < _MIN_BLOB_AREA:
            continue

        # Pixel coordinates for this component
        ys, xs = np.where(labels == lbl)
        if len(ys) == 0:
            continue

        # Filter sky region
        if np.max(ys) < y_top:
            continue

        # Vertical span check – very relaxed now (BUG-2 fix)
        vspan = float(np.max(ys) - np.min(ys))
        min_vs = max(15, int(0.03 * h))   # ~22 px at 720p  (was 86 px)
        if vspan < min_vs:
            continue

        # Build scanline centreline using prob-weighted x per row
        row_to_wx: Dict[int, List[float]] = {}
        ws = prob[ys, xs].astype(np.float64)
        for y_i, x_i, w_i in zip(ys.tolist(), xs.tolist(), ws.tolist()):
            row_to_wx.setdefault(int(y_i), []).append((float(x_i), max(w_i, 1e-6)))

        pts_list: List[Tuple[float, int]] = []
        for row_y in sorted(row_to_wx):
            pairs  = row_to_wx[row_y]
            xs_r   = np.array([p[0] for p in pairs])
            ws_r   = np.array([p[1] for p in pairs])
            cx     = float(np.dot(xs_r, ws_r) / ws_r.sum())
            pts_list.append((cx, row_y))

        if len(pts_list) < 4:
            continue

        pts  = np.array(pts_list, dtype=np.float32)
        bx   = float(pts[np.argmax(pts[:, 1]), 0])

        lanes.append({
            "label":    int(lbl),
            "points":   pts,
            "bottom_x": bx,
            "mean_x":   float(np.mean(pts[:, 0])),
            "y_min":    int(np.min(pts[:, 1])),
            "y_max":    int(np.max(pts[:, 1])),
            "vspan":    vspan,
        })

    lanes.sort(key=lambda d: d["bottom_x"])
    return lanes[:max_lanes]


def _trim_polyline_bottom_fraction(pts_cv: np.ndarray, fraction: float = 0.70) -> np.ndarray:
    """Keep only the lower `fraction` of a lane polyline's vertical span.

    This shortens overly long displayed lane lines while preserving the useful
    near-field section closest to the vehicle.  It affects visual line drawing
    only; lane detection and drivable-area fill still use the full lane geometry.
    """
    if pts_cv is None or len(pts_cv) < 2:
        return pts_cv
    fraction = float(np.clip(fraction, 0.10, 1.0))
    pts = np.asarray(pts_cv, dtype=np.int32).reshape(-1, 2)
    y_min = float(np.min(pts[:, 1])); y_max = float(np.max(pts[:, 1]))
    if y_max <= y_min + 1:
        return pts_cv
    y_keep_min = y_max - fraction * (y_max - y_min)
    pts = pts[pts[:, 1] >= y_keep_min]
    if len(pts) < 2:
        pts = np.asarray(pts_cv, dtype=np.int32).reshape(-1, 2)[-2:]
    return pts.reshape(-1, 1, 2).astype(np.int32)


def _smooth_poly_draw(
    pts:     np.ndarray,
    tracker: LanePolyTracker,
    idx:     int,
    h: int, w: int,
    draw_fraction: float = 0.70,
) -> np.ndarray:
    """
    Fit + EMA-smooth a polynomial through the centreline points,
    evaluate it only within the OBSERVED y-span (no extrapolation),
    and fall back to the raw centreline points if fitting fails.

    BUG-3 FIX: no xspan or max|dx| rejection — those checks were
    killing real diagonal lanes.  Clamping to y_min..y_max is enough.
    """
    # Sort by y for a clean polyline
    raw = pts[np.argsort(pts[:, 1])].astype(np.int32).reshape(-1, 1, 2)

    coeffs = tracker.fit_points(pts)
    if coeffs is None:
        return raw

    coeffs  = tracker.smooth_poly(coeffs, idx)
    y_min   = int(pts[:, 1].min())
    y_max   = int(pts[:, 1].max())
    # Extend slightly toward the vehicle so curved lanes do not stop too early,
    # but do not extend upward into the horizon/sky.
    y_max_draw = min(h - 1, max(y_max, int(0.96 * h)))
    polypt  = tracker.poly_to_points(coeffs, h, w, y_min, y_max_draw, step=4)
    drawpt = polypt if len(polypt) >= 2 else raw
    return _trim_polyline_bottom_fraction(drawpt, draw_fraction)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Scanline tracker  (kept as secondary fallback)
# ─────────────────────────────────────────────────────────────────────────────

def _horizontal_runs(row: np.ndarray) -> List[Tuple[int, int]]:
    row = (row > 0).astype(np.uint8)
    pad = np.concatenate(([0], row, [0]))
    d   = np.diff(pad)
    s   = np.where(d ==  1)[0]
    e   = np.where(d == -1)[0] - 1
    return [(int(a), int(b)) for a, b in zip(s, e) if b >= a]


def _smooth_centreline(pts: np.ndarray, window: int = 7) -> np.ndarray:
    if pts is None or len(pts) < 3:
        return pts
    pts = pts[np.argsort(pts[:, 1])].astype(np.float32)
    if len(pts) >= window:
        kern   = np.ones(window) / window
        pad    = window // 2
        xs_pad = np.pad(pts[:, 0], (pad, pad), mode="edge")
        pts[:, 0] = np.convolve(xs_pad, kern, mode="valid")
    return pts.astype(np.int32)


def _scanline_lanes(
    mask: np.ndarray,
    prob: np.ndarray,
    h: int, w: int,
    max_lanes: int = 8,
) -> List[Dict[str, Any]]:
    """
    Bottom-up scanline tracker with FIXED gap tolerance.
    Used as a fallback when the component extractor finds fewer lanes.
    """
    mask_u8   = (mask > 0).astype(np.uint8)
    y_top     = int(0.36 * h)
    row_step  = max(3, h // 200)               # ~3-4 px per step at 720p
    max_rw    = max(20, int(0.09 * w))
    max_dx    = max(32, int(0.06 * w))
    # BUG-1 FIX: raise gap from row_step*4 → row_step*20
    max_gap   = row_step * 20                  # ~72 px at 720p, bridges dash gaps
    min_pts   = max(4, int((h - y_top) / (row_step * 15)))
    # BUG-2 FIX: min_vspan from 0.12*h → 0.03*h
    min_vspan = max(15, int(0.03 * h))

    tracks: List[Dict] = []

    for y in range(h - 1, y_top, -row_step):
        y0   = max(y_top, y - row_step + 1)
        band = mask_u8[y0:y + 1, :]
        if band.size == 0:
            continue
        row = (band.max(axis=0) > 0).astype(np.uint8)

        pb   = prob[y0:y + 1, :]
        cy   = int((y0 + y) / 2)
        centers: List[Tuple[float, float]] = []
        for s, e in _horizontal_runs(row):
            if (e - s + 1) > max_rw:
                continue
            pb_col = pb[:, s:e + 1].max(axis=0).astype(np.float64)
            w_sum  = pb_col.sum()
            cx     = float(np.dot(pb_col, np.arange(s, e + 1)) / w_sum) \
                     if w_sum > 1e-9 else (s + e) / 2.0
            centers.append((cx, float(e - s + 1)))

        if not centers:
            continue

        used = set()
        for cx, rw in sorted(centers):
            best_i, best_d = None, float("inf")
            for i, tr in enumerate(tracks):
                if i in used or not tr["pts"]:
                    continue
                lx, ly = tr["pts"][-1]
                if abs(ly - cy) > max_gap:     # BUG-1 fix in action
                    continue
                # Slope-predicted x
                pred = lx
                if len(tr["pts"]) >= 2:
                    px2, py2 = tr["pts"][-2]
                    dy = float(ly - py2)
                    if abs(dy) > 1e-3:
                        slope = np.clip((lx - px2) / dy, -3.0, 3.0)
                        pred  = lx + slope * float(cy - ly)
                d = abs(cx - pred)
                if d < best_d and d <= max_dx:
                    best_d, best_i = d, i

            if best_i is None:
                tracks.append({"pts": [(cx, cy)], "rw": [rw]})
            else:
                tracks[best_i]["pts"].append((cx, cy))
                tracks[best_i]["rw"].append(rw)
                used.add(best_i)

    lanes: List[Dict] = []
    for tr in tracks:
        pts = np.array(tr["pts"], dtype=np.float32)
        if len(pts) < min_pts:
            continue
        vspan = float(pts[:, 1].max() - pts[:, 1].min())
        if vspan < min_vspan:                  # BUG-2 fix in action
            continue
        pts   = _smooth_centreline(pts.astype(np.int32), window=7)
        bx    = float(pts[np.argmax(pts[:, 1]), 0])
        lanes.append({
            "points":   pts,
            "bottom_x": bx,
            "mean_x":   float(pts[:, 0].mean()),
            "y_min":    int(pts[:, 1].min()),
            "y_max":    int(pts[:, 1].max()),
            "vspan":    vspan,
        })

    lanes.sort(key=lambda d: d["bottom_x"])
    return lanes[:max_lanes]


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Drivable-area polygon fill
# ─────────────────────────────────────────────────────────────────────────────

def _lane_points_array(lane: Dict[str, Any]) -> Optional[np.ndarray]:
    pts = lane.get("points") if isinstance(lane, dict) else None
    if pts is None:
        return None
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 2:
        return None
    pts = pts[np.argsort(pts[:, 1])]
    # Drop duplicate y rows for stable interpolation/polyfit.
    _, idx = np.unique(pts[:, 1].astype(np.int32), return_index=True)
    pts = pts[np.sort(idx)]
    return pts if len(pts) >= 2 else None


def _lane_x_at_y(lane: Dict[str, Any], y: float, w: int, max_extra: float = 160.0) -> Optional[float]:
    """Robustly estimate a lane centre x-coordinate at image row y."""
    pts = _lane_points_array(lane)
    if pts is None:
        return None
    ys = pts[:, 1].astype(np.float64)
    xs = pts[:, 0].astype(np.float64)
    y = float(y)

    # Reliable path: interpolate inside the observed y-span.
    if ys.min() <= y <= ys.max() and len(np.unique(ys.astype(np.int32))) >= 2:
        x = float(np.interp(y, ys, xs))
        return float(np.clip(x, 0, w - 1)) if np.isfinite(x) else None

    # Controlled extrapolation for polygon fill down to the hood/bottom.
    if y < ys.min() - max_extra or y > ys.max() + max_extra:
        return None
    deg = 2 if len(pts) >= 6 and (ys.max() - ys.min()) > 40 else 1
    try:
        coeff = np.polyfit(ys, xs, deg)
        x = float(np.polyval(coeff, y))
        return float(np.clip(x, 0, w - 1)) if np.isfinite(x) else None
    except Exception:
        # Linear endpoint extrapolation fallback.
        if y > ys.max():
            x1, y1 = xs[-2], ys[-2]
            x2, y2 = xs[-1], ys[-1]
        else:
            x1, y1 = xs[0], ys[0]
            x2, y2 = xs[1], ys[1]
        dy = max(abs(y2 - y1), 1.0)
        x = x2 + (x2 - x1) / dy * (y - y2)
        return float(np.clip(x, 0, w - 1)) if np.isfinite(x) else None


def _lane_y_bounds(lane: Dict[str, Any]) -> Tuple[int, int]:
    pts = _lane_points_array(lane)
    if pts is None:
        return (0, 0)
    return int(np.min(pts[:, 1])), int(np.max(pts[:, 1]))


class LanePairSmoother:
    """Temporal smoother for the selected LEFT/RIGHT drivable boundary pair.

    v4 adds this because smoothing each detected component independently is not
    enough: the selected pair can jump between the yellow centreline, road edge,
    and dashed markers.  This class samples the selected pair on a fixed set of
    perspective rows, smooths those x-positions through time, and returns a
    virtual pair used by both the green fill and the colored boundary lines.
    """

    def __init__(self, alpha: float = 0.72, rows: int = 46):
        self.alpha = float(np.clip(alpha, 0.0, 0.95))
        self.rows = int(max(16, rows))
        self.prev_left: Optional[np.ndarray] = None
        self.prev_right: Optional[np.ndarray] = None
        self.prev_width: Optional[float] = None
        self.prev_center: Optional[float] = None
        self.lost = 0

    def reset(self):
        self.prev_left = None
        self.prev_right = None
        self.prev_width = None
        self.prev_center = None
        self.lost = 0

    @staticmethod
    def _fill_missing(ys: np.ndarray, xs: np.ndarray) -> Optional[np.ndarray]:
        xs = np.asarray(xs, dtype=np.float32)
        valid = np.isfinite(xs)
        if int(valid.sum()) < max(8, int(0.35 * len(xs))):
            return None
        if valid.all():
            return xs
        return np.interp(ys, ys[valid], xs[valid]).astype(np.float32)

    def update(self, pair: List[Dict[str, Any]], h: int, w: int) -> List[Dict[str, Any]]:
        if len(pair) < 2 or h <= 1 or w <= 1:
            self.lost += 1
            return pair

        # Sort by lower-image x, because some selectors can return [right,left]
        y_anchor = int(0.92 * h)
        sortable = []
        for ln in pair[:2]:
            x = _lane_x_at_y(ln, y_anchor, w, max_extra=0.45 * h)
            if x is None:
                x = float(ln.get("bottom_x", ln.get("mean_x", 0.0)))
            sortable.append((x, ln))
        sortable.sort(key=lambda t: t[0])
        left, right = sortable[0][1], sortable[1][1]

        ly0, ly1 = _lane_y_bounds(left)
        ry0, ry1 = _lane_y_bounds(right)
        observed_top = min(ly0, ry0)
        observed_bottom = max(ly1, ry1)
        # Use a fixed perspective row range so the top/apex does not jump.
        y0 = int(np.clip(min(observed_top, 0.54 * h), 0.34 * h, 0.58 * h))
        y1 = int(np.clip(max(observed_bottom, 0.965 * h), 0.82 * h, h - 1))
        if y1 - y0 < 0.18 * h:
            self.lost += 1
            return [left, right]

        ys = np.linspace(y0, y1, self.rows).astype(np.float32)
        xl = np.array([_lane_x_at_y(left, float(y), w, max_extra=0.52 * h) for y in ys], dtype=np.float32)
        xr = np.array([_lane_x_at_y(right, float(y), w, max_extra=0.52 * h) for y in ys], dtype=np.float32)
        xl = self._fill_missing(ys, xl)
        xr = self._fill_missing(ys, xr)
        if xl is None or xr is None:
            self.lost += 1
            return [left, right]

        xl = np.clip(xl, 0, w - 1)
        xr = np.clip(xr, 0, w - 1)
        sep = xr - xl
        valid = np.isfinite(sep) & (sep > 0.055 * w) & (sep < 0.96 * w)
        if int(valid.sum()) < max(10, int(0.40 * len(valid))):
            self.lost += 1
            return [left, right]

        # Interpolate over rows with invalid separation instead of making a jump.
        if not valid.all():
            xl = np.interp(ys, ys[valid], xl[valid]).astype(np.float32)
            xr = np.interp(ys, ys[valid], xr[valid]).astype(np.float32)
            sep = xr - xl

        bottom_width = float(sep[-1])
        bottom_center = float(0.5 * (xl[-1] + xr[-1]))
        if bottom_width < 0.08 * w or bottom_width > 0.95 * w:
            self.lost += 1
            return [left, right]

        # Dynamic EMA: strong smoothing for small flicker, faster correction for
        # real camera/lane changes, and reset after several bad frames.
        use_prev = self.prev_left is not None and self.prev_right is not None and self.prev_left.shape == xl.shape
        if use_prev and self.lost < 4:
            center_shift = abs(bottom_center - float(self.prev_center or bottom_center)) / float(w)
            width_shift = abs(bottom_width - float(self.prev_width or bottom_width)) / float(w)
            # If the pair changes a little, smooth heavily. If it changes a lot,
            # respond faster but still suppress one-frame spikes.
            if center_shift > 0.24 or width_shift > 0.28:
                a = min(self.alpha, 0.42)
            elif center_shift > 0.11 or width_shift > 0.14:
                a = min(max(self.alpha, 0.55), 0.68)
            else:
                a = self.alpha
            xl = (a * self.prev_left + (1.0 - a) * xl).astype(np.float32)
            xr = (a * self.prev_right + (1.0 - a) * xr).astype(np.float32)
            # Preserve left/right order after smoothing.
            min_sep = 0.045 * w
            bad = xr <= xl + min_sep
            if bad.any():
                mid = 0.5 * (xl[bad] + xr[bad])
                xl[bad] = mid - 0.5 * min_sep
                xr[bad] = mid + 0.5 * min_sep

        self.prev_left = xl.copy()
        self.prev_right = xr.copy()
        self.prev_width = float(xr[-1] - xl[-1])
        self.prev_center = float(0.5 * (xr[-1] + xl[-1]))
        self.lost = 0

        left_lane = {
            "points": np.stack([xl, ys], axis=1).astype(np.float32),
            "bottom_x": float(xl[-1]),
            "mean_x": float(np.mean(xl)),
            "y_min": int(ys[0]),
            "y_max": int(ys[-1]),
            "vspan": float(ys[-1] - ys[0]),
            "virtual": True,
        }
        right_lane = {
            "points": np.stack([xr, ys], axis=1).astype(np.float32),
            "bottom_x": float(xr[-1]),
            "mean_x": float(np.mean(xr)),
            "y_min": int(ys[0]),
            "y_max": int(ys[-1]),
            "vspan": float(ys[-1] - ys[0]),
            "virtual": True,
        }
        return [left_lane, right_lane]


def _drivable_fill(
    out:   np.ndarray,
    lanes: List[Dict[str, Any]],
    alpha: float,
    display_length: float = 0.70,
    match_lane_length: bool = True,
    bottom_limit: Optional[float] = None,
) -> np.ndarray:
    """
    Fill the drivable polygon BETWEEN THE SAME VISIBLE LANE SEGMENTS.

    v5 fix:
      • Removes the v4 single-apex/tent polygon that could look unnatural on
        curves.
      • Uses the same lower `display_length` fraction as the rendered lane
        lines, so the green area stops where the visible lane lines stop.
      • Keeps the v2-style lane pair geometry because it was more stable on the
        user's sample videos.
    """
    if len(lanes) < 2:
        return out
    h, w = out.shape[:2]
    display_length = float(np.clip(display_length, 0.10, 1.0))

    # Sort using x near the lower road area, not by label/order.
    y_ref = int(0.92 * h)
    lane_pair = []
    for lane in lanes[:2]:
        x = _lane_x_at_y(lane, y_ref, w, max_extra=0.24 * h)
        if x is None:
            x = float(lane.get("bottom_x", lane.get("mean_x", 0.0)))
        lane_pair.append((x, lane))
    lane_pair.sort(key=lambda t: t[0])
    left, right = lane_pair[0][1], lane_pair[1][1]

    ly0, ly1 = _lane_y_bounds(left)
    ry0, ry1 = _lane_y_bounds(right)
    if ly1 <= ly0 or ry1 <= ry0:
        return out

    # v2-stable base range: do not create an artificial apex.  The polygon
    # should be formed only by rows where both selected boundaries can be
    # estimated.  Then make its visible length match the line drawing.
    raw_top = max(int(0.40 * h), min(max(ly0, ry0), int(0.68 * h)))
    raw_bottom_obs = max(min(max(ly1, ry1), h - 1), int(0.72 * h))
    y_bottom = min(h - 1, max(raw_bottom_obs, int(0.965 * h)))
    if bottom_limit is not None:
        # Rain/motorcycle clips often contain a handlebar/dashboard at the
        # bottom. Stop the fill before that foreground object instead of
        # covering it with green.
        y_bottom = min(y_bottom, int(float(np.clip(bottom_limit, 0.62, 1.0)) * h))
    if match_lane_length:
        y_top = int(round(y_bottom - display_length * (y_bottom - raw_top)))
        y_top = int(np.clip(y_top, raw_top, y_bottom - max(12, int(0.10 * h))))
    else:
        y_top = raw_top
    if y_bottom - y_top < int(0.12 * h):
        return out

    ys = np.linspace(y_top, y_bottom, num=max(18, int((y_bottom - y_top) / 7)))
    left_pts, right_pts = [], []
    for y in ys:
        xl = _lane_x_at_y(left, y, w, max_extra=0.26 * h)
        xr = _lane_x_at_y(right, y, w, max_extra=0.26 * h)
        if xl is None or xr is None or xr <= xl:
            continue
        sep = xr - xl
        if sep < 0.045 * w or sep > 0.92 * w:
            continue
        left_pts.append([xl, y])
        right_pts.append([xr, y])

    if len(left_pts) < 8 or len(right_pts) < 8:
        return out

    lp = np.asarray(left_pts, dtype=np.float32)
    rp = np.asarray(right_pts, dtype=np.float32)

    # Smooth only the x-coordinates lightly along rows; this removes zig-zag
    # polygon edges without changing the selected pair or creating a new apex.
    def smooth_x(arr: np.ndarray) -> np.ndarray:
        if len(arr) < 7:
            return arr
        out_arr = arr.copy()
        k = np.array([1, 2, 3, 2, 1], dtype=np.float32)
        k /= k.sum()
        pad = len(k) // 2
        xs = np.pad(out_arr[:, 0], (pad, pad), mode="edge")
        out_arr[:, 0] = np.convolve(xs, k, mode="valid")
        return out_arr

    lp = smooth_x(lp)
    rp = smooth_x(rp)

    # Polygon order: left boundary down -> right boundary up.  This makes the
    # fill a true trapezoid/curved quadrilateral matching the visible lane length.
    poly = np.vstack([lp, rp[::-1]]).astype(np.int32)

    fill = np.zeros_like(out)
    cv2.fillPoly(fill, [poly.reshape(-1, 1, 2)], (0, 185, 0))
    if (fill > 0).sum() < 600:
        return out

    # A tiny blur on the mask edge makes the top boundary less harsh without
    # extending it past the lane line length.
    mask = (fill[:, :, 1] > 0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.2, sigmaY=1.2)
    mask = np.clip(mask * float(alpha), 0.0, 0.55)[..., None]
    green = np.array([0, 185, 0], dtype=np.float32).reshape(1, 1, 3)
    out_f = out.astype(np.float32)
    return np.clip(out_f * (1.0 - mask) + green * mask, 0, 255).astype(np.uint8)

# ─────────────────────────────────────────────────────────────────────────────
# 7.  Lane-selection and soft rendering helpers
# ─────────────────────────────────────────────────────────────────────────────

def _normalise_lane_display(mode: str) -> str:
    mode = (mode or "all").strip().lower().replace("-", "_").replace(" ", "_")
    if mode in {"drive", "driving", "ego", "ego_lane", "drive_lane", "driving_lane", "two", "two_lanes"}:
        return "driving"
    if mode in {"road", "drivable", "drivable_area", "full_road", "road_area", "outer"}:
        return "road"
    return "all"


def _select_driving_lanes(
    lanes: List[Dict[str, Any]],
    w: int,
    h: Optional[int] = None,
    anchor_x: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Select the two lane boundaries that enclose the ego/drivable lane.

    This is pair-scored instead of simply taking the closest left/right line.
    It handles 2-line roads, multi-lane highways, dashed markings, and cases
    where the camera is slightly off-centre.  The best pair should:
      • bracket the vehicle anchor near the lower image,
      • have plausible lane width,
      • overlap vertically enough to form a polygon,
      • keep its centre close to the vehicle anchor,
      • preferably converge toward the top like real road perspective.
    """
    if not lanes:
        return []
    if len(lanes) <= 2:
        return sorted(list(lanes), key=lambda d: float(d.get("bottom_x", d.get("mean_x", 0.0))))

    lanes_sorted = sorted(lanes, key=lambda d: float(d.get("bottom_x", d.get("mean_x", 0.0))))
    if h is None:
        y_maxs = []
        for ln in lanes_sorted:
            pts = _lane_points_array(ln)
            if pts is not None:
                y_maxs.append(float(np.max(pts[:, 1])))
        h = int(max(y_maxs) + 1) if y_maxs else 720
    h = max(int(h), 1)
    anchor = float(anchor_x) if anchor_x is not None else 0.50 * float(w)

    y_bottom = int(0.92 * h)
    y_mid    = int(0.76 * h)
    y_top    = int(0.60 * h)
    y_refs   = [y_bottom, y_mid, y_top]

    best_pair = None
    best_score = -1e9

    for i in range(len(lanes_sorted)):
        for j in range(i + 1, len(lanes_sorted)):
            li, rj = lanes_sorted[i], lanes_sorted[j]
            vals = []
            for y in y_refs:
                xl = _lane_x_at_y(li, y, w, max_extra=0.24 * h)
                xr = _lane_x_at_y(rj, y, w, max_extra=0.24 * h)
                if xl is None or xr is None or xr <= xl:
                    continue
                vals.append((float(y), xl, xr, xr - xl, 0.5 * (xl + xr)))
            if len(vals) < 2:
                continue

            widths = np.array([v[3] for v in vals], dtype=np.float32)
            centers = np.array([v[4] for v in vals], dtype=np.float32)
            width_bottom = float(widths[0])
            width_med = float(np.median(widths))
            if width_med < 0.10 * w or width_med > 0.88 * w:
                continue

            # Lower image should contain the car/ego anchor.
            xb_l, xb_r = vals[0][1], vals[0][2]
            contains_anchor = (xb_l + 0.015 * w) <= anchor <= (xb_r - 0.015 * w)

            center_err = abs(float(np.median(centers)) - anchor) / float(w)
            # Typical dashcam ego lane occupies ~28–62% of image width near bottom.
            width_target = 0.42 * float(w)
            width_err = abs(width_bottom - width_target) / float(w)

            li_y0, li_y1 = _lane_y_bounds(li)
            rj_y0, rj_y1 = _lane_y_bounds(rj)
            overlap = max(0, min(li_y1, rj_y1) - max(li_y0, rj_y0)) / float(h)
            reach = (max(li_y1, rj_y1) / float(h))

            # Perspective: the pair usually becomes narrower toward the horizon.
            perspective_bonus = 0.0
            if len(widths) >= 3 and widths[-1] <= widths[0] * 1.15:
                perspective_bonus = 0.55

            # Prefer immediate boundaries around the anchor, but do not require it.
            pair_score = (
                (4.0 if contains_anchor else -1.3)
                - 3.0 * center_err
                - 1.1 * width_err
                + 2.0 * min(overlap, 0.45)
                + 0.8 * min(reach, 1.0)
                + perspective_bonus
            )

            # Penalise very wide outer-road pairs if there is a more local pair.
            if width_bottom > 0.72 * w:
                pair_score -= 0.8

            if pair_score > best_score:
                best_score = pair_score
                best_pair = [li, rj]

    if best_pair is not None:
        return best_pair

    # Fallback: nearest valid left/right around the anchor at the bottom.
    left_candidates, right_candidates = [], []
    for ln in lanes_sorted:
        x = _lane_x_at_y(ln, y_bottom, w, max_extra=0.24 * h)
        if x is None:
            x = float(ln.get("bottom_x", ln.get("mean_x", 0.0)))
        if x < anchor:
            left_candidates.append((abs(anchor - x), ln))
        elif x > anchor:
            right_candidates.append((abs(x - anchor), ln))
    if left_candidates and right_candidates:
        return [min(left_candidates, key=lambda t: t[0])[1], min(right_candidates, key=lambda t: t[0])[1]]

    closest = sorted(lanes_sorted, key=lambda d: abs(float(d.get("bottom_x", d.get("mean_x", 0.0))) - anchor))[:2]
    return sorted(closest, key=lambda d: float(d.get("bottom_x", d.get("mean_x", 0.0))))


def _select_road_lanes(
    lanes: List[Dict[str, Any]],
    w: int,
    h: Optional[int] = None,
    anchor_x: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Select outer/wider drivable-road boundaries around the vehicle anchor.

    v4 improvement: after scoring all lane pairs, try to expand from a local
    ego-lane pair to farther outer-left / outer-right boundaries when those
    boundaries are geometrically plausible.  This reduces the common failure
    where the yellow centreline is used as the left road boundary even though a
    farther-left road/lane edge exists.
    """
    if not lanes:
        return []
    if len(lanes) <= 2:
        return sorted(list(lanes), key=lambda d: float(d.get("bottom_x", d.get("mean_x", 0.0))))

    lanes_sorted = sorted(lanes, key=lambda d: float(d.get("bottom_x", d.get("mean_x", 0.0))))
    if h is None:
        y_maxs = []
        for ln in lanes_sorted:
            pts = _lane_points_array(ln)
            if pts is not None:
                y_maxs.append(float(np.max(pts[:, 1])))
        h = int(max(y_maxs) + 1) if y_maxs else 720
    h = max(int(h), 1)
    anchor = float(anchor_x) if anchor_x is not None else 0.50 * float(w)

    y_refs = [int(0.94 * h), int(0.82 * h), int(0.66 * h), int(0.54 * h)]

    def pair_features(li, rj):
        vals = []
        for y in y_refs:
            xl = _lane_x_at_y(li, y, w, max_extra=0.34 * h)
            xr = _lane_x_at_y(rj, y, w, max_extra=0.34 * h)
            if xl is None or xr is None or xr <= xl:
                continue
            vals.append((float(y), xl, xr, xr - xl, 0.5 * (xl + xr)))
        if len(vals) < 2:
            return None
        widths = np.array([v[3] for v in vals], dtype=np.float32)
        centers = np.array([v[4] for v in vals], dtype=np.float32)
        width_bottom = float(widths[0])
        width_med = float(np.median(widths))
        if width_med < 0.12 * w or width_med > 0.97 * w:
            return None
        xb_l, xb_r = vals[0][1], vals[0][2]
        contains_anchor = (xb_l + 0.005 * w) <= anchor <= (xb_r - 0.005 * w)
        center_err = abs(float(np.median(centers)) - anchor) / float(w)
        li_y0, li_y1 = _lane_y_bounds(li)
        rj_y0, rj_y1 = _lane_y_bounds(rj)
        overlap = max(0, min(li_y1, rj_y1) - max(li_y0, rj_y0)) / float(h)
        reach = max(li_y1, rj_y1) / float(h)
        top_width = float(widths[-1])
        perspective_ok = top_width <= width_bottom * 1.28 or top_width < 0.48 * w
        return {
            "vals": vals,
            "widths": widths,
            "width_bottom": width_bottom,
            "width_med": width_med,
            "contains_anchor": contains_anchor,
            "center_err": center_err,
            "overlap": overlap,
            "reach": reach,
            "perspective_ok": perspective_ok,
        }

    best_pair = None
    best_feat = None
    best_score = -1e9
    for i in range(len(lanes_sorted)):
        for j in range(i + 1, len(lanes_sorted)):
            feat = pair_features(lanes_sorted[i], lanes_sorted[j])
            if feat is None:
                continue
            # Wide enough for road area, but not guardrails/extreme frame edges.
            width_bonus = min(feat["width_bottom"] / max(1.0, 0.72 * w), 1.0)
            perspective_bonus = 0.55 if feat["perspective_ok"] else -0.35
            pair_score = (
                (3.8 if feat["contains_anchor"] else -1.8)
                + 3.0 * width_bonus
                - 1.15 * feat["center_err"]
                + 2.0 * min(feat["overlap"], 0.55)
                + 0.9 * min(feat["reach"], 1.0)
                + perspective_bonus
            )
            if feat["width_bottom"] > 0.94 * w:
                pair_score -= 2.8
            # Very narrow pairs are probably ego-lane centerline pairs, not full road.
            if feat["width_bottom"] < 0.30 * w:
                pair_score -= 1.1
            if pair_score > best_score:
                best_score = pair_score
                best_pair = [lanes_sorted[i], lanes_sorted[j]]
                best_feat = feat

    if best_pair is None:
        return _select_driving_lanes(lanes_sorted, w, h, anchor)

    # Try to expand to farther outer boundaries while preserving plausibility.
    left, right = best_pair
    feat_current = best_feat

    def try_replace_left(cur_left, cur_right, cur_feat):
        x_cur = _lane_x_at_y(cur_left, y_refs[0], w, max_extra=0.34 * h)
        if x_cur is None:
            x_cur = float(cur_left.get("bottom_x", cur_left.get("mean_x", 0.0)))
        best = (cur_left, cur_feat, 0.0)
        for cand in lanes_sorted:
            if cand is cur_left or cand is cur_right:
                continue
            x_c = _lane_x_at_y(cand, y_refs[0], w, max_extra=0.34 * h)
            if x_c is None:
                x_c = float(cand.get("bottom_x", cand.get("mean_x", 0.0)))
            # Candidate must be meaningfully farther left.
            if x_c > x_cur - 0.075 * w:
                continue
            feat = pair_features(cand, cur_right)
            if feat is None or not feat["contains_anchor"]:
                continue
            if feat["width_bottom"] > 0.95 * w or feat["width_bottom"] < cur_feat["width_bottom"] + 0.07 * w:
                continue
            if feat["overlap"] < 0.12 or feat["reach"] < 0.58:
                continue
            bonus = (feat["width_bottom"] - cur_feat["width_bottom"]) / float(w) + 0.45 * feat["overlap"] - 0.35 * feat["center_err"]
            if bonus > best[2]:
                best = (cand, feat, bonus)
        return best[0], best[1]

    def try_replace_right(cur_left, cur_right, cur_feat):
        x_cur = _lane_x_at_y(cur_right, y_refs[0], w, max_extra=0.34 * h)
        if x_cur is None:
            x_cur = float(cur_right.get("bottom_x", cur_right.get("mean_x", 0.0)))
        best = (cur_right, cur_feat, 0.0)
        for cand in lanes_sorted:
            if cand is cur_left or cand is cur_right:
                continue
            x_c = _lane_x_at_y(cand, y_refs[0], w, max_extra=0.34 * h)
            if x_c is None:
                x_c = float(cand.get("bottom_x", cand.get("mean_x", 0.0)))
            if x_c < x_cur + 0.075 * w:
                continue
            feat = pair_features(cur_left, cand)
            if feat is None or not feat["contains_anchor"]:
                continue
            if feat["width_bottom"] > 0.95 * w or feat["width_bottom"] < cur_feat["width_bottom"] + 0.07 * w:
                continue
            if feat["overlap"] < 0.12 or feat["reach"] < 0.58:
                continue
            bonus = (feat["width_bottom"] - cur_feat["width_bottom"]) / float(w) + 0.45 * feat["overlap"] - 0.35 * feat["center_err"]
            if bonus > best[2]:
                best = (cand, feat, bonus)
        return best[0], best[1]

    left, feat_current = try_replace_left(left, right, feat_current)
    right, feat_current = try_replace_right(left, right, feat_current)
    return sorted([left, right], key=lambda d: float(d.get("bottom_x", d.get("mean_x", 0.0))))


def _select_display_lanes(
    lanes: List[Dict[str, Any]],
    mode: str,
    w: int,
    h: Optional[int] = None,
) -> List[Dict[str, Any]]:
    mode = _normalise_lane_display(mode)
    if mode == "driving":
        return _select_driving_lanes(lanes, w, h)
    if mode == "road":
        return _select_road_lanes(lanes, w, h)
    return list(lanes)


def _lane_label_set(lanes: List[Dict[str, Any]]) -> set:
    return {int(ln["label"]) for ln in lanes if "label" in ln and ln["label"] is not None}


def _rain_pair_is_plausible(lanes: List[Dict[str, Any]], h: int, w: int) -> bool:
    """Reject rain-mode single/center artifacts such as trucks, wipers, and spray."""
    if len(lanes) < 2:
        return False
    y_refs = [int(0.82 * h), int(0.74 * h), int(0.64 * h)]
    widths = []
    centers = []
    for y in y_refs:
        xl = _lane_x_at_y(lanes[0], y, w, max_extra=0.30 * h)
        xr = _lane_x_at_y(lanes[1], y, w, max_extra=0.30 * h)
        if xl is None or xr is None or xr <= xl:
            continue
        widths.append(float(xr - xl))
        centers.append(float(0.5 * (xl + xr)))
    if len(widths) < 2:
        return False
    bottom_width = widths[0]
    if bottom_width < 0.18 * w or bottom_width > 0.92 * w:
        return False
    center = float(np.median(centers))
    if abs(center - 0.50 * w) > 0.28 * w:
        return False
    y0_l, y1_l = _lane_y_bounds(lanes[0])
    y0_r, y1_r = _lane_y_bounds(lanes[1])
    overlap = max(0, min(y1_l, y1_r) - max(y0_l, y0_r)) / float(max(h, 1))
    return overlap >= 0.10


def _blend_soft_mask(
    out_float: np.ndarray,
    soft: np.ndarray,
    color: Tuple[int, int, int],
    alpha_scale: float,
) -> np.ndarray:
    """Alpha-blend a colour with a soft [0,1] lane mask."""
    if soft is None or soft.size == 0:
        return out_float
    soft = np.clip(soft.astype(np.float32, copy=False), 0.0, 1.0)
    if float(soft.max()) <= 1e-6:
        return out_float
    a = np.clip(soft * float(alpha_scale), 0.0, 0.95)[..., None]
    color_arr = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    return out_float * (1.0 - a) + color_arr * a


def _probability_alpha(
    prob: np.ndarray,
    threshold: float,
    gamma: float = 0.72,
    sigma: float = 1.35,
) -> np.ndarray:
    """
    Convert the same probability map used by heatmap mode into a soft opacity map.

    This is the key fix for coloured mode: it no longer depends on a hard binary
    lane mask for the visual result.  Weak-but-real lane probabilities that are
    visible in heatmap remain visible as translucent colour.
    """
    prob = np.clip(prob.astype(np.float32, copy=False), 0.0, 1.0)
    low = max(0.035, min(0.30, float(threshold) * 0.45))
    denom = max(1.0 - low, 1e-6)
    alpha = np.clip((prob - low) / denom, 0.0, 1.0)
    # gamma < 1 keeps medium confidence lanes visible without saturating noise
    alpha = np.power(alpha, float(gamma)).astype(np.float32)
    if sigma > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(alpha, 0.0, 1.0)


def _paint_components_from_heatmap(
    prob: np.ndarray,
    threshold: float,
    min_area: int,
) -> Tuple[np.ndarray, List[int], np.ndarray]:
    """
    Build colour regions from a LOW threshold of the heatmap probability map.

    Detection/counting can still use the normal threshold, but coloured drawing
    should follow the same heatmap evidence.  Therefore this mask is intentionally
    more permissive and vertically closed to preserve dashed lane markings.
    """
    paint_thr = max(0.055, min(0.42, float(threshold) * 0.50))
    paint_mask = morphological_cleanup(prob, paint_thr, open_kernel=2, close_kernel=35)
    # Slight vertical dilation makes dashed lane evidence continuous without
    # spreading sideways into neighbouring lanes.
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
    paint_mask = cv2.dilate((paint_mask > 0).astype(np.uint8), k, iterations=1)
    n_lbl, labels, stats, cents = cv2.connectedComponentsWithStats(paint_mask.astype(np.uint8), connectivity=8)
    comps = []
    h, w = prob.shape[:2]
    y_top = int(0.33 * h)
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < max(25, int(min_area * 0.45)):
            continue
        ys = np.where(labels == lbl)[0]
        if ys.size == 0 or int(ys.max()) < y_top:
            continue
        comps.append(lbl)
    comps.sort(key=lambda lbl: float(cents[lbl][0]))
    return labels, comps, cents


def _component_feather_mask(
    labels: np.ndarray,
    lbl: int,
    sigma: float = 3.2,
) -> np.ndarray:
    """Return a soft, feathered component support mask in [0, 1]."""
    support = (labels == int(lbl)).astype(np.float32)
    if support.max() <= 0:
        return support
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    support = cv2.dilate(support, k, iterations=1)
    if sigma > 0:
        support = cv2.GaussianBlur(support, (0, 0), sigmaX=sigma, sigmaY=sigma)
    mx = float(support.max())
    if mx > 1e-6:
        support = support / mx
    return np.clip(support, 0.0, 1.0)


def _soft_component_mask(
    labels: np.ndarray,
    lbl: int,
    prob: np.ndarray,
    threshold: float,
    sigma: float = 2.5,
) -> np.ndarray:
    """
    Backward-compatible helper: use the smoothed probability map as opacity,
    clipped to one component and feathered.  New coloured mode uses the lower
    threshold heatmap component helper above.
    """
    alpha = _probability_alpha(prob, threshold, sigma=1.0)
    support = _component_feather_mask(labels, int(lbl), sigma=sigma)
    return np.clip(alpha * support, 0.0, 1.0)


def _soft_polyline_mask(
    pts_cv: np.ndarray,
    h: int,
    w: int,
    thickness: int,
    sigma: float = 1.25,
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if pts_cv is None or len(pts_cv) < 2:
        return mask.astype(np.float32)
    cv2.polylines(mask, [pts_cv], False, 255, thickness=max(1, int(thickness)), lineType=cv2.LINE_AA)
    soft = mask.astype(np.float32) / 255.0
    if sigma > 0:
        soft = cv2.GaussianBlur(soft, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(soft, 0.0, 1.0)


def _lanes_to_keep_mask(
    lanes: List[Dict[str, Any]],
    h: int,
    w: int,
    thickness: int,
) -> np.ndarray:
    """Rasterise selected lane centrelines into a soft keep-mask."""
    keep = np.zeros((h, w), dtype=np.float32)
    for lane in lanes:
        pts = lane.get("points")
        if pts is None or len(pts) < 2:
            continue
        pts_cv = pts[np.argsort(pts[:, 1])].astype(np.int32).reshape(-1, 1, 2)
        keep = np.maximum(keep, _soft_polyline_mask(pts_cv, h, w, thickness=thickness, sigma=3.0))
    return np.clip(keep, 0.0, 1.0)

# ─────────────────────────────────────────────────────────────────────────────
# 8.  High-level LaneTracker
# ─────────────────────────────────────────────────────────────────────────────

class LaneTracker:
    """
    Per-frame pipeline:
        raw_prob  →  EMA  →  morph clean
                                 ├─ heatmap: soft probability paint
                                 ├─ binary:  clean threshold mask
                                 └─ colored: soft per-lane probability blend

    `lane_display="all"` renders every detected lane.
    `lane_display="driving"` renders the two ego-lane boundaries around the car.
    `lane_display="road"` renders the wider outer drivable-road boundaries when
    they are available, avoiding the yellow centreline as the left boundary.
    """

    def __init__(
        self,
        prob_ema_alpha: float = 0.75,
        poly_ema_alpha: float = 0.70,
        threshold:      float = 0.40,
        min_lane_area:  int   = 60,
        lane_width_px:  int   = LANE_WIDTH_PX,
        overlay_alpha:  float = OVERLAY_ALPHA,
        polygon_alpha:  float = POLYGON_ALPHA,
        fill_poly:      bool  = True,
        overlay_mode:   str   = "colored",
        lane_display:   str   = "all",
        display_length: float = 0.70,
        pair_ema_alpha: float = 0.0,
        fill_match_lines: bool = True,
        scene_mode: str = "auto",
    ):
        self.prob_smoother = ProbMapSmoother(alpha=prob_ema_alpha)
        self.poly_tracker  = LanePolyTracker(ema_alpha=poly_ema_alpha)
        self.pair_smoother = LanePairSmoother(alpha=pair_ema_alpha)
        self.threshold     = float(threshold)
        self.min_lane_area = int(min_lane_area)
        self.lane_width    = int(lane_width_px)
        self.overlay_alpha = float(overlay_alpha)
        self.polygon_alpha = float(polygon_alpha)
        self.fill_poly     = bool(fill_poly)
        self.overlay_mode  = overlay_mode
        self.lane_display  = _normalise_lane_display(lane_display)
        self.display_length = float(np.clip(display_length, 0.10, 1.0))
        self.pair_ema_alpha = float(pair_ema_alpha)
        self.fill_match_lines = bool(fill_match_lines)
        self.scene_mode = (scene_mode or "auto").strip().lower()
        self.is_night = self.scene_mode == "night"
        self.is_rain = self.scene_mode == "rain"

    def reset(self):
        self.prob_smoother.reset()
        self.poly_tracker.reset()
        self.pair_smoother.reset()

    def process(
        self,
        frame:    np.ndarray,
        raw_prob: np.ndarray,
    ) -> Tuple[np.ndarray, float, int]:
        """
        Args:
            frame    : BGR image  (H, W, 3)
            raw_prob : float32 probability map  (H, W)  ∈ [0, 1]
        Returns:
            (annotated_frame, mean_confidence, n_lanes_detected)
        """
        h, w = frame.shape[:2]

        if raw_prob.shape != (h, w):
            raw_prob = cv2.resize(raw_prob, (w, h), interpolation=cv2.INTER_LINEAR)
        raw_prob = np.clip(raw_prob.astype(np.float32, copy=False), 0.0, 1.0)

        # ── 1. Temporal EMA on probability map ────────────────────────────────
        prob = self.prob_smoother.update(raw_prob)
        prob = cv2.GaussianBlur(prob, (0, 0), sigmaX=0.85, sigmaY=0.85)
        prob = np.clip(prob, 0.0, 1.0)

        # ── 2. Confidence metric ──────────────────────────────────────────────
        above     = prob > self.threshold
        mean_conf = float(prob[above].mean()) if above.any() else 0.0

        # ── 3. Shared morphology and component extraction ─────────────────────
        if self.is_night:
            # Night: keep broken/dim lane segments, connect dashes vertically,
            # and rely on the night ROI/refinement to suppress sky/glare noise.
            clean = morphological_cleanup(prob, self.threshold, open_kernel=2, close_kernel=29)
        elif self.is_rain:
            # Rain/fog: wet lane markings are broken and low-contrast, but the
            # bottom foreground should already be suppressed by rain refinement.
            clean = morphological_cleanup(prob, self.threshold, open_kernel=2, close_kernel=33)
        else:
            clean = morphological_cleanup(prob, self.threshold, open_kernel=3, close_kernel=21)
        mask_u8 = (clean > 0).astype(np.uint8)
        n_lbl, labels, stats, cents = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)

        comps = [lbl for lbl in range(1, n_lbl)
                 if stats[lbl, cv2.CC_STAT_AREA] >= self.min_lane_area]
        comps.sort(key=lambda lbl: float(cents[lbl][0]))

        # Separate, lower-threshold paint regions derived directly from the
        # heatmap probability.  Colored mode uses this so it matches heatmap
        # coverage instead of the stricter binary detection mask.
        paint_labels, paint_comps, _paint_cents = _paint_components_from_heatmap(
            prob, self.threshold, self.min_lane_area
        )

        component_lanes = _component_lanes(clean, prob, h, w, max_lanes=8)
        scanline_lanes  = _scanline_lanes(clean, prob, h, w, max_lanes=8)

        # Components are best for soft probability colouring; scanline tracks are
        # better for deciding the ego-lane pair because they group dashed lane
        # markings into continuous left/right tracks.
        lanes = component_lanes if len(component_lanes) > 0 else scanline_lanes
        line_lanes = scanline_lanes if len(scanline_lanes) >= 2 else lanes

        all_lane_count = max(len(component_lanes), len(scanline_lanes), len(comps), len(paint_comps))

        # The user-facing switch only changes what is displayed; detection count
        # still reports all lane objects found.
        display_lanes = _select_display_lanes(line_lanes, self.lane_display, w, h)
        display_labels = _lane_label_set(display_lanes)
        display_keep = _lanes_to_keep_mask(display_lanes, h, w, thickness=max(8, int(self.lane_width * 1.35))) \
                       if self.lane_display in {"driving", "road"} and display_lanes else None

        if self.lane_display in {"driving", "road"} and display_labels:
            display_comps = [lbl for lbl in comps if int(lbl) in display_labels]
        elif self.lane_display in {"driving", "road"} and display_lanes:
            display_comps = []
        else:
            display_comps = comps

        # ── 4. Heatmap mode ──────────────────────────────────────────────────
        if self.overlay_mode == "heatmap":
            show_prob = prob
            if self.lane_display in {"driving", "road"}:
                if display_labels:
                    keep = np.isin(labels, list(display_labels)).astype(np.float32)
                else:
                    keep = display_keep if display_keep is not None else np.zeros_like(prob, dtype=np.float32)
                show_prob = prob * keep
            hmap  = (np.clip(show_prob, 0.0, 1.0) * 255).astype(np.uint8)
            hmap3 = cv2.applyColorMap(hmap, cv2.COLORMAP_JET)
            a     = min(self.overlay_alpha, 0.55)
            out   = cv2.addWeighted(frame, 1.0 - a, hmap3, a, 0)
            return out, mean_conf, all_lane_count

        # ── 5. Binary mode ───────────────────────────────────────────────────
        if self.overlay_mode == "binary":
            show_mask = mask_u8
            if self.lane_display in {"driving", "road"}:
                if display_labels:
                    show_mask = np.isin(labels, list(display_labels)).astype(np.uint8)
                else:
                    keep = display_keep if display_keep is not None else np.zeros_like(prob, dtype=np.float32)
                    show_mask = ((mask_u8 > 0) & (keep > 0.05)).astype(np.uint8)
            m3  = cv2.cvtColor((show_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            out = cv2.addWeighted(frame, 0.70, m3, 0.30, 0)
            return out, mean_conf, all_lane_count

        # ── 6. Colored mode: draw COLOUR FROM THE HEATMAP ─────────────────────
        # This mode intentionally uses the same smoothed probability map as
        # heatmap mode.  Colour is only a visual tint; opacity and coverage come
        # from probability, not from hard polylines or binary blobs.
        out_float = frame.astype(np.float32)
        heat_alpha = _probability_alpha(
            prob, self.threshold,
            gamma=0.58 if self.is_night else 0.62 if self.is_rain else 0.70,
            sigma=1.20 if self.is_night else 1.25 if self.is_rain else 1.55,
        )

        # Optional drivable fill should use the selected display pair.
        # Driving = ego lane. Road = wider drivable-road boundaries. All = road
        # pair for the fill while still rendering all lane markings.
        if self.lane_display in {"driving", "road"}:
            fill_lanes = _select_display_lanes(display_lanes, self.lane_display, w, h) if len(display_lanes) >= 2 else list(display_lanes)
        else:
            fill_lanes = _select_road_lanes(line_lanes, w, h) if len(line_lanes) >= 2 else (
                _select_road_lanes(lanes, w, h) if len(lanes) >= 2 else []
            )

        # v5: by default keep v2-style pair geometry because it was more stable
        # on the user's sample.  Pair smoothing is still available when
        # --pair-ema > 0, but it is not forced because virtual-pair smoothing
        # caused tent-shaped fills in v4.
        selected_pair = list(fill_lanes[:2]) if len(fill_lanes) >= 2 else []
        if len(selected_pair) >= 2 and self.pair_ema_alpha > 0.001:
            selected_pair = self.pair_smoother.update(selected_pair, h, w)
        if (self.is_rain or self.is_night) and not _rain_pair_is_plausible(selected_pair, h, w):
            selected_pair = []
            display_keep = None

        if self.fill_poly and len(selected_pair) >= 2:
            fill_alpha = min(max(self.polygon_alpha, 0.17 if self.is_night else 0.18 if self.is_rain else 0.24),
                             0.24 if self.is_night else 0.23 if self.is_rain else 0.35)
            out_float = _drivable_fill(
                out_float.astype(np.uint8),
                selected_pair[:2],
                fill_alpha,
                display_length=self.display_length,
                match_lane_length=self.fill_match_lines,
                bottom_limit=0.86 if self.is_rain else None,
            ).astype(np.float32)

        if self.lane_display in {"driving", "road"}:
            # Show only the selected two boundaries.  Colour opacity has a small
            # support-floor so dashed/curved lanes do not disappear when model
            # probability is weak for a few frames.
            if self.is_rain or self.is_night:
                selected = selected_pair
            else:
                selected = selected_pair if len(selected_pair) >= 2 else (_select_display_lanes(display_lanes, self.lane_display, w, h) if len(display_lanes) >= 2 else list(display_lanes))
            if selected:
                for idx, lane in enumerate(selected[:2]):
                    pts_cv = _smooth_poly_draw(lane["points"], self.poly_tracker, idx, h, w, self.display_length)
                    if self.is_rain and len(pts_cv) >= 2:
                        # Do not draw lane support into the motorcycle/dashboard
                        # foreground on rainy rider clips.
                        pts_cv = pts_cv[pts_cv[:, 0, 1] <= int(0.88 * h)]
                    if len(pts_cv) < 2:
                        continue
                    support = _soft_polyline_mask(
                        pts_cv, h, w,
                        thickness=max(10 if self.is_night else 10 if self.is_rain else 15, int(self.lane_width * (1.20 if (self.is_night or self.is_rain) else 2.05))),
                        sigma=1.9 if self.is_night else 2.1 if self.is_rain else 3.1,
                    )
                    soft_floor = 0.34 if self.is_night else 0.30 if self.is_rain else 0.36
                    soft = np.maximum(np.clip(heat_alpha * support, 0.0, 1.0), support * soft_floor)
                    color = EGO_LANE_COLORS[idx % len(EGO_LANE_COLORS)]
                    out_float = _blend_soft_mask(out_float, soft, color, alpha_scale=min(self.overlay_alpha, 0.82))
            elif display_keep is not None:
                # Fallback: if lane extraction is weak but heatmap has evidence,
                # tint the selected keep region directly.
                soft = np.clip(heat_alpha * display_keep, 0.0, 1.0)
                out_float = _blend_soft_mask(out_float, soft, LANE_COLORS[0], alpha_scale=min(self.overlay_alpha, 0.70 if self.is_night else 0.65))
        else:
            # All-lanes mode: split the heatmap evidence into left-to-right colour
            # regions, but each pixel opacity remains the soft probability value.
            if paint_comps:
                for idx, lbl in enumerate(paint_comps[:len(LANE_COLORS)]):
                    support = _component_feather_mask(paint_labels, int(lbl), sigma=3.4)
                    soft = np.clip(heat_alpha * support, 0.0, 1.0)
                    color = LANE_COLORS[idx % len(LANE_COLORS)]
                    out_float = _blend_soft_mask(out_float, soft, color, alpha_scale=min(self.overlay_alpha, 0.62))
            else:
                # Last-resort visual path: if connected components fail, still show
                # the heatmap evidence as a single smooth coloured probability map.
                out_float = _blend_soft_mask(out_float, heat_alpha, LANE_COLORS[0], alpha_scale=min(self.overlay_alpha, 0.55))

        out = np.clip(out_float, 0, 255).astype(np.uint8)
        return out, mean_conf, all_lane_count

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _count_blobs(binary: np.ndarray, min_area: int = 60) -> int:
        b = (binary > 0).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        return sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area)


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compatibility shims
# ─────────────────────────────────────────────────────────────────────────────

def _smooth_centerline_points(pts, window=7):
    return _smooth_centreline(pts, window)

def _extract_scanline_lanes(mask, h, w, max_lanes=8):
    prob = mask.astype(np.float32)
    return _scanline_lanes(mask, prob, h, w, max_lanes)

def _draw_mask_fallback(layer, mask, color=LANE_COLORS[0]):
    m = (mask > 0).astype(np.uint8)
    layer[m > 0] = color
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 60)

def _draw_raw_lane(canvas, lane_mask, color, thickness):
    lanes = _scanline_lanes(lane_mask, lane_mask.astype(np.float32),
                            lane_mask.shape[0], lane_mask.shape[1], 1)
    if lanes:
        pts = lanes[0]["points"][np.argsort(lanes[0]["points"][:, 1])].reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, color,
                      thickness=thickness, lineType=cv2.LINE_AA)
