"""
Lane Detection Web App — Modern White UI
=========================================
Run:  streamlit run streamlit/app.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tempfile, time, base64
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

from models.unet.unet import AttentionUNet
from utils.overlay import (
    auto_enhance, draw_hud, FPSCounter,
    effective_threshold_for_scene, effective_display_length_for_scene,
    cv_fusion_weight_for_scene, refine_night_probability, refine_rain_probability,
    challenge_cv_overlay,
)
from utils.smoothing import LaneTracker

cv2.setUseOptimized(True)
try:
    cv2.setNumThreads(max(1, min(4, os.cpu_count() or 1)))
except Exception:
    pass

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Lane Vision — AI Lane Detection",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Modern White CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    color: #1a1a2e;
}

/* Force white background everywhere */
.stApp {
    background: #ffffff !important;
}
[data-testid="stAppViewContainer"] {
    background: #ffffff !important;
}
[data-testid="stHeader"] {
    background: #ffffff !important;
    border-bottom: 1px solid #e8ecf0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #f8fafc !important;
    border-right: 1px solid #e2e8f0 !important;
}
[data-testid="stSidebar"] * {
    color: #374151 !important;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stTextInput label {
    color: #6b7280 !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* ── Hero header ── */
.hero-block {
    background: linear-gradient(135deg, #1e3a5f 0%, #0f6292 50%, #1a7abf 100%);
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    color: white;
}
.hero-block h1 {
    font-size: 2.4rem;
    font-weight: 800;
    margin: 0 0 0.5rem 0;
    color: white !important;
    letter-spacing: -0.02em;
}
.hero-block p {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.85);
    margin: 0;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 20px;
    padding: 0.2rem 0.85rem;
    font-size: 0.8rem;
    font-weight: 600;
    color: white;
    margin-right: 0.5rem;
    margin-top: 1rem;
}

/* ── Cards ── */
.card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.card-title {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6b7280;
    margin-bottom: 0.35rem;
}
.card-value {
    font-size: 2rem;
    font-weight: 800;
    color: #1e3a5f;
    line-height: 1;
}
.card-sub {
    font-size: 0.78rem;
    color: #9ca3af;
    margin-top: 0.2rem;
}

/* ── Metric row ── */
.metric-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin: 1.5rem 0;
}

/* ── Section titles ── */
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #1e3a5f;
    margin: 1.5rem 0 0.75rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid #e2e8f0;
}

/* ── Status pills ── */
.pill {
    display: inline-block;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-size: 0.78rem;
    font-weight: 600;
}
.pill-green  { background: #d1fae5; color: #065f46; }
.pill-blue   { background: #dbeafe; color: #1e40af; }
.pill-orange { background: #fef3c7; color: #92400e; }
.pill-red    { background: #fee2e2; color: #991b1b; }

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    border: 2px dashed #cbd5e1 !important;
    border-radius: 12px !important;
    background: #f8fafc !important;
    transition: all 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #0f6292 !important;
    background: #eff6ff !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1e3a5f, #0f6292) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 2rem !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.01em;
    box-shadow: 0 2px 8px rgba(15,98,146,0.3) !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(15,98,146,0.4) !important;
}

/* ── Download button ── */
.stDownloadButton > button {
    background: #f0fdf4 !important;
    color: #065f46 !important;
    border: 2px solid #86efac !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}
.stDownloadButton > button:hover {
    background: #dcfce7 !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 2px solid #e2e8f0 !important;
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    color: #6b7280 !important;
    font-weight: 600 !important;
    padding: 0.75rem 1.5rem !important;
    border-radius: 0 !important;
}
.stTabs [aria-selected="true"] {
    color: #0f6292 !important;
    border-bottom: 3px solid #0f6292 !important;
    background: transparent !important;
}

/* ── Progress bar ── */
.stProgress > div > div {
    background: linear-gradient(90deg, #0f6292, #1a7abf) !important;
    border-radius: 4px !important;
}

/* ── Info / Warning boxes ── */
.stAlert {
    border-radius: 10px !important;
    border: none !important;
}

/* ── Images ── */
[data-testid="stImage"] img {
    border-radius: 10px !important;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08) !important;
}

/* ── Sliders ── */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #0f6292 !important;
}
.stSlider [data-baseweb="slider"] div[data-testid="stTickBar"] {
    background: #0f6292 !important;
}



/* ── Force hyperparameter / control widgets to stay white ── */
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] .stNumberInput input,
[data-testid="stSidebar"] textarea {
    background: #ffffff !important;
    color: #1e293b !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] div[data-baseweb="input"] > div,
[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #1e293b !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] div[data-baseweb="select"] span,
[data-testid="stSidebar"] div[data-baseweb="select"] svg,
[data-testid="stSidebar"] div[data-baseweb="input"] input {
    color: #1e293b !important;
    fill: #1e293b !important;
}
[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="menu"] ul,
[data-baseweb="menu"] li,
[role="listbox"],
[role="option"] {
    background: #ffffff !important;
    color: #1e293b !important;
}
[role="option"]:hover,
[data-baseweb="menu"] li:hover {
    background: #eff6ff !important;
    color: #0f172a !important;
}
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] > div {
    background: #e5e7eb !important;
}
[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #0f6292 !important;
    border: 2px solid #ffffff !important;
    box-shadow: 0 1px 4px rgba(15, 98, 146, 0.35) !important;
}
[data-testid="stSidebar"] .stToggle,
[data-testid="stSidebar"] .stCheckbox,
[data-testid="stSidebar"] .stSlider,
[data-testid="stSidebar"] .stSelectbox,
[data-testid="stSidebar"] .stTextInput {
    background: transparent !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}


/* Extra hard override for BaseWeb controls when browser/OS dark mode is active */
.stSelectbox [data-baseweb="select"],
.stSelectbox [data-baseweb="select"] > div,
.stSelectbox [role="combobox"],
.stTextInput [data-baseweb="input"],
.stTextInput [data-baseweb="input"] > div,
.stTextInput input {
    background-color: #ffffff !important;
    color: #1e293b !important;
    border-color: #cbd5e1 !important;
}
.stSelectbox [data-baseweb="select"] *,
.stTextInput [data-baseweb="input"] * {
    color: #1e293b !important;
    -webkit-text-fill-color: #1e293b !important;
}
.stSelectbox svg {
    fill: #475569 !important;
}

/* ── Hide streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Constants ────────────────────────────────────────────────────────────────
WEIGHTS_DEFAULT = "lane_model.pth"
MODEL_H, MODEL_W = 192, 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ─── Model helpers ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model(weights_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model  = AttentionUNet().to(device)
    try:
        sd = torch.load(weights_path, map_location=device, weights_only=True)
        if "model" in sd:
            sd = sd["model"]
        model.load_state_dict(sd)
        model.eval()
        if device.type == "cuda":
            model.half()
        return model, device, True, None
    except Exception as e:
        return None, device, False, str(e)


def preprocess(frame: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (MODEL_W, MODEL_H))
    img = rgb.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()


def infer_scene_mode(selected_mode: str, filename: str = "", sample_frame: np.ndarray = None) -> str:
    """Resolve sidebar auto mode to a concrete processing mode."""
    selected = (selected_mode or "auto").strip().lower()
    if selected != "auto":
        return selected

    name = (filename or "").lower()
    if any(token in name for token in ("night", "dark", "seoul")):
        return "night"
    if any(token in name for token in ("rain", "wet", "fog", "storm")):
        return "rain"

    if sample_frame is None or sample_frame.size == 0:
        return "auto"

    small = cv2.resize(sample_frame, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mean_luma = float(gray.mean())
    bright_frac = float((gray > 220).mean())
    sat_mean = float(hsv[:, :, 1].mean())
    edge_density = float((cv2.Canny(gray, 45, 135) > 0).mean())

    if mean_luma < 55 and bright_frac < 0.045:
        return "night"
    if mean_luma > 75 and sat_mean < 70 and edge_density < 0.070:
        return "rain"
    return "auto"


def challenge_runtime_settings(mode: str, prob_ema: float, poly_ema: float,
                               pair_ema: float, process_every: int,
                               render_scale: float):
    """Use smoother, less jumpy runtime settings for night/rain clips."""
    if mode == "night":
        return max(prob_ema, 0.78), max(poly_ema, 0.72), max(pair_ema, 0.55), min(process_every, 2), max(render_scale, 0.40)
    if mode == "rain":
        return max(prob_ema, 0.82), max(poly_ema, 0.76), max(pair_ema, 0.62), min(process_every, 2), max(render_scale, 0.45)
    return prob_ema, poly_ema, pair_ema, process_every, render_scale


def safe_threshold_for_mode(threshold: float, mode: str, selected_mode: str = "auto") -> float:
    """Avoid massive false fills when auto mode is used with very low thresholds."""
    th = effective_threshold_for_scene(threshold, mode)
    if selected_mode == "auto":
        if mode == "rain":
            return max(th, 0.32)
        if mode == "night":
            return max(th, 0.26)
        return max(th, 0.34)
    return th


def classical_lane_mask(frame: np.ndarray, night: bool = False, rain: bool = False) -> np.ndarray:
    """CV assist/fallback mask for white/yellow lane markings."""
    h, w = MODEL_H, MODEL_W
    small = cv2.resize(frame, (w, h))

    hls = cv2.cvtColor(small, cv2.COLOR_BGR2HLS)
    H, L, S = cv2.split(hls)
    if night:
        white = ((L > 92) & (S < 178)).astype(np.uint8)
        yellow = ((H >= 7) & (H <= 52) & (S > 24) & (L > 36)).astype(np.uint8)
    elif rain:
        white = ((L > 112) & (S < 155)).astype(np.uint8)
        yellow = ((H >= 9) & (H <= 48) & (S > 28) & (L > 48)).astype(np.uint8)
    else:
        white = ((L > 178) & (S < 105)).astype(np.uint8)
        yellow = ((H >= 12) & (H <= 42) & (S > 55) & (L > 65)).astype(np.uint8)
    color_mask = ((white | yellow) * 255).astype(np.uint8)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0 if night else 2.8 if rain else 2.5, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if night:
        med = float(np.median(blur))
        lo = int(max(18, 0.55 * med))
        hi = int(min(160, max(55, 1.55 * med)))
        edges = cv2.Canny(blur, lo, hi)
    elif rain:
        med = float(np.median(blur))
        lo = int(max(22, 0.52 * med))
        hi = int(min(175, max(70, 1.55 * med)))
        edges = cv2.Canny(blur, lo, hi)
    else:
        edges = cv2.Canny(blur, 45, 145)

    roi = np.zeros((h, w), dtype=np.uint8)
    if night:
        pts = np.array([
            [int(0.03*w), h-1],
            [int(0.34*w), int(0.40*h)],
            [int(0.66*w), int(0.40*h)],
            [int(0.97*w), h-1],
        ], dtype=np.int32)
    elif rain:
        pts = np.array([
            [int(0.00*w), int(0.89*h)],
            [int(0.24*w), int(0.31*h)],
            [int(0.76*w), int(0.31*h)],
            [int(1.00*w), int(0.89*h)],
        ], dtype=np.int32)
    else:
        pts = np.array([
            [int(0.03*w), h-1],
            [int(0.39*w), int(0.52*h)],
            [int(0.61*w), int(0.52*h)],
            [int(0.97*w), h-1],
        ], dtype=np.int32)
    cv2.fillPoly(roi, [pts], 255)
    edges = cv2.bitwise_and(edges, roi)
    color_mask = cv2.bitwise_and(color_mask, roi)

    candidate = cv2.bitwise_or(edges, color_mask)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7 if rain else 5)),
                                 iterations=1)
    if night:
        hough_threshold, min_frac, gap_frac = 18, 0.042, 0.12
    elif rain:
        hough_threshold, min_frac, gap_frac = 22, 0.050, 0.10
    else:
        hough_threshold, min_frac, gap_frac = 34, 0.080, 0.055
    lines = cv2.HoughLinesP(candidate, 1, np.pi/180, hough_threshold,
                            minLineLength=max(14 if night else 22 if rain else 28, int(min_frac*h)),
                            maxLineGap=max(32 if night else 26 if rain else 18, int(gap_frac*h)))
    mask = np.zeros((h, w), dtype=np.float32)
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0, :]:
            dy = int(y2) - int(y1)
            dx = int(x2) - int(x1)
            if abs(dy) < 12:
                continue
            slope = dx / float(dy)
            if abs(slope) > (3.4 if rain else 3.2) or abs(slope) < 0.08:
                continue
            y_mid = 0.5 * (int(y1) + int(y2))
            if rain:
                if y_mid < 0.30 * h or y_mid > 0.91 * h:
                    continue
            elif y_mid < (0.38 if night else 0.50) * h:
                continue
            cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)),
                     1.0, max(6 if (night or rain) else 5, int(0.014*w)))
    color_soft = cv2.GaussianBlur((color_mask > 0).astype(np.float32), (0, 0), 1.25 if night else 1.10 if rain else 1.2)
    mask = np.maximum(mask, (0.42 if night else 0.34 if rain else 0.55) * color_soft)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.10 if rain else 1.15)
    return np.clip(mask, 0.0, 1.0)

def get_raw_prob(frame, model, device, challenge_mode, hybrid_cv=True):
    night = (challenge_mode == "night")
    rain = (challenge_mode == "rain")
    enhanced = auto_enhance(frame, mode=challenge_mode)
    cv_weight = cv_fusion_weight_for_scene(challenge_mode)
    if model is not None:
        x = preprocess(enhanced).to(device)
        if device.type == "cuda":
            x = x.half()
        with torch.no_grad():
            logit = model(x)
            prob = torch.sigmoid(logit)[0, 0].cpu().numpy()
        if hybrid_cv:
            cv_prob = classical_lane_mask(enhanced, night=night, rain=rain)
            prob = np.maximum(prob, cv_weight * cv_prob)
        if night:
            prob = refine_night_probability(enhanced, prob)
        elif rain:
            prob = refine_rain_probability(enhanced, prob)
        return prob
    else:
        prob = classical_lane_mask(enhanced, night=night, rain=rain)
        if night:
            prob = refine_night_probability(enhanced, prob)
        elif rain:
            prob = refine_rain_probability(enhanced, prob)
        return prob


def process_video(input_path, output_path, model, device,
                  challenge_mode, threshold, overlay_mode, lane_display,
                  prob_ema, poly_ema, pair_ema, fill_poly, hybrid_cv,
                  display_length, show_hud, process_every, render_scale,
                  progress_bar, status_text, threshold_is_effective=False):
    cap    = cv2.VideoCapture(input_path)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (orig_w, orig_h))

    # Night scene uses safe internal defaults only when Scene mode = night.
    # Other scene modes keep the exact sidebar values.
    effective_threshold = float(threshold) if threshold_is_effective else effective_threshold_for_scene(threshold, challenge_mode)
    effective_display_length = effective_display_length_for_scene(display_length, challenge_mode)

    tracker = LaneTracker(
        prob_ema_alpha=prob_ema,
        poly_ema_alpha=poly_ema,
        threshold=effective_threshold,
        fill_poly=fill_poly,
        overlay_mode=overlay_mode,
        lane_display=lane_display,
        display_length=effective_display_length,
        pair_ema_alpha=pair_ema,
        fill_match_lines=True,
        scene_mode=challenge_mode,
    )
    fps_counter = FPSCounter()
    confs, lane_counts = [], []
    frame_idx = 0
    process_every = max(1, int(process_every))
    render_scale = float(np.clip(render_scale, 0.20, 1.0))
    last_raw_prob = None
    challenge_state = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if challenge_mode in {"night", "rain"}:
            oh, ow = frame.shape[:2]
            if render_scale < 0.999:
                scale = max(render_scale, 320.0 / max(ow, 1), 180.0 / max(oh, 1))
                proc_w = max(1, int(round(ow * scale)))
                proc_h = max(1, int(round(oh * scale)))
                proc_frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            else:
                proc_frame = frame
            annotated, conf, n_lanes = challenge_cv_overlay(
                proc_frame,
                challenge_mode,
                challenge_state,
                fill_poly=fill_poly,
                overlay_mode=overlay_mode,
            )
            fps_now = fps_counter.tick()
            if show_hud:
                annotated = draw_hud(annotated, fps_now, conf, n_lanes, "CV")
            if annotated.shape[:2] != (orig_h, orig_w):
                annotated = cv2.resize(annotated, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            writer.write(annotated)
            confs.append(conf)
            lane_counts.append(n_lanes)
            frame_idx += 1
            if frame_idx % 5 == 0:
                pct = frame_idx / max(total, 1)
                progress_bar.progress(min(pct, 1.0))
                status_text.markdown(
                    f"<small>Processing <b>{frame_idx}</b> / {total} frames "
                    f"({pct*100:.0f}%) &nbsp;Â·&nbsp; {fps_now:.1f} FPS</small>",
                    unsafe_allow_html=True,
                )
            continue

        run_inference = last_raw_prob is None or (frame_idx % process_every == 0)
        if run_inference:
            last_raw_prob = get_raw_prob(frame, model, device, challenge_mode, hybrid_cv=hybrid_cv)
        raw_prob = last_raw_prob

        oh, ow = frame.shape[:2]
        if render_scale < 0.999:
            scale = max(render_scale, 320.0 / max(ow, 1), 180.0 / max(oh, 1))
            proc_w = max(1, int(round(ow * scale)))
            proc_h = max(1, int(round(oh * scale)))
            proc_frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            prob_full = cv2.resize(raw_prob, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
        else:
            proc_frame = frame
            prob_full = cv2.resize(raw_prob, (ow, oh), interpolation=cv2.INTER_LINEAR)

        annotated, conf, n_lanes = tracker.process(proc_frame, prob_full)
        fps_now   = fps_counter.tick()
        if show_hud:
            annotated = draw_hud(annotated, fps_now, conf, n_lanes,
                                 "DL" if model else "CV")

        if annotated.shape[:2] != (orig_h, orig_w):
            annotated = cv2.resize(annotated, (orig_w, orig_h))

        writer.write(annotated)
        confs.append(conf)
        lane_counts.append(n_lanes)
        frame_idx += 1

        if frame_idx % 5 == 0:
            pct = frame_idx / max(total, 1)
            progress_bar.progress(min(pct, 1.0))
            elapsed_est = frame_idx / max(fps_now, 1) if fps_now > 0 else 0
            status_text.markdown(
                f"<small>Processing <b>{frame_idx}</b> / {total} frames "
                f"({pct*100:.0f}%) &nbsp;·&nbsp; {fps_now:.1f} FPS</small>",
                unsafe_allow_html=True,
            )

    cap.release()
    writer.release()
    progress_bar.progress(1.0)

    return {
        "total_frames":    frame_idx,
        "avg_confidence":  float(np.mean(confs))      if confs       else 0.0,
        "avg_lanes":       float(np.mean(lane_counts)) if lane_counts else 0.0,
        "max_lanes":       int(max(lane_counts))       if lane_counts else 0,
        "fps":             fps,
        "resolution":      f"{orig_w}×{orig_h}",
    }


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 0.5rem 0;">
        <div style="font-size:1.4rem;font-weight:800;color:#1e3a5f;letter-spacing:-0.02em;">
            🛣️ Lane Vision
        </div>
        <div style="font-size:0.78rem;color:#6b7280;margin-top:2px;">
            AI-powered lane detection
        </div>
    </div>
    <hr style="border:none;border-top:1px solid #e2e8f0;margin:0.75rem 0;">
    """, unsafe_allow_html=True)

    # Model
    st.markdown('<div class="card-title">Model Weights</div>', unsafe_allow_html=True)
    weights_path = st.text_input("", value=WEIGHTS_DEFAULT, label_visibility="collapsed")

    with st.spinner(""):
        model, device, model_loaded, load_err = load_model(weights_path)

    backend_label = "🟢 GPU (CUDA)" if device.type == "cuda" else "🔵 CPU"
    model_label   = "✅ Loaded" if model_loaded else "⚠️ CV Fallback"

    st.markdown(f"""
    <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:0.75rem;margin:0.5rem 0 1rem 0;font-size:0.82rem;">
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#6b7280;">Backend</span>
            <span style="font-weight:600;color:#1e3a5f;">{backend_label}</span>
        </div>
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#6b7280;">Architecture</span>
            <span style="font-weight:600;color:#1e3a5f;">Attention U-Net</span>
        </div>
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#6b7280;">Input size</span>
            <span style="font-weight:600;color:#1e3a5f;">192 × 384 fast preset</span>
        </div>
        <div style="display:flex;justify-content:space-between;">
            <span style="color:#6b7280;">Weights</span>
            <span style="font-weight:600;color:{'#065f46' if model_loaded else '#92400e'};">{model_label}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="card-title" style="margin-top:0.5rem;">Detection</div>', unsafe_allow_html=True)
    threshold = st.slider("Threshold", 0.10, 0.90, 0.36, 0.05,
                          help="Pixels above this probability are classified as lane. Lower = more sensitive.")
    overlay_mode = st.selectbox("Overlay style", ["colored", "heatmap", "binary"], index=0)
    lane_display_label = st.selectbox(
        "Lane display",
        ["Driving lane only (2 ego lines)", "Road / drivable area (2 outer lines)", "All detected lanes"],
        index=0,
        help="Driving mode is the v2-stable default. Road mode tries wider boundaries. All mode shows every detected marking."
    )
    if lane_display_label.startswith("Road"):
        lane_display = "road"
    elif lane_display_label.startswith("Driving"):
        lane_display = "driving"
    else:
        lane_display = "all"
    challenge_mode = st.selectbox("Scene mode", ["auto", "none", "night", "rain"], index=0,
                                  help="Night logic is applied ONLY in night mode. Rain/fog logic is applied ONLY in rain mode. Auto/none keep normal processing.")
    fill_poly = st.toggle("Fill drivable area", value=True)
    display_length = st.slider("Visible lane length", 0.30, 1.00, 0.70, 0.05,
                               help="0.70 displays only the lower 70% of each lane line and hides the far/top 30%.")
    show_hud = st.toggle("Show debug HUD", value=False,
                         help="Turn on only when debugging FPS/confidence/lane count. Off gives clean final video.")
    hybrid_cv = st.toggle("Hybrid CV assist", value=True,
                          help="Fuse the neural network with a classical white/yellow lane-line detector. Useful for YouTube/dashcam footage outside TuSimple.")

    st.markdown('<div class="card-title" style="margin-top:1rem;">Speed</div>', unsafe_allow_html=True)
    speed_preset = st.selectbox(
        "Processing preset",
        ["Faster preview", "Balanced", "Best quality"],
        index=0,
        help="Faster preview reuses lane probabilities and renders tracking below source resolution. Best quality runs every frame.",
    )
    if speed_preset == "Best quality":
        process_every, render_scale = 1, 1.00
    elif speed_preset == "Balanced":
        process_every, render_scale = 3, 0.40
    else:
        process_every, render_scale = 4, 0.25

    effective_threshold = effective_threshold_for_scene(threshold, challenge_mode)
    effective_display_length = effective_display_length_for_scene(display_length, challenge_mode)
    if challenge_mode == "night":
        st.info(
            f"🌙 Strong night mode active only for this mode: internal threshold={effective_threshold:.2f}, "
            f"visible length={effective_display_length:.2f}, stronger glare suppression + night CV assist enabled.",
            icon="🌙",
        )
    elif challenge_mode == "rain":
        st.info(
            f"🌧️ Rain/fog mode active only for this mode: internal threshold={effective_threshold:.2f}, "
            f"visible length={effective_display_length:.2f}, wet-road contrast + foreground suppression enabled.",
            icon="🌧️",
        )

    st.markdown('<div class="card-title" style="margin-top:1rem;">Smoothing</div>', unsafe_allow_html=True)
    prob_ema = st.slider("Prob map EMA", 0.0, 0.90, 0.68, 0.05,
                         help="Temporal smoothing on raw probability maps. Higher = smoother but slower to react.")
    poly_ema = st.slider("Lane curve EMA", 0.0, 0.90, 0.60, 0.05,
                         help="Smoothing on polynomial lane fit. Higher = more stable curves.")
    pair_ema = st.slider("Lane pair EMA", 0.0, 0.95, 0.0, 0.05,
                         help="Optional v4 virtual-pair smoothing. Keep 0.0 for v2-stable lane geometry.")

    st.markdown("""
    <hr style="border:none;border-top:1px solid #e2e8f0;margin:1rem 0 0.5rem 0;">
    <div style="font-size:0.72rem;color:#9ca3af;line-height:1.6;">
        <b>Lane Vision</b> · Attention U-Net<br>
        TuSimple Dataset · Track B
    </div>
    """, unsafe_allow_html=True)


# ─── Hero ─────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero-block">
    <h1>🛣️ Autonomous Lane Detection</h1>
    <p>Upload a driving video and get precise, smooth lane markings powered by Attention U-Net</p>
    <div>
        <span class="hero-badge">Attention U-Net</span>
        <span class="hero-badge">TuSimple</span>
        <span class="hero-badge">Temporal Smoothing</span>
        <span class="hero-badge">Night & Rain Modes</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab_infer, tab_arch, tab_tips = st.tabs(["🎥  Video Inference", "🏗️  Architecture", "💡  Tips & Modes"])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — Video Inference
# ════════════════════════════════════════════════════════════════════════════════
with tab_infer:
    if not model_loaded:
        st.warning(
            f"⚠️ **Model not found** at `{weights_path}`. "
            "Running classical CV fallback (Canny + HoughLinesP). "
            "Place `lane_model.pth` in the project root to enable deep learning.",
            icon="⚠️"
        )

    uploaded = st.file_uploader(
        "Drop a driving video here — MP4, AVI, MOV or MKV",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        help="Try daytime, nighttime or rain footage",
        label_visibility="visible",
    )

    if uploaded is None:
        # Empty state
        st.markdown("""
        <div style="text-align:center;padding:4rem 2rem;background:#f8fafc;
                    border-radius:16px;border:2px dashed #cbd5e1;margin-top:1rem;">
            <div style="font-size:3.5rem;margin-bottom:1rem;">🎬</div>
            <div style="font-size:1.2rem;font-weight:700;color:#374151;margin-bottom:0.5rem;">
                No video uploaded yet
            </div>
            <div style="font-size:0.9rem;color:#9ca3af;max-width:400px;margin:0 auto;">
                Upload a <strong>driving video</strong> above to start lane detection.
                Supports daytime, nighttime and rainy conditions.
            </div>
            <div style="margin-top:1.5rem;display:flex;justify-content:center;gap:2rem;flex-wrap:wrap;">
                <div style="font-size:0.82rem;color:#6b7280;"><span style="color:#10b981;">✓</span> MP4 / AVI / MOV / MKV</div>
                <div style="font-size:0.82rem;color:#6b7280;"><span style="color:#10b981;">✓</span> Any resolution</div>
                <div style="font-size:0.82rem;color:#6b7280;"><span style="color:#10b981;">✓</span> Temporal smoothing</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            tmp_in.write(uploaded.read())
            in_path = tmp_in.name

        # ── Video info ──
        cap_prev  = cv2.VideoCapture(in_path)
        total_f   = int(cap_prev.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_src   = cap_prev.get(cv2.CAP_PROP_FPS)
        w_src     = int(cap_prev.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_src     = int(cap_prev.get(cv2.CAP_PROP_FRAME_HEIGHT))
        mid_frame = max(0, total_f // 5)
        cap_prev.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
        ok, sample_frame = cap_prev.read()
        cap_prev.release()
        active_mode = infer_scene_mode(challenge_mode, uploaded.name, sample_frame if ok else None)
        eff_prob_ema, eff_poly_ema, eff_pair_ema, eff_process_every, eff_render_scale = challenge_runtime_settings(
            active_mode, prob_ema, poly_ema, pair_ema, process_every, render_scale
        )
        active_threshold = safe_threshold_for_mode(threshold, active_mode, challenge_mode)
        challenge_scene = active_mode in {"night", "rain"}
        effective_fill_poly = bool(fill_poly)
        effective_overlay_mode = overlay_mode
        effective_lane_display = "driving" if challenge_scene else lane_display
        effective_display_length = min(display_length, 0.28 if challenge_scene else display_length)

        # ── Preview row ──
        st.markdown('<div class="section-title">Preview</div>', unsafe_allow_html=True)
        col_left, col_right = st.columns(2, gap="large")

        with col_left:
            st.markdown("""
            <div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;
                        letter-spacing:0.08em;color:#6b7280;margin-bottom:0.5rem;">
                Source Frame
            </div>""", unsafe_allow_html=True)
            if ok:
                st.image(cv2.cvtColor(sample_frame, cv2.COLOR_BGR2RGB),
                         use_container_width=True)
            st.markdown(f"""
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.5rem;margin-top:0.75rem;">
                <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:0.6rem;">
                    <div style="font-size:0.7rem;color:#9ca3af;">RESOLUTION</div>
                    <div style="font-weight:700;color:#1e3a5f;">{w_src}×{h_src}</div>
                </div>
                <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:0.6rem;">
                    <div style="font-size:0.7rem;color:#9ca3af;">FPS</div>
                    <div style="font-weight:700;color:#1e3a5f;">{fps_src:.1f}</div>
                </div>
                <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:0.6rem;">
                    <div style="font-size:0.7rem;color:#9ca3af;">FRAMES</div>
                    <div style="font-weight:700;color:#1e3a5f;">{total_f}</div>
                </div>
                <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:0.6rem;">
                    <div style="font-size:0.7rem;color:#9ca3af;">DURATION</div>
                    <div style="font-weight:700;color:#1e3a5f;">{total_f/max(fps_src,1):.1f}s</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_right:
            st.markdown("""
            <div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;
                        letter-spacing:0.08em;color:#6b7280;margin-bottom:0.5rem;">
                Preview (current settings)
            </div>""", unsafe_allow_html=True)
            if ok:
                if active_mode in {"night", "rain"}:
                    ann, conf_p, n_lanes_p = challenge_cv_overlay(
                        sample_frame,
                        active_mode,
                        fill_poly=effective_fill_poly,
                        overlay_mode=effective_overlay_mode,
                    )
                else:
                    # Single-frame preview with a fresh (non-smoothed) tracker
                    prev_tracker = LaneTracker(
                        prob_ema_alpha=0,   # no temporal EMA for single frame
                        poly_ema_alpha=0,
                        threshold=active_threshold,
                        fill_poly=effective_fill_poly,
                        overlay_mode=effective_overlay_mode,
                        lane_display=effective_lane_display,
                        display_length=effective_display_length_for_scene(effective_display_length, active_mode),
                        pair_ema_alpha=eff_pair_ema,
                        fill_match_lines=True,
                        scene_mode=active_mode,
                    )
                    raw  = get_raw_prob(sample_frame, model, device, active_mode, hybrid_cv=hybrid_cv)
                    oh, ow = sample_frame.shape[:2]
                    prob_full = cv2.resize(raw, (ow, oh), interpolation=cv2.INTER_LINEAR)
                    ann, conf_p, n_lanes_p = prev_tracker.process(sample_frame, prob_full)
                st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.markdown(f"""
                <div style="display:flex;gap:0.5rem;margin-top:0.5rem;flex-wrap:wrap;">
                    <span class="pill pill-green">Confidence {conf_p:.0%}</span>
                    <span class="pill pill-blue">Lanes detected: {n_lanes_p}</span>
                    <span class="pill pill-{'blue' if model_loaded else 'orange'}">{'Deep Learning' if model_loaded else 'Classical CV'}</span>
                </div>
                """, unsafe_allow_html=True)

        # ── Process button ──
        st.markdown("<br>", unsafe_allow_html=True)
        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            run = st.button("🚀  Process Full Video", type="primary", use_container_width=True)
        with col_info:
            st.markdown(f"""
            <div style="padding:0.65rem 1rem;background:#eff6ff;border-radius:8px;
                        border-left:3px solid #0f6292;font-size:0.85rem;color:#1e40af;">
                Will process <b>{total_f} frames</b> at {fps_src:.0f} fps &nbsp;·&nbsp;
                EMA smoothing: <b>prob={prob_ema}</b>, <b>poly={poly_ema}</b>, <b>pair={pair_ema}</b> &nbsp;·&nbsp;
                Mode: <b>{challenge_mode}</b> &nbsp;·&nbsp; Display: <b>{lane_display_label}</b> &nbsp;·&nbsp; Effective threshold: <b>{effective_threshold_for_scene(threshold, challenge_mode):.2f}</b>
            </div>""", unsafe_allow_html=True)

        if run:
            out_path = str(Path(in_path).with_suffix("")) + "_lanes.mp4"

            st.markdown('<div class="section-title">Processing</div>', unsafe_allow_html=True)
            progress_bar = st.progress(0.0)
            status_text  = st.empty()
            t0 = time.time()

            stats = process_video(
                in_path, out_path,
                model, device,
                active_mode, active_threshold, effective_overlay_mode, effective_lane_display,
                eff_prob_ema, eff_poly_ema, eff_pair_ema, effective_fill_poly, hybrid_cv,
                effective_display_length, show_hud, eff_process_every, eff_render_scale,
                progress_bar, status_text, True,
            )
            elapsed = time.time() - t0
            status_text.markdown(
                f"<span style='color:#065f46;font-weight:700;'>✅ Completed in {elapsed:.1f}s "
                f"({stats['total_frames']/elapsed:.1f} fps throughput)</span>",
                unsafe_allow_html=True,
            )

            # ── Metrics ──
            st.markdown('<div class="section-title">Results</div>', unsafe_allow_html=True)
            mc1, mc2, mc3, mc4 = st.columns(4)

            def metric_card(col, title, value, sub=""):
                col.markdown(f"""
                <div class="card" style="text-align:center;">
                    <div class="card-title">{title}</div>
                    <div class="card-value">{value}</div>
                    <div class="card-sub">{sub}</div>
                </div>""", unsafe_allow_html=True)

            metric_card(mc1, "Frames", f"{stats['total_frames']:,}", f"{stats['fps']:.0f} fps source")
            metric_card(mc2, "Avg Confidence", f"{stats['avg_confidence']:.0%}", "mean over all frames")
            metric_card(mc3, "Avg Lanes", f"{stats['avg_lanes']:.1f}", f"max {stats['max_lanes']}")
            metric_card(mc4, "Time", f"{elapsed:.1f}s", stats['resolution'])

            # ── Thumbnails ──
            cap_out = cv2.VideoCapture(out_path)
            n_out   = int(cap_out.get(cv2.CAP_PROP_FRAME_COUNT))
            st.markdown('<div class="section-title">Sample Annotated Frames</div>', unsafe_allow_html=True)
            tcols = st.columns(4)
            for i, tcol in enumerate(tcols):
                pos = int(n_out * (i + 1) / 5)
                cap_out.set(cv2.CAP_PROP_POS_FRAMES, pos)
                ok_t, frm_t = cap_out.read()
                if ok_t:
                    tcol.image(cv2.cvtColor(frm_t, cv2.COLOR_BGR2RGB),
                               caption=f"Frame {pos}", use_container_width=True)
            cap_out.release()

            # ── Download ──
            st.markdown("<br>", unsafe_allow_html=True)
            with open(out_path, "rb") as f:
                video_bytes = f.read()
            dl_col, _ = st.columns([1, 2])
            with dl_col:
                st.download_button(
                    label="⬇️  Download Annotated Video",
                    data=video_bytes,
                    file_name=f"lane_detection_{active_mode}.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — Architecture
# ════════════════════════════════════════════════════════════════════════════════
with tab_arch:
    c1, c2 = st.columns([3, 2], gap="large")

    with c1:
        st.markdown("""
        <div class="section-title">Attention U-Net</div>

        The backbone is a standard U-Net (encoder → bottleneck → decoder with skip connections),
        enhanced with attention gates, a dilated bottleneck, and dropout regularisation.
        """, unsafe_allow_html=True)

        st.markdown("""
        | Component | Detail | Benefit |
        |---|---|---|
        | **Attention Gates** | Gated skip connections at each decoder level | Focus on lane pixels, suppress background |
        | **Dilated Bottleneck** | Parallel dilations 1×, 2×, 4× | Large receptive field without extra depth |
        | **Dropout** | p=0.3 in bottleneck | Prevents overfitting on thin lane structures |
        | **Kaiming Init** | Fan-out He initialisation | Stable gradients from epoch 1 |
        """)

        st.markdown('<div class="section-title" style="margin-top:1.5rem;">Loss Function</div>',
                    unsafe_allow_html=True)
        st.code("L = 0.5 × BCE(pos_weight=3) + 0.4 × Dice + 0.1 × Focal", language="text")

        st.markdown("""
        | Term | Role |
        |---|---|
        | **BCE (pos_weight=3)** | Handles class imbalance — lanes ≈ 5% of pixels |
        | **Dice Loss** | Directly maximises F1/overlap |
        | **Focal Loss** | Down-weights easy background pixels |
        """)

    with c2:
        st.markdown('<div class="section-title">Training Config</div>', unsafe_allow_html=True)

        config_items = [
            ("Optimiser", "AdamW (wd=1e-4)"),
            ("LR Schedule", "Cosine 1e-4 → 1e-6"),
            ("Input size", "256 × 512"),
            ("Batch size", "8"),
            ("Epochs", "30 + early stopping"),
            ("Mixed precision", "✅ AMP (CUDA)"),
            ("Best Val Dice", "0.7446"),
            ("Best Val IoU", "0.5937"),
        ]
        rows = "".join(
            f"""<div style="display:flex;justify-content:space-between;
                           padding:0.5rem 0;border-bottom:1px solid #f1f5f9;">
                <span style="color:#6b7280;font-size:0.85rem;">{k}</span>
                <span style="font-weight:600;color:#1e3a5f;font-size:0.85rem;">{v}</span>
            </div>"""
            for k, v in config_items
        )
        st.markdown(f'<div class="card">{rows}</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Smoothing Pipeline</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card">
        <ol style="padding-left:1.2rem;margin:0;font-size:0.88rem;color:#374151;line-height:2;">
            <li><b>Prob-map EMA</b> — blends current & previous probability maps</li>
            <li><b>Morph open+close</b> — removes noise, fills lane gaps</li>
            <li><b>Polynomial fit</b> — x = f(y) per lane blob</li>
            <li><b>Poly EMA</b> — smooths coefficients over time</li>
            <li><b>Polyline render</b> — anti-aliased thick lane curves</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — Tips
# ════════════════════════════════════════════════════════════════════════════════
with tab_tips:
    st.markdown('<div class="section-title">Scene Modes</div>', unsafe_allow_html=True)

    t1, t2, t3, t4 = st.columns(4)
    for col, icon, name, desc in [
        (t1, "🌤️", "auto",  "No night preprocessing; keeps default daytime behaviour"),
        (t2, "🌙", "night", "Night-only glare suppression + CLAHE + gamma lift"),
        (t3, "🌧️", "rain",  "Median blur (3×3) to suppress rain-streak noise"),
        (t4, "⚙️", "none",  "Raw frame — use when conditions are already ideal"),
    ]:
        col.markdown(f"""
        <div class="card" style="text-align:center;height:140px;">
            <div style="font-size:2rem;">{icon}</div>
            <div style="font-weight:700;color:#1e3a5f;margin:0.3rem 0 0.3rem 0;">{name}</div>
            <div style="font-size:0.8rem;color:#6b7280;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Tuning Guide</div>', unsafe_allow_html=True)

    tips = [
        ("🎚️ Detection Threshold", "0.36 day / night auto-clamps to ≤0.32",
         "Lower values detect more lane pixels but may add noise. In Scene mode = night, "
         "the app internally clamps very high values such as 0.90 so lanes are not lost."),
        ("📽️ Prob Map EMA (sidebar)", "0.60–0.75",
         "Controls how much the probability map is smoothed over time. "
         "Higher = fewer flickers, but lanes may lag slightly when the road curves sharply."),
        ("📐 Lane Curve EMA (sidebar)", "0.55–0.70",
         "Smooths the fitted polynomial over frames. "
         "Increase to 0.70+ on motorways; reduce to 0.30 on tight bends."),
        ("🎨 Overlay Style", "colored",
         "'colored' gives per-lane colours. 'heatmap' shows raw confidence. "
         "'binary' shows the clean thresholded mask."),
        ("🗺️ Fill Drivable Area", "on",
         "Draws a green polygon between the outermost detected lanes. "
         "Disable if the polygon appears in wrong areas."),
    ]
    for title, rec, detail in tips:
        with st.expander(f"{title} — recommended: **{rec}**"):
            st.markdown(f"<p style='color:#374151;font-size:0.9rem;'>{detail}</p>",
                        unsafe_allow_html=True)
