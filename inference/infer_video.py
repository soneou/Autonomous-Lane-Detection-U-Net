"""
Video inference with temporal smoothing and fixed colored lane mode.

Usage:
    python inference/infer_video.py --input video.mp4 --output out.mp4
    python inference/infer_video.py --input video.mp4 --output out.mp4 --lane-display road
    python inference/infer_video.py --input video.mp4 --output out.mp4 --fast --process-every 2
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse, cv2, numpy as np, torch
from tqdm import tqdm

from models.unet.unet import AttentionUNet
from utils.overlay import (
    auto_enhance, draw_hud, FPSCounter,
    effective_threshold_for_scene, effective_display_length_for_scene,
    cv_fusion_weight_for_scene, refine_night_probability, refine_rain_probability,
)
from utils.smoothing import LaneTracker

cv2.setUseOptimized(True)
try:
    cv2.setNumThreads(max(1, min(4, os.cpu_count() or 1)))
except Exception:
    pass


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def classical_lane_mask(frame: np.ndarray, h: int, w: int, scene_mode: str = "auto") -> np.ndarray:
    """
    Lightweight CV assist/fallback for road markings.

    Scene-specific behaviour:
      • night: lower thresholds + glare-aware ROI.
      • rain: wet-road/fog thresholds + foreground suppression.
      • auto/none: original daytime thresholds.
    """
    scene_mode = (scene_mode or "auto").strip().lower()
    night = scene_mode == "night"
    rain = scene_mode == "rain"
    small = cv2.resize(frame, (w, h))

    hls = cv2.cvtColor(small, cv2.COLOR_BGR2HLS)
    H, L, S = cv2.split(hls)
    if night:
        white = ((L > 92) & (S < 178)).astype(np.uint8)
        yellow = ((H >= 7) & (H <= 52) & (S > 24) & (L > 36)).astype(np.uint8)
    elif rain:
        # Wet asphalt makes white/yellow paint dimmer and more reflective.
        white = ((L > 112) & (S < 155)).astype(np.uint8)
        yellow = ((H >= 9) & (H <= 48) & (S > 28) & (L > 48)).astype(np.uint8)
    else:
        white = ((L > 178) & (S < 105)).astype(np.uint8)
        yellow = ((H >= 12) & (H <= 42) & (S > 55) & (L > 65)).astype(np.uint8)
    color_mask = ((white | yellow) * 255).astype(np.uint8)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    clip = 3.0 if night else (2.8 if rain else 2.5)
    gray = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(gray)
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

    # Road ROI. Rain mode suppresses top fog/trees and bottom motorcycle/dash.
    roi = np.zeros((h, w), dtype=np.uint8)
    if night:
        pts = np.array([
            [int(0.03 * w), h - 1],
            [int(0.34 * w), int(0.40 * h)],
            [int(0.66 * w), int(0.40 * h)],
            [int(0.97 * w), h - 1],
        ], dtype=np.int32)
    elif rain:
        pts = np.array([
            [int(0.00 * w), int(0.89 * h)],
            [int(0.24 * w), int(0.31 * h)],
            [int(0.76 * w), int(0.31 * h)],
            [int(1.00 * w), int(0.89 * h)],
        ], dtype=np.int32)
    else:
        pts = np.array([
            [int(0.03 * w), h - 1],
            [int(0.39 * w), int(0.52 * h)],
            [int(0.61 * w), int(0.52 * h)],
            [int(0.97 * w), h - 1],
        ], dtype=np.int32)
    cv2.fillPoly(roi, [pts], 255)
    edges = cv2.bitwise_and(edges, roi)
    color_mask = cv2.bitwise_and(color_mask, roi)

    candidate = cv2.bitwise_or(edges, color_mask)
    close_h = 7 if rain else 5
    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, close_h)),
        iterations=1,
    )

    if night:
        hough_threshold = 18; min_frac = 0.042; gap_frac = 0.12
    elif rain:
        hough_threshold = 22; min_frac = 0.050; gap_frac = 0.10
    else:
        hough_threshold = 34; min_frac = 0.080; gap_frac = 0.055
    lines = cv2.HoughLinesP(
        candidate,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=max(14 if night else 22 if rain else 28, int(min_frac * h)),
        maxLineGap=max(32 if night else 26 if rain else 18, int(gap_frac * h)),
    )

    mask = np.zeros((h, w), dtype=np.float32)
    if lines is not None:
        for l in lines[:, 0, :]:
            x1, y1, x2, y2 = map(int, l)
            dy = y2 - y1
            dx = x2 - x1
            if abs(dy) < 12:
                continue
            slope = dx / float(dy)
            if abs(slope) > (3.4 if rain else 3.2) or abs(slope) < 0.08:
                continue
            y_mid = 0.5 * (y1 + y2)
            if rain:
                if y_mid < 0.30 * h or y_mid > 0.91 * h:
                    continue
            elif y_mid < (0.38 if night else 0.50) * h:
                continue
            cv2.line(mask, (x1, y1), (x2, y2), 1.0, max(6 if night or rain else 5, int(0.014 * w)))

    color_soft = cv2.GaussianBlur((color_mask > 0).astype(np.float32), (0, 0), 1.25 if night else 1.10 if rain else 1.2)
    color_weight = 0.42 if night else 0.34 if rain else 0.55
    mask = np.maximum(mask, color_weight * color_soft)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.10 if rain else 1.15)
    return np.clip(mask, 0.0, 1.0)

def preprocess(frame, h, w):
    rgb = cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2RGB)
    img = (rgb.astype(np.float32)/255.0 - MEAN) / STD
    return torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input",     default="input.mp4")
    p.add_argument("--output",    default="output.mp4")
    p.add_argument("--weights",   default="lane_model.pth")
    p.add_argument("--img-h",     type=int,   default=192,
                   help="Network/CV working height. 192 is faster; use 256 for maximum quality.")
    p.add_argument("--img-w",     type=int,   default=384,
                   help="Network/CV working width. 384 is faster; use 512 for maximum quality.")
    p.add_argument("--threshold", type=float, default=0.36)
    p.add_argument("--mode",      default="auto",
                   choices=["auto","night","rain","none"])
    p.add_argument("--overlay",   default="colored",
                   choices=["colored","heatmap","binary"])
    p.add_argument("--lane-display", default="driving",
                   choices=["all", "driving", "road"],
                   help="driving = stable v2-style two drivable lane boundaries; road = wider road boundaries; all = all detected lanes")
    p.add_argument("--display-length", type=float, default=0.70,
                   help="Visible lane-line length fraction. 0.70 hides the far/top 30%% of the line.")
    p.add_argument("--prob-ema",  type=float, default=0.68)
    p.add_argument("--poly-ema",  type=float, default=0.60)
    p.add_argument("--pair-ema",  type=float, default=0.0,
                   help="Optional v4-style virtual pair smoothing. Default 0.0 keeps v2-stable lane geometry.")
    p.add_argument("--no-model",  action="store_true")
    p.add_argument("--no-hybrid-cv", action="store_true",
                   help="Disable classical CV assist when the neural model is used")
    p.add_argument("--no-fill",   action="store_true")
    p.add_argument("--no-fill-match-lines", action="store_true",
                   help="Allow green drivable fill to extend beyond the visible lane-line length. Default keeps fill matched to line length.")
    p.add_argument("--show-hud",  action="store_true",
                   help="Show debug FPS / lane count / confidence text. Off by default for clean final videos.")
    p.add_argument("--fast",      action="store_true",
                   help="Speed preset: lower model input cost and lighter temporal smoothing.")
    p.add_argument("--turbo",     action="store_true",
                   help="Maximum speed preset: smaller input/render scale and frame reuse. Use for quick previews.")
    p.add_argument("--process-every", type=int, default=2,
                   help="Run model/CV every N frames and reuse probability on skipped frames. Use 1 for maximum quality.")
    p.add_argument("--render-scale", type=float, default=0.75,
                   help="Run overlay/tracking at this fraction of output size, then upscale. 0.75 is faster; 1.0 is maximum quality.")
    return p.parse_args()


def main():
    args   = parse_args()
    args.process_every = max(1, int(args.process_every))
    if args.fast:
        args.img_h = min(args.img_h, 192)
        args.img_w = min(args.img_w, 384)
        args.prob_ema = min(args.prob_ema, 0.62)
        args.poly_ema = min(args.poly_ema, 0.54)
        args.pair_ema = args.pair_ema
        args.render_scale = min(args.render_scale, 0.67)
        args.process_every = max(args.process_every, 2)
    if args.turbo:
        args.img_h = min(args.img_h, 160)
        args.img_w = min(args.img_w, 320)
        args.prob_ema = min(args.prob_ema, 0.58)
        args.poly_ema = min(args.poly_ema, 0.48)
        args.pair_ema = args.pair_ema
        args.render_scale = min(args.render_scale, 0.55)
        args.process_every = max(args.process_every, 3)
    args.render_scale = float(np.clip(args.render_scale, 0.35, 1.0))

    # v6 night isolation: special threshold/length are used only in --mode night.
    # Other modes keep the exact CLI values.
    effective_threshold = effective_threshold_for_scene(args.threshold, args.mode)
    effective_display_length = effective_display_length_for_scene(args.display_length, args.mode)
    cv_fusion_weight = cv_fusion_weight_for_scene(args.mode)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model, use_model = None, False
    if not args.no_model and os.path.isfile(args.weights):
        model = AttentionUNet().to(device)
        model.load_state_dict(torch.load(args.weights, map_location=device))
        model.eval()
        if device.type == "cuda":
            model.half()
        use_model = True
        print(f"Loaded {args.weights} on {device}")
    else:
        print("[WARN] Classical CV fallback")

    tracker = LaneTracker(
        prob_ema_alpha=args.prob_ema,
        poly_ema_alpha=args.poly_ema,
        threshold=effective_threshold,
        fill_poly=not args.no_fill,
        overlay_mode=args.overlay,
        lane_display=args.lane_display,
        display_length=effective_display_length,
        pair_ema_alpha=args.pair_ema,
        fill_match_lines=not args.no_fill_match_lines,
        scene_mode=args.mode,
    )

    cap   = cv2.VideoCapture(args.input)
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ow    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(args.output,
                             cv2.VideoWriter_fourcc(*"mp4v"), fps_v, (ow, oh))
    fps_c  = FPSCounter()
    last_prob = None
    frame_idx = 0

    with tqdm(total=total, unit="frame") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret: break
            run_inference = (last_prob is None) or (frame_idx % args.process_every == 0)
            if run_inference:
                enh = auto_enhance(frame, mode=args.mode)
                if use_model:
                    x = preprocess(enh, args.img_h, args.img_w).to(device)
                    if device.type == "cuda":
                        x = x.half()
                    with torch.no_grad():
                        prob = torch.sigmoid(model(x))[0,0].float().cpu().numpy()
                    if not args.no_hybrid_cv:
                        cv_prob = classical_lane_mask(enh, args.img_h, args.img_w, scene_mode=args.mode)
                        prob = np.maximum(prob, cv_fusion_weight * cv_prob)
                    if args.mode == "night":
                        prob = refine_night_probability(enh, prob)
                    elif args.mode == "rain":
                        prob = refine_rain_probability(enh, prob)
                else:
                    prob = classical_lane_mask(enh, args.img_h, args.img_w, scene_mode=args.mode)
                    if args.mode == "night":
                        prob = refine_night_probability(enh, prob)
                    elif args.mode == "rain":
                        prob = refine_rain_probability(enh, prob)
                last_prob = prob
            else:
                prob = last_prob
            # Tracking/overlay can run at a lower render resolution for speed;
            # the final annotated frame is resized back to original video size.
            if args.render_scale < 0.999:
                rw = max(320, int(round(ow * args.render_scale)))
                rh = max(180, int(round(oh * args.render_scale)))
                proc_frame = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
                prob_full = cv2.resize(prob, (rw, rh), interpolation=cv2.INTER_LINEAR)
            else:
                proc_frame = frame
                prob_full = cv2.resize(prob, (ow, oh), interpolation=cv2.INTER_LINEAR)

            ann, conf, n = tracker.process(proc_frame, prob_full)
            if args.show_hud:
                ann = draw_hud(ann, fps_c.tick(), conf, n, "DL" if use_model else "CV")
            else:
                fps_c.tick()
            if ann.shape[:2] != (oh, ow):
                ann = cv2.resize(ann, (ow, oh), interpolation=cv2.INTER_LINEAR)
            writer.write(ann)
            frame_idx += 1
            pbar.update(1)

    cap.release(); writer.release()
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()
