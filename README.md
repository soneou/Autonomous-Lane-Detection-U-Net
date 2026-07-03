# 🛣️ Lane Vision — Autonomous Lane Detection

**Track B: Deep Learning** | Attention U-Net + Temporal Smoothing

---

## 📦 Project Structure

```
tusimple_project/
├── models/unet/unet.py          # Attention U-Net (encoder→bottleneck→decoder)
├── dataset/dataset.py           # TuSimple JSON → binary mask loader + augmentation
├── inference/infer_video.py     # CLI video inference with temporal smoothing
├── streamlit/app.py             # Modern white web UI
├── utils/
│   ├── losses.py                # Dice + BCE + Focal combined loss
│   ├── overlay.py               # Lane overlay, HUD, night/rain helpers
│   └── smoothing.py             # ★ NEW: EMA + polynomial temporal smoothing
├── train.py                     # Training script (60 epochs, improved schedule)
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 📊 Dataset Setup (TuSimple)

```
dataset/TUSimple/train_set/
  label_data_0313.json
  label_data_0531.json
  label_data_0601.json
  clips/…
```

---

## 🚀 Training (Improved — 60 epochs)

```bash
# Recommended settings (better than baseline 30-epoch run)
python train.py --epochs 60 --batch 8 --lr 1e-4

# Resume from checkpoint
python train.py --resume checkpoints/last.pth --epochs 60
```

**Key improvements over 30-epoch baseline:**

| Change | Effect |
|---|---|
| 60 epochs (was 30) | More convergence headroom |
| Dice weight 0.5 (was 0.4) | Smoother, more complete lane masks |
| Focal weight 0.2 (was 0.1) | Better handling of hard lane pixels |
| `ReduceLROnPlateau` added | Fine-tunes LR if val Dice plateaus |
| Gradient clipping (max=1.0) | Stable late-training gradients |
| Early stopping patience 12 (was 8) | Doesn't quit prematurely |

---

## 🎬 Video Inference (CLI)

```bash
# Standard (with smoothing)
python inference/infer_video.py --input video.mp4 --output out.mp4

# Night footage
python inference/infer_video.py --input night.mp4 --output out.mp4 --mode night

# Adjust smoothing (higher = smoother but slower response)
python inference/infer_video.py --input v.mp4 --output out.mp4 \
    --prob-ema 0.6 --poly-ema 0.55 --threshold 0.42

# Classical CV fallback (no model needed)
python inference/infer_video.py --input v.mp4 --output out.mp4 --no-model
```

---

## 🌐 Web App (Streamlit)

```bash
streamlit run streamlit/app.py
```

Open http://localhost:8501 in your browser.

**Features:**
- Modern white UI with gradient hero header
- Upload → preview → process → download
- Threshold, EMA smoothing, overlay style, scene mode controls
- Metrics dashboard (confidence, lane count, FPS)
- Sample annotated frame thumbnails
- Architecture & tuning guide tabs

---

## ✨ Smoothing Pipeline (NEW)

The `utils/smoothing.py` module fixes jittery detection:

```
Raw prob map (per frame)
    ↓
1. EMA blend with previous frame (α=0.55)    ← removes flicker
    ↓
2. Morphological open (removes noise blobs)
3. Morphological close (fills lane gaps)
    ↓
4. Connected components → per-lane masks
    ↓
5. Polynomial fit x=f(y) per lane
6. EMA of polynomial coefficients (α=0.50)   ← stabilises curves
    ↓
7. Render anti-aliased polylines + fill poly
```

---

## 🎛️ Tuning Guide

| Parameter | Recommended | Notes |
|---|---|---|
| `--threshold` | 0.42–0.48 | Lower = more sensitive |
| `--prob-ema` | 0.50–0.65 | Higher = smoother, slower response |
| `--poly-ema` | 0.45–0.55 | Higher = more stable curves |
| `--mode` | auto | Use `night` for dark footage |

## 2026-06-30 Color Smoothing + Lane Display Fix

This version updates the coloured overlay pipeline so it no longer paints hard thresholded lane blobs. The coloured mode now uses the temporally smoothed probability map as a soft alpha mask, feathered by Gaussian smoothing, so its visual behaviour is much closer to the heatmap output.

New Streamlit parameter:

- **Lane display → All detected lanes**: renders every detected lane marking.
- **Lane display → Driving lane only (2 lines)**: renders only the two ego-lane boundaries around the vehicle while still counting all detected lanes for the HUD/statistics.

Recommended defaults were also adjusted for smoother video output:

- Prob map EMA: `0.65`
- Lane curve EMA: `0.60`

Note: **Fill drivable area** remains available, but is now OFF by default so colored mode focuses on smooth lane lines first.

## Latest fix: colored mode based on heatmap probability

Colored overlay has been updated so its coverage and opacity come from the same smoothed probability map used by heatmap mode. This makes colored detection smoother and less jumpy than hard threshold/polygon rendering. The Streamlit hyperparameter controls are also forced to the light/white theme via CSS and `.streamlit/config.toml`.


## v2 Fix: Drivable Lane + Multi-Line Detection

This version improves the sample-video style result for both multi-line roads and 2-line drivable lanes.

Recommended command:

```bash
python inference/infer_video.py --input your_video.mp4 --output fixed_output.mp4 \
    --lane-display driving --threshold 0.36 --overlay colored
```

Show all lane markings instead:

```bash
python inference/infer_video.py --input your_video.mp4 --output all_lanes_output.mp4 \
    --lane-display all --threshold 0.36 --overlay colored
```

What changed:

- Driving-lane selection now scores lane pairs geometrically instead of simply taking the closest left/right lines.
- Green drivable-area fill now uses the selected ego-lane pair and can extend safely toward the bottom of the frame.
- Ego-lane colors now follow the sample-video style: orange/red left boundary, blue right boundary, green transparent fill.
- Hybrid CV assist is enabled by default in CLI inference and Streamlit to help YouTube/dashcam footage outside the TuSimple training distribution. Use `--no-hybrid-cv` to disable it.
- Streamlit defaults now open in **Driving lane only (2 lines)** with **Fill drivable area** enabled.

See `FIX_NOTES_DRIVABLE_MULTILINE_v2.txt` for details.

---

## v3 Fix: Cleaner Drivable Area, Shorter Lines, Faster Inference

This update addresses the remaining visual and speed problems found in the evaluated output video.

### Recommended final-video command

```bash
python inference/infer_video.py --input your_video.mp4 --output fixed_v3_output.mp4 \
    --lane-display road --overlay colored --threshold 0.36 \
    --display-length 0.70 --fast --process-every 2
```

### Maximum-quality command

```bash
python inference/infer_video.py --input your_video.mp4 --output fixed_v3_quality.mp4 \
    --lane-display road --overlay colored --threshold 0.36 \
    --display-length 0.70 --img-h 256 --img-w 512 \
    --render-scale 1.0 --process-every 1
```

### New/changed CLI options

| Option | Default | Purpose |
|---|---:|---|
| `--lane-display road` | `road` | Uses the wider drivable-road pair when available, reducing wrong yellow-centreline selection. |
| `--display-length 0.70` | `0.70` | Displays only the lower 70% of each lane line and hides the far/top 30%. |
| `--show-hud` | off | Debug text is now disabled by default for clean final videos. |
| `--fast` | off | Uses faster smoothing/render settings. |
| `--process-every 2` | `2` | Runs model/CV every 2 frames and reuses the probability map on skipped frames. Use `1` for best quality. |
| `--render-scale 0.75` | `0.75` | Runs overlay/tracking at lower resolution and upscales to output size for speed. Use `1.0` for best quality. |

### What was fixed

- Removed the flat horizontal green-fill cut-off by using a perspective/apex drivable polygon.
- Added **Road / drivable area** lane-pair selection to avoid the yellow centreline when a better outer-left boundary exists.
- Improved curve continuity with lower curve EMA, slight bottom extension, and a soft line-opacity floor.
- Removed debug HUD by default. Use `--show-hud` only when debugging.
- Added speed controls: smaller default inference size, render-scale, frame reuse, CUDA half precision, and OpenCV optimization.
- Shortened visual lane lines to 70% length by default while preserving full geometry for lane selection and fill.



---

## v4 Fix: Stable Drivable Pair, Better Road Mode, Curve Smoothing, Faster Preview

This version improves the v3 evaluation issues: fill jumping, wrong centreline selection, curve wobble, and speed.

### Recommended final-quality command

```bash
python inference/infer_video.py --input your_video.mp4 --output fixed_v4_quality.mp4 \
    --lane-display road --overlay colored --threshold 0.36 \
    --display-length 0.70 --pair-ema 0.72 \
    --img-h 256 --img-w 512 --render-scale 1.0 --process-every 1
```

### Recommended balanced-speed command

```bash
python inference/infer_video.py --input your_video.mp4 --output fixed_v4_balanced.mp4 \
    --lane-display road --overlay colored --threshold 0.36 \
    --display-length 0.70 --pair-ema 0.72 --fast --process-every 2
```

### Fastest preview command

```bash
python inference/infer_video.py --input your_video.mp4 --output fixed_v4_turbo.mp4 \
    --lane-display road --overlay colored --threshold 0.36 \
    --display-length 0.70 --pair-ema 0.76 --turbo
```

### New v4 changes

| Fix | What changed |
|---|---|
| Green fill jumps | Added pair-level temporal smoothing before drawing the fill polygon. |
| Yellow centreline selected too often | Road mode now attempts to expand to outer-left/outer-right boundaries when geometrically valid. |
| Curve wobble | Lane pair x-positions are smoothed on fixed perspective rows across frames. |
| Debug text | HUD remains hidden by default. Use `--show-hud` only for testing. |
| Speed | Added `--turbo` plus existing `--fast`, `--process-every`, and `--render-scale`. |
| Long lines | Default `--display-length 0.70` keeps only the lower 70% of displayed lane lines. |

See `FIX_NOTES_v4_STABILITY_SPEED_PATCH.txt` for implementation details.

---

## v5 Fix: v2-Stable Lane Selection + Fill Matched to Lane Length

This version was made after the v4 evaluation showed that v2-style lane detection was visually more stable than the v3/v4 virtual road-pair smoothing.

### Recommended command for the cleanest/stablest result

```bash
python inference/infer_video.py --input your_video.mp4 --output fixed_v5_stable.mp4 \
    --lane-display driving --overlay colored --threshold 0.36 \
    --display-length 0.70 --fast --process-every 2
```

### Maximum-quality command

```bash
python inference/infer_video.py --input your_video.mp4 --output fixed_v5_quality.mp4 \
    --lane-display driving --overlay colored --threshold 0.36 \
    --display-length 0.70 --img-h 256 --img-w 512 \
    --render-scale 1.0 --process-every 1
```

### Wider road-area mode, if needed

```bash
python inference/infer_video.py --input your_video.mp4 --output fixed_v5_road.mp4 \
    --lane-display road --overlay colored --threshold 0.36 \
    --display-length 0.70 --fast --process-every 2
```

### What changed in v5

| Issue | v5 fix |
|---|---|
| v4 green fill looked like a tent on curves | Removed the artificial single-apex polygon. |
| Drivable area extended beyond lane display | Fill now uses the same `--display-length` fraction as the visible lane lines. |
| v2 lane detection looked more stable | Default mode is now `--lane-display driving` with v2-style pair geometry. |
| Pair smoothing made some curves worse | `--pair-ema` now defaults to `0.0`; optional only. |
| Fill top edge too harsh | Fill mask edge is lightly feathered but does not extend past the lane length. |

New option:

- `--no-fill-match-lines`: allows the fill to extend beyond the visible 70% lane length. Do not use this for the requested sample-video style.

Note: v5 changes the inference/post-processing code. It does not retrain the model weights.

---

## V6 Night Mode Patch

This package includes a night-time detection patch. Night preprocessing is isolated: it runs only when **Scene mode = night** in Streamlit or `--mode night` in CLI. It does not change `auto`, `none`, or `rain` behavior.

Recommended night command:

```bash
python inference/infer_video.py --input night_video.mp4 --output night_fixed.mp4 \
    --mode night --lane-display driving --overlay colored \
    --threshold 0.36 --display-length 0.60 \
    --process-every 1 --render-scale 0.75
```

In Streamlit, choose **Scene mode → night**. The app internally uses a lower effective threshold and shorter visible lane length only for night videos.


## v7 Strong Night Mode

This package includes a stronger night mode for dark dashcam videos. Select `Scene mode = night` in Streamlit, or use `--mode night` in CLI. Night processing is intentionally isolated and does not affect auto/none/rain modes.

Recommended CLI:

```bash
python inference/infer_video.py --input night_video.mp4 --output night_v7_fixed.mp4 \
  --mode night --lane-display driving --overlay colored \
  --threshold 0.36 --display-length 0.55 --process-every 1 --render-scale 0.75
```

---

## V8 update: stronger night + new rain/fog mode

This version keeps normal/day processing isolated and adds dedicated scene logic:

- `--mode night` enables night-only glare/contrast refinement.
- `--mode rain` enables rain/fog/wet-road refinement.
- `--mode auto` and `--mode none` do not apply night/rain special processing.

Recommended night command:

```bash
python inference/infer_video.py --input night_video.mp4 --output night_v8_fixed.mp4 \
  --mode night --lane-display driving --overlay colored \
  --threshold 0.36 --display-length 0.55 --process-every 1 --render-scale 0.75
```

Recommended rain/fog command:

```bash
python inference/infer_video.py --input rain_video.mp4 --output rain_v8_fixed.mp4 \
  --mode rain --lane-display driving --overlay colored \
  --threshold 0.36 --display-length 0.60 --process-every 1 --render-scale 0.75
```

In Streamlit, select **Scene mode = night** for night clips and **Scene mode = rain** for rainy/foggy clips. For rainy motorcycle clips, keep **Driving lane only**, **Fill drivable area ON**, and **Hybrid CV assist ON**.
