# Part 1.2 — Monocular Frame Baseline: Temporal Consistency

The baseline in this module runs **Depth Anything V2-Small** independently on every frame, producing per-frame
*relative* depth. We then measure how unstable that depth is over time — flicker, scale drift and
flow-warped error — on self-recorded clips (static vs. moving camera) and public dynamic clips
(`bmx-trees`, `tennis`, `DAVIS`). No temporal state, no test-time scale-and-shift alignment is applied.

We additionally identify and fix a sky-induced scale-drift artifact on DAVIS sequences via
foreground-median filtering, implemented in `scripts/davis_fixed_eval.py`.

 **Metric caveat**
 
 - Depth Anything V2 outputs **per-frame relative depth**: every frame is normalized on its own, so
  consecutive depth maps are not on a common scale. **No frame-wise scale-and-shift alignment is
  performed before computing OPW, F2F or scale drift.**
- Therefore the absolute values in the tables below are meaningful **only as an internal comparison
   between clips of this experiment** (static vs. moving, easy vs. hard motion). They must **not** be
  compared numerically against numbers reported in other papers, which normally align depth per
  sequence before evaluating.
 - Optical flow is computed with **OpenCV Farneback**, not RAFT / FlowFormer. Farneback loses accuracy
   under large motion and around occlusion boundaries, which inflates OPW in fast-moving clips.
 - What *is* trustworthy: the **trend** (moving camera ≫ static camera; thin-structure fast motion
   worst) and all **visualizations** (depth videos, difference heatmaps, drift curves), which show the
   flicker / rescaling artifacts directly.

## Repository Structure

```
Part1_2/
├── scripts/
│   ├── eval_temporal.py        # Main temporal evaluation pipeline (baseline)
│   └── davis_fixed_eval.py     # DAVIS sky-filter correction for the scale-drift artifact
├── depth_anything_v2/          # Depth Anything V2-Small model source
├── results/                    # Quantitative tables & qualitative figures
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11+
- NVIDIA GPU (tested on RTX A6000, FP32 inference)
- Dependencies pinned in `requirements.txt`
- Fixed input short-side resolution: **518**

## Environment Setup (Remote GPU Linux)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Depth Anything V2-Small pretrained weights are downloaded automatically on first run.
If an older Depth Anything V2 checkout complains under NumPy 2.x, pin `numpy<2.0`.

## Data Preparation

Input video categories:

1. **Self-recorded clips**: indoor static / moving, outdoor static / moving
2. **Public dynamic clips**: `bmx-trees`, `tennis`, `DAVIS`

Place all self-recorded videos under `input/`. Depth maps, color visualizations, per-frame CSV metrics
and curve plots are written to `output_depth/`; the summarized figures and tables collected for the
report live in `results/`.

## Usage

```bash
# baseline temporal evaluation
python scripts/eval_temporal.py

# DAVIS re-evaluation with sky-filtered median (foreground-only)
python scripts/davis_fixed_eval.py
```

Input paths, output paths and metric thresholds are configured at the top of each script.

## Method

### Frame-wise Baseline

Depth Anything V2-Small runs independently on each frame to produce relative depth:

$$D_t = f_\theta(I_t)$$

No temporal state, no test-time scale-and-shift alignment.

### DAVIS Sky Artifact Correction

The vanilla median-based drift is fragile on outdoor sequences dominated by a bright sky: the
over-exposed sky region occupies a large fraction of the image with near-zero relative depth, so the
global median collapses toward 0 and the drift curve shows a spurious "drift" that is not caused by
inference instability at all.

We therefore restrict the median to **foreground pixels** ($D > 0.1$), excluding the sky region, and
recompute the drift curve in `scripts/davis_fixed_eval.py`. The corrected curve is the one reported
here; the original curve is kept in `results/` as the "before" reference.

## Evaluation Metrics

1. **Frame-to-Frame (F2F)**: mean absolute depth difference between consecutive frames.

$$F2F_t = \frac{1}{|\Omega|}\sum_{\Omega} |D_t - D_{t-1}|$$

2. **Optical-Flow-Warped Error (OPW)**: Farneback flow warps $D_{t-1}$ to the current frame; L1 error is
   computed only on pixels passing the forward-backward consistency check (< 1.5 px). `OPW_all` uses all
   valid pixels; `OPW_mot` restricts to the moving region.

3. **Scale Drift**:

$$\rho_t = \mathrm{median}(D_t) \,/\, \mathrm{median}(D_0)$$

Sky anomaly fix: the median is computed only over foreground pixels ($D > 0.1$), excluding the
near-zero over-exposed sky regions that would otherwise collapse the median.

**Metric convention**: lower is better for F2F / OPW / Drift%; higher is better for FPS.

## Key Results

| Clip | Camera | F2F | Drift% | OPW_all | OPW_mot | FPS | Mem (MB) |
|------|--------|-----|--------|---------|---------|-----|----------|
| Indoor | static | 0.0088 | 7.17 | 0.0106 | 0.0320 | 3.13 | 413.9 |
| Indoor | moving | 0.0830 | 48.80 | 0.0684 | 0.1120 | 4.58 | 413.6 |
| Outdoor | static | 0.0088 | 4.04 | 0.0098 | 0.0240 | 4.26 | 413.6 |
| Outdoor | moving | 0.0489 | 9.71 | 0.0550 | 0.0680 | 5.24 | 413.6 |
| bmx-trees | dynamic | 0.3332 | 37.36 | 0.2360 | 0.2370 | 6.63 | 422.5 |
| tennis | dynamic | 0.0910 | 29.04 | 0.0953 | 0.0955 | 6.27 | 422.5 |
| DAVIS | dynamic | 0.2604 | 7.67 | 0.0338 | 0.0790 | 6.13 | 413.6 |

*Reminder: read these as relative comparisons inside this table only (see the metric caveat above).*

## Findings

- Static-camera clips stay temporally stable; moving-camera scenes show severe scale drift and flicker.
- Fast-motion scenes with thin structures (`bmx-trees`) produce the largest temporal errors.
- Sky-dominated outdoor / DAVIS clips need foreground median filtering; the unfiltered global median
  yields a misleading zero-drift (or wildly oscillating) anomaly.

## Failure Cases

- Thin structures (branches, bicycle wheels): blurred depth boundaries and frame-to-frame flicker
- Motion blur and dis-occlusion in dynamic sequences
- Large camera motion: unconstrained scale drift caused by per-frame independent inference
- Over-exposed sky: global statistics invalid unless the sky region is masked out

Qualitative figures and the DAVIS before/after drift curves live in `results/`, together with the
CSV tables and generated LaTeX table.

## Reproducibility

- Fixed input resolution 518, official Depth Anything V2-Small weights
- Farneback optical flow with forward-backward threshold = 1.5 px
- Sky filter threshold $D > 0.1$
- All metrics computed on valid non-NaN depth pixels

## Limitations & Next Steps

This baseline outputs relative depth only, with no absolute metric scale, and per-frame inference
causes noticeable temporal instability. Because no per-sequence scale-and-shift alignment is applied,
the reported metric values are indicative of relative trends rather than calibrated absolute errors;
the Farneback flow also limits OPW accuracy compared with learned flow.

Follow-up work:

1. Add per-sequence scale-and-shift alignment before metric computation, so numbers become comparable.
2. Replace Farneback with RAFT / FlowFormer for more reliable warping and occlusion handling.
3. Integrate Video Depth Anything for improved temporal consistency.
4. Explore metric-depth estimation and scale calibration strategies.

## References

- Depth Anything V2 (NeurIPS 2024)
- Farneback dense optical flow (OpenCV)
