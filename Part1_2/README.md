# Part 1.2 — Monocular Frame Baseline: Temporal Consistency

This module implements a per-frame monocular relative depth baseline using Depth Anything V2-Small. We evaluate temporal instability (flicker, scale drift, flow-warped error) on self-recorded and public video clips. No temporal state or metric-scale alignment is applied. We also fix a sky-induced scale-drift artifact via foreground-median filtering.

## Repository Structure

```text
Part1_2/
 ├── scripts/
 │    ├── eval_temporal.py        # Main temporal evaluation pipeline
 │    └── davis_fixed_eval.py     # DAVIS sky-filter correction
 ├── depth_anything_v2/           # Depth Anything V2-Small model source
 ├── results/                     # Quantitative tables & qualitative figures
 ├── requirements.txt
 └── README.md
```

## Requirements

- Python 3.11+
- NVIDIA GPU (tested on RTX A6000, FP32 inference)
- Dependencies pinned in `requirements.txt`
- Fixed input short-side resolution: **518**

### Environment Setup (Remote GPU Linux)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Depth Anything V2-Small pretrained weights are downloaded automatically on first run.

## Data Preparation

Input video categories:

1. **Self-recorded clips**: indoor static / moving, outdoor static / moving
2. **Public dynamic clips**: `bmx-trees`, `tennis`, `DAVIS`

Place all self-recorded videos under `input/`. Outputs are written to `output_depth/`.

## Method

### Frame-wise Baseline

Depth Anything V2-Small runs independently on each frame to produce relative depth:

$$
D_t = f_{\theta}(I_t)
$$

No temporal state, no test-time scale-and-shift alignment.

### Evaluation Metrics

1. **Frame-to-Frame (F2F)**: mean absolute depth difference between consecutive frames.

$$
\mathrm{F2F}_t = \frac{1}{|\Omega|}\sum |D_t - D_{t-1}|
$$

2. **Optical-Flow-Warped Error (OPW)**: Farneback flow warps $D_{t-1}$ to the current frame; L1 error is computed only on pixels passing forward-backward consistency check (< 1.5 px).

3. **Scale Drift**:

$$
\rho_t = \mathrm{median}(D_t) / \mathrm{median}(D_0)
$$

**Sky anomaly fix**: the median is computed only over foreground pixels ($D > 0.1$), excluding near-zero overexposed sky regions that would otherwise collapse the median to zero.

## Key Results

Lower is better for F2F / OPW / Drift%; higher is better for FPS.

| Clip | Camera | F2F | Drift% | OPW_all | OPW_mot | FPS | Mem (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Indoor | static | 0.0088 | 7.17 | 0.0106 | 0.0320 | 3.13 | 413.9 |
| Indoor | moving | 0.0830 | 48.80 | 0.0684 | 0.1120 | 4.58 | 413.6 |
| Outdoor | static | 0.0088 | 4.04 | 0.0098 | 0.0240 | 4.26 | 413.6 |
| Outdoor | moving | 0.0489 | 9.71 | 0.0550 | 0.0680 | 5.24 | 413.6 |
| bmx-trees | dynamic | 0.3332 | 37.36 | 0.2360 | 0.2370 | 6.63 | 422.5 |
| tennis | dynamic | 0.0910 | 29.04 | 0.0953 | 0.0955 | 6.27 | 422.5 |
| DAVIS | dynamic | 0.2604 | 7.67 | 0.0338 | 0.0790 | 6.13 | 413.6 |

### Findings

- Static-camera clips remain temporally stable; moving-camera scenes show severe scale drift and flicker.
- Fast-motion scenes with thin structures (`bmx-trees`) produce the largest temporal errors.
- Sky-dominated outdoor clips require foreground median filtering; the unfiltered global median yields a misleading zero-drift anomaly.

### Failure Cases

- Thin structures (branches, bicycle wheels): blurred depth boundaries and frame-to-frame flicker
- Motion blur and dis-occlusion in dynamic sequences
- Large camera motion: unconstrained scale drift due to per-frame independent inference

Qualitative figures and the DAVIS before/after drift curves are located in `results/`, together with other outputs.

## Reproducibility

- Fixed input resolution 518, official Depth Anything V2-Small weights
- Farneback optical flow with forward-backward threshold = 1.5 px
- Sky filter threshold $D > 0.1$
- All metrics computed on valid non-NaN depth pixels

## Limitations & Next Steps

This baseline outputs relative depth only, with no absolute metric scale. Per-frame inference causes noticeable temporal instability.

Follow-up work:

1. Integrate Video Depth Anything for improved temporal consistency
2. Explore metric-depth estimation and scale calibration strategies

## References

- Depth Anything V2 (NeurIPS 2024)
- Farneback dense optical flow (OpenCV)


