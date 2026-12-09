# Part 1.2 — Monocular Frame Baseline: Temporal Consistency

The baseline in this module runs **Depth Anything V2-Small** independently on every frame, producing per-frame
relative depth. We then measure how unstable that depth is over time — flicker, scale drift and
flow-warped error — on self-recorded clips (static vs. moving camera) and public dynamic clips
(`bmx-trees`, `tennis`, `DAVIS`). No temporal state, no test-time scale-and-shift alignment is applied.

For the DAVIS sequence, `scripts/davis_fixed_eval.py` applies a low-value threshold when computing the drift median.

Metrics use the raw relative predictions. Camera motion and correspondence errors can affect the measurements.

## Repository Structure

```
Part1_2/
├── scripts/
│   ├── eval_temporal.py        # Main temporal evaluation pipeline (baseline)
│   ├── davis_fixed_eval.py     # DAVIS drift with a thresholded median
│   └── summarize_archived_results.py  # CSV-backed report table
├── depth_anything_v2/          # Depth Anything V2-Small model source
├── results/                    # Quantitative tables & qualitative figures
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11+
- NVIDIA GPU (tested on RTX A6000, FP32 inference)
- PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.1 wheels
- Fixed input short-side resolution: **518**

## Environment Setup (Remote GPU Linux)

Run from `Part1_2/`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Download the official Depth Anything V2-Small checkpoint and place `depth_anything_v2_vits.pth` at the path configured as `MODEL_WEIGHT` in the scripts. See the [Part 2.2 checkpoint instructions](../Part2_2/README.md).

## Data Preparation

Input video categories:

1. **Self-recorded clips**: indoor static / moving, outdoor static / moving
2. **Public dynamic clips**: `bmx-trees`, `tennis`, `DAVIS`

The four self-recorded MP4s are shared with [Part 2.2](../Part2_2/self_video/). The frame-wise runner maps each to its original room/tree and static/moving result names. If the earlier custom input folder exists under the script directory, it takes precedence.

On the course server, copy the following inputs from `/data/disk1/shared/aiaa3201/project3_depth/` into `Part1_2`.

```bash
SOURCE=/data/disk1/shared/aiaa3201/project3_depth
mkdir -p scripts/dynamic_clips
cp "$SOURCE/davis_rollercoaster.mp4" scripts/
cp -r "$SOURCE/dynamic_clips/bmx-trees" "$SOURCE/dynamic_clips/tennis" scripts/dynamic_clips/
```

Place the checkpoint at `scripts/depth_anything_v2_vits.pth`. The baseline writes working files under `scripts/output_depth/`. The DAVIS re-evaluation writes under `scripts/output_depth_davis_fixed/`.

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

Near-zero predictions in bright sky regions can destabilize the global median. For DAVIS, the evaluator uses only predictions with $D>0.1$ when computing drift. The threshold is a heuristic on relative predictions.

## Evaluation Metrics

1. **Frame-to-Frame (F2F)**: mean absolute depth difference between consecutive frames.

$$F2F_t = \frac{1}{|\Omega|}\sum_{\Omega} |D_t - D_{t-1}|$$

2. **Optical-Flow-Warped Error (OPW)**: the legacy evaluator samples the later prediction on the earlier frame's grid using Farnebäck flow. The round-trip mask is computed on the later grid and applied on the earlier grid, so archived OPW values are provisional. The motion subset uses flow magnitude above 0.5 px.

3. **Scale Drift**:

$$\rho_t = \mathrm{median}(D_t) \,/\, \mathrm{median}(D_0)$$

DAVIS alone uses the thresholded median described above.

**Metric convention**: lower is better for F2F / OPW / Drift%; higher is better for FPS.

## Key Results

| Clip | Camera | F2F | Max drift (%) | Legacy OPW (all) | Legacy OPW (motion) | FPS | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Indoor | static | 0.0088 | 7.17 | 0.0090 | 0.0224 | 3.13 | 413.9 |
| Indoor | moving | 0.0830 | 48.80 | 0.0684 | 0.1119 | 4.58 | 413.6 |
| Outdoor | static | 0.0088 | 4.04 | 0.0092 | 0.0163 | 4.26 | 413.6 |
| Outdoor | moving | 0.0489 | 9.71 | 0.0536 | 0.0655 | 5.24 | 413.6 |
| bmx-trees | dynamic | 0.3332 | 37.36 | 0.2360 | 0.2379 | — | — |
| tennis | dynamic | 0.0910 | 29.04 | 0.0953 | 0.0966 | — | — |
| DAVIS | dynamic | 0.2604 | 7.88 | 0.0337 | 0.0801 | — | — |

The [report summary CSV](results/report_summary.csv) is generated from the archived per-frame CSVs. F2F and OPW average finite rows, and drift is the largest absolute departure from the initial median in percent. FPS and peak allocated memory come from the original paired-run summaries, whose memory field is labeled MB but measured in MiB. The archived dynamic-clip logs have no timing or memory columns.

Regenerate the summary from the repository root.

    python Part1_2/scripts/summarize_archived_results.py > Part1_2/results/report_summary.csv

## Findings

- Static-camera clips stay temporally stable; moving-camera scenes show severe scale drift and flicker.
- Fast-motion scenes with thin structures (`bmx-trees`) produce the largest temporal errors.
- The DAVIS median is sensitive to the bright sky region. Thresholding changes the drift statistic.

## Failure Cases

- Thin structures (branches, bicycle wheels): blurred depth boundaries and frame-to-frame flicker
- Motion blur and dis-occlusion in dynamic sequences
- Large camera motion: unconstrained scale drift caused by per-frame independent inference
- Over-exposed sky: near-zero predictions can destabilize the median

The [archived outputs](results/other%20results/) include the original per-frame CSVs and qualitative figures. See the [bmx-trees comparison](results/other%20results/output_depth/teacher_data/bmx-trees/bmx-trees_qualitative.png) and the [original](results/other%20results/output_depth/teacher_data/davis_rollercoaster/fig_single_temporal.png) and [thresholded](results/other%20results/output_depth_davis_fixed/fig_davis_fixed_temporal.png) DAVIS curves. The thresholded DAVIS run uses the same depth video as the original baseline and has its own drift CSV and plot. The report summary CSV replaces the older static table image.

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
