# Part 2.1 — Single-Image Metric Depth: UniDepthV2 Intrinsics Analysis

Zero-shot metric depth with UniDepthV2-ViT-S (`lpiccinelli/unidepth-v2-vits14`) on the 654-image NYUv2 Eigen test
split. We ablate the camera intrinsics supplied to the model (ground-truth $K$, no $K$, perturbed $K$), measure the
model's own focal-length bias, sweep the supplied focal length over 0.7×–1.3×, test self-captured photographs, and
profile latency / memory. Predictions are raw metric depth — no fine-tuning, no test-time scale alignment, no
test-time refinement. A separate qualitative study covers hard captures (mirrors, glass, reflective surfaces, thin
structures) whose geometry breaks even though benchmark numbers look fine.

## Repository Structure

```
Part2_1/
├── scripts/
│   ├── eval_unidepth_nyuv2.py           # ablation, focal bias, sensitivity, self-captured, efficiency
│   └── eval_unidepth_failure_cases.py   # qualitative failure cases + point clouds
├── self_input/
│   ├── self_capture/                    # self-captured photos (inside*.jpg, outside*.jpg)
│   └── input_fail/                      # hard captures: mirrors, glass, reflective, thin structures
├── results/                             # exported tables and figures
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11; pins in [requirements.txt](requirements.txt). One CUDA GPU; recorded runs use FP16 at 640 × 480, peak
  GPU memory ≈ 0.35 GB.
- ~2.8 GB for `nyu_depth_v2_labeled.mat`; the 428 GB raw RGB-D set is not used.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data

Download the labelled archive (2.77 GB) from the [NYU Depth V2 page](https://cs.nyu.edu/~fergus/datasets/nyu_data.zip)
and put `nyu_depth_v2_labeled.mat` plus `splits.mat` (official Eigen split, `testNdxs` = 654) in the repo root. The
split is indexed directly, and intrinsics come from the dataset, never re-estimated: $f_x = 518.8579$, $f_y = 519.4696$,
$c_x = 325.5824$, $c_y = 253.7362$ at 640 × 480. Weights download from the official UniDepth repo on first run.

## Usage

```powershell
.\.venv\Scripts\python.exe scripts/eval_unidepth_nyuv2.py `
    --mat_path ./nyu_depth_v2_labeled.mat --splits_path ./splits.mat `
    --out_dir ./results --self_dir ./self_input/self_capture --max_size 640

.\.venv\Scripts\python.exe scripts/eval_unidepth_failure_cases.py
```

Run both from the repo root. The failure script reads its paths from constants at the top of the file, whose defaults
still expect the old flat layout — set `INPUT_DIR` to `./self_input/input_fail` first (same for the stale
`--self_dir` default `./self_captured`).

`eval_unidepth_nyuv2.py` writes `Table1.md`, `Fig4_Ablation.png`, `Fig5_Sensitivity.png`, `Fig6_Focal_Hist.png`,
`Qualitative_<j>_idx<IDX>.png`, `self_captured_summary.csv`, `self_qualitative/*.png`, `efficiency.json`.
`eval_unidepth_failure_cases.py` writes `<name>_depth.png`, `<name>_pointcloud.png`, `<name>_pointcloud.ply` into
`./fail_test_result`. Generated data and outputs are git-ignored; only `results/` is tracked.

## Method

1. Load RGB (+ optional $K$); the model returns metric depth in metres; invalid/saturated ground-truth pixels are
   excluded.
2. Four conditions on the same 654 images, differing only in intrinsics: **C0** ground-truth Kinect $K$; **C1** no $K$
   (focal predicted internally); **C2** ground-truth $K$ scaled by 0.8× and 1.2× (principal point and image size fixed,
   so only focal changes).
3. Focal sensitivity: rescale the true focal over 0.7×–1.3× and recompute AbsRel at each scale.
4. Focal bias: compare the focal returned in C1 with ground-truth focal per image, report median ratio.
5. Self-captured: run C0′ (K from a 26 mm equivalent prior) and C1; report median depth ratio and relative difference.
6. Metrics: AbsRel, SqRel, RMSE, RMSE-log, $\delta_1/\delta_2/\delta_3$; `Scale ratio` = predicted/ground-truth depth
   median ratio; plus a Boundary AbsRel / Edge F1 discontinuity diagnostic.
7. Efficiency: synchronize around each forward, average repeated runs, report latency, FPS, peak GPU memory,
   parameters.
8. Hard captures: same C0′/C1 pair, exported as depth maps, error maps, `.ply` clouds and preview renders.

**Metric definitions.** `Scale ratio` is the mean over images of the per-image median predicted/ground-truth ratio,
ideal at 1.0. `Boundary AbsRel` and `Edge F1` are computed on the union of predicted and ground-truth depth-edge maps,
each thresholded at the 95th percentile of gradient magnitude; they are reported as a discontinuity diagnostic, and
because ground-truth depth holes also produce edges, they are read qualitatively. C0′ on self-captured photos uses a
26 mm-equivalent focal prior (EXIF is not read), i.e. an approximate camera rather than a calibrated one.

## Results

### NYUv2 intrinsics ablation (654 images, 640 × 480 FP16)

| Condition | AbsRel ↓ | RMSE ↓ | δ₁ ↑ | Scale ratio | Boundary AbsRel ↓ | Edge F1 ↑ |
|---|---|---|---|---|---|---|
| C0 (True K) | 0.5417 | 1.4697 | 0.2985 | 1.1646 | 0.5336 | 0.4167 |
| C1 (No K) | 0.7096 | 1.7316 | 0.2750 | 1.4317 | 0.6903 | 0.4027 |
| C2 (K × 0.8) | **0.4950** | **1.4248** | 0.2969 | **1.0556** | **0.4903** | **0.4233** |
| C2 (K × 1.2) | 0.5931 | 1.5389 | 0.2930 | 1.2569 | 0.5806 | 0.4090 |

| Condition | SqRel ↓ | RMSE-log ↓ | δ₂ ↑ | δ₃ ↑ |
|---|---|---|---|---|
| C0 (True K) | 1.1580 | 0.5258 | 0.5551 | 0.7629 |
| C1 (No K) | 1.9792 | 0.5648 | 0.5181 | 0.7104 |
| C2 (K × 0.8) | **0.9665** | 0.5309 | 0.5546 | 0.7591 |
| C2 (K × 1.2) | 1.3865 | 0.5331 | 0.5496 | 0.7513 |

- **No intrinsics is the worst case**: AbsRel +31% (0.5417 → 0.7096), scale ratio 1.43 — the internal focal prediction
  is unreliable on this data.
- **0.8× K improves almost everything**, including scale ratio (1.1646 → 1.0556). Since the ground-truth $K$ is correct
  by definition, a *worse* camera description should not help: the gain corrects a systematic scale bias, not geometry.
  δ₁ is essentially tied (0.5546 vs 0.5551) and RMSE-log is marginally worse, i.e. absolute scale is bought with a
  little near-range accuracy.
- **1.2× moves every metric the other way**, so the response is monotone in the focal scale.

### Focal bias and its correction

Median predicted focal / ground-truth focal = **1.451×** on NYUv2. Supplying 0.8× $K$ scales the effective focal by
1.451 × 0.8 ≈ 1.16, pulling the predicted scale back toward 1.0; the data supports the direction of the correction,
not its exact size. The sensitivity curve shows the same mechanism: error grows roughly linearly as the supplied focal
scale leaves 1.0. Figures in `results/` (`Fig4_Ablation.png`, `Fig6_Focal_Hist.png`, `Fig5_Sensitivity.png`).

### Self-captured scenes

C0′ uses a 26 mm-equivalent prior, C1 uses none. Scale disagreement on the same camera ranges 0.94×–1.71×, far more
than the qualitative similarity suggests: the maps look convincing in both conditions, their absolute scale is not
interchangeable.

| Image | Median ratio (C1/C0′) | Relative difference |
|---|---|---|
| `inside1.jpg` | 1.204 | 0.212 |
| `inside5(mirror).jpg` | 1.179 | 0.194 |
| `outside1.jpg` | 1.706 | 0.654 |
| `outside3.jpg` | 0.940 | 0.059 |

### Efficiency (640 × 480, FP16, no refinement)

| Model | Parameters | Latency | Throughput | Peak GPU memory |
|---|---|---|---|---|
| UniDepthV2-ViT-S | 34.18 M | 37.11 ms | 26.95 FPS | 0.349 GB |

Real-time, so the intrinsics handling above is the dominant practical constraint, not throughput.

### Physical geometry failures on hard captures

Benchmark numbers stay respectable, but the same model breaks the geometry of out-of-distribution scenes:

- **Mirrors** — physical mirror surface and virtual reflected content are not disentangled; the reflected scene collapses
  onto the mirror plane instead of being reconstructed behind it. Point clouds flatten into a pancake-like sheet and
  fine detail is over-smoothed.
- **Glass** — depth follows the background seen through / reflected by the glass rather than the near-field pane,
  violating the diffuse-surface assumption and producing flying pixels.
- **Reflective surfaces** — same as mirrors: reflected imagery is pasted flat on the object surface, no virtual volume.
- **Thin structures with background glass** — patch-based ViT smoothing erases fine geometry; background behind openings
  is lost (depth truncation) and hollow regions are not always filled.

Colour-mapped depth stays smooth and plausible throughout; the `.ply` clouds are what expose the failure. The fixed-view
matplotlib renders understate it — rotate the clouds in MeshLab or Open3D to see the layered geometry. Clouds are also
truncated to 0.1–10 m and subsampled every 4 px, so missing far geometry is partly a plotting limit. That gap between
visual plausibility and physical geometry motivates the physical-prior and edge-aware refinement of Part 3.

### Domain gap on raw Kinect frames

One frame sits outside the working range: on the raw, uncropped Kinect images the model can collapse to a near-uniform
depth blob (NYUv2 index 760, AbsRel 4.915). Colour distortion, vignetting and border padding on those frames differ
enough from modern phone photographs that feature extraction degrades. The same checkpoint is detailed on our own
images, so this reads as a preprocessing and domain-gap effect rather than a capacity limit.

## Limitations and scope

- **The 0.8× factor is a bias correction calibrated on this split.** Re-measure per camera before reusing it; it
  compensates a scale bias and does not improve the underlying geometry.
- **The self-captured set is small** (four images shown), and `Scale ratio` is a per-image median averaged over images,
  so it is illustrative rather than a generalization claim.
- **The hard cases are qualitative.** Without ground-truth depth the clouds show *that* geometry breaks, not how often.

Follow-up: fine-tune the intrinsics head on the target data, preprocess legacy RGB-D captures, and replace the fixed
0.8× factor with a calibrated correction.

## References

- Piccinelli, L., et al. "UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler." arXiv:2502.20110, 2025. [Repository](https://github.com/lpiccinelli-eth/UniDepth).
- Silberman, N., et al. "Indoor Segmentation and Support Inference from RGBD Images." ECCV 2012 — NYU Depth V2. [Dataset](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html).
- Yang, L., et al. "Depth Anything V2." NeurIPS 2024 — metric-depth evaluation protocol reused here.
- Eigen, D., Puhrsch, C., Fergus, R. "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network." NeurIPS 2014 — origin of the 654-image split.
