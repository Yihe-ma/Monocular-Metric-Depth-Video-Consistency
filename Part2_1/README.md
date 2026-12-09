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
│   ├── self_captured/                  # self-captured photos (inside*.jpg, outside*.jpg)
│   └── input_fail/                      # hard captures: mirrors, glass, reflective, thin structures
├── results/                             # exported tables and figures
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

- Linux x86-64 with an NVIDIA GPU, Python 3.11, and Git. Use the CUDA 12.8 wheels below and the project dependencies in [requirements.txt](requirements.txt). The archived benchmark records CUDA, FP16, 480 × 640 input (W×H), and 0.349 GiB peak allocated memory.
- ~2.8 GB for `nyu_depth_v2_labeled.mat`; the 428 GB raw RGB-D set is not used.

Run from `Part2_1/`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 xformers==0.0.32.post2 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Data

Download **Labeled dataset** from the [NYU Depth V2 page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) and obtain [splits.mat](http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat). Both files are also available in `/data/disk1/shared/aiaa3201/project3_depth/` on the course server. Put `nyu_depth_v2_labeled.mat` and `splits.mat` (`testNdxs` = 654) under `Part2_1/`. The split is indexed directly. The reference camera matrix used for C0 is $f_x = 518.8579$, $f_y = 519.4696$,
$c_x = 325.5824$, $c_y = 253.7362$ at 640 × 480. The first run downloads the [UniDepthV2 ViT-S weights](https://huggingface.co/lpiccinelli/unidepth-v2-vits14) from Hugging Face.

## Usage

```bash
python scripts/eval_unidepth_nyuv2.py \
    --mat_path ./nyu_depth_v2_labeled.mat --splits_path ./splits.mat \
    --out_dir ./outputs/nyuv2 --self_dir ./self_input/self_captured --max_size 640

python scripts/eval_unidepth_failure_cases.py
```

Run both from Part2_1. The failure script reads self_input/input_fail by default. The mirror and thin-structure files share bytes with the correspondingly documented captures in self_input/self_captured and retain their failure-case names for the runner.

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
8. Hard captures: same C0′/C1 pair, exported as depth maps, relative prediction differences, `.ply` clouds and preview renders.

**Metric definitions.** `Scale ratio` is the mean over images of the per-image median predicted/ground-truth ratio,
ideal at 1.0. `Boundary AbsRel` and `Edge F1` are computed on the union of predicted and ground-truth depth-edge maps,
each thresholded at the 95th percentile of gradient magnitude; they are reported as a discontinuity diagnostic, and
because ground-truth depth holes also produce edges, they are read qualitatively. C0′ on self-captured photos uses a
26 mm-equivalent focal prior (EXIF is not read), i.e. an approximate camera rather than a calibrated one.

## Results

### NYUv2 intrinsics ablation (654 images)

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

C1 has the highest AbsRel and RMSE. Scaling only $f_x$ and $f_y$ by 0.8 improves AbsRel, RMSE and the median-depth scale ratio relative to C0. C0 achieves the best RMSE-log and all three delta scores.

### Focal-length sensitivity

In C1, where the model estimates its own intrinsics, the median predicted focal length is 1.451 times the reference. In the separate sweep of supplied focal lengths, AbsRel rises over the tested range of 0.7 to 1.3. The lowest observed AbsRel occurs at the lower endpoint. The two experiments quantify different effects on this test split. See [the sensitivity plot](results/unidepth_nyuv2/Fig5_Sensitivity.png).

### Self-captured scenes

C0′ uses a 26 mm-equivalent prior, C1 uses none. Scale disagreement on the same camera ranges 0.94×–1.71×, far more
than the qualitative similarity suggests: the maps look convincing in both conditions, their absolute scale is not
interchangeable.

| Image | Median ratio (C1/C0′) | Relative difference |
|---|---|---|
| `inside1.jpg` | 1.204 | 0.212 |
| `inside5(mirror).jpg` | 1.180 | 0.194 |
| `outside1.jpg` | 1.707 | 0.654 |
| `outside3.jpg` | 0.940 | 0.059 |

### Efficiency (480 × 640 W×H as logged, FP16)

| Model | Parameters | Latency | Throughput | Peak GPU memory |
|---|---|---|---|---|
| UniDepthV2-ViT-S | 34.18 M | 37.11 ms | 26.95 FPS | 0.349 GiB |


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
truncated to 0.1–10 m and subsampled every 4 px, so missing far geometry is partly a plotting limit. Part 3 studies temporal consistency using flow-guided fusion.

### Domain gap on raw Kinect frames

One frame sits outside the working range: on the raw, uncropped Kinect images the model can collapse to a near-uniform
depth blob (NYUv2 index 760, AbsRel 4.915). Colour distortion, vignetting and border padding on those frames differ
enough from modern phone photographs that feature extraction degrades. The same checkpoint is detailed on our own
images, so this reads as a preprocessing and domain-gap effect rather than a capacity limit.

## Limitations and scope

- The 0.8 focal multiplier is a tested perturbation on this split.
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
