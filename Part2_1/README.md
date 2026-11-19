# Part 2.1 — Single-Image Metric Depth: UniDepthV2 Intrinsics Analysis

Zero-shot metric depth estimation with the official UniDepthV2-ViT-S checkpoint on the standard 654-image NYUv2 Eigen test split. The module runs a controlled camera-intrinsics ablation (ground-truth K, no K, perturbed K), measures the model's own focal-length prediction bias, sweeps the supplied focal length from 0.7× to 1.3×, tests domain generalization on self-captured indoor and outdoor photographs, and profiles latency, throughput, peak GPU memory, and parameter count. Predictions are raw metric depth: no model fine-tuning, no test-time scale alignment, and no test-time augmentation.

## Requirements

- Python 3.11; package versions are pinned in [requirements.txt](requirements.txt).
- One CUDA-capable GPU. The recorded runs use FP16 mixed precision at 640 × 480 input resolution; ViT-S peaks at about 0.35 GB of GPU memory.
- About 2.8 GB for the NYUv2 labelled archive, plus space for extracted depth maps, checkpoints, and generated results.

Run the commands below from `Part2_1`. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data preparation

The downloader retrieves the single official [NYU Depth V2 labelled MATLAB file](https://cs.nyu.edu/~fergus/datasets/nyu_data.zip) (2.77 GB). The 428 GB raw RGB-D collection is not used and must not be downloaded. After download it checks archive integrity, the presence of the RGB and depth arrays, and the 1449 labelled pairs, then records the source URL, size, and local SHA-256 hash in `data/NYUv2/download_manifest.json`.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_nyuv2.py
```

The preparation script materializes the standard Eigen 654-image test split used by the Depth Anything V2 metric-depth protocol, and stores per-image RGB, ground-truth depth, and the Kinect intrinsics matrix $K$ under `data/NYUv2/eigen_test/`. Intrinsics are kept as the dataset provides them; no focal length is re-estimated from the images. Self-captured test photographs are read from `data/self_captured/` and keep their EXIF-derived intrinsics where available.

Weights are downloaded from the [official UniDepthV2 repository](https://github.com/lpiccinelli-eth/UniDepth) and stored under `checkpoints/`.

```powershell
.\.venv\Scripts\python.exe scripts/download_weights.py
.\.venv\Scripts\python.exe scripts/verify_data.py
```

## Method

1. Load one RGB image and, depending on the condition, the matching $K$. The model returns a metric depth map in metres at the input resolution; invalid or saturated ground-truth depth pixels are excluded from scoring. See [unidepth/model.py](unidepth/model.py).
2. Run four conditions on the same 654 images, differing only in what intrinsics are supplied:
   - **C0 (True K):** ground-truth NYUv2 Kinect intrinsics.
   - **C1 (No K):** no intrinsics; the model predicts the focal length internally.
   - **C2 (K × 0.8) / (K × 1.2):** ground-truth intrinsics uniformly scaled to simulate calibration error.
   Principal point and image size are held fixed in C2 so that only focal length changes. See [unidepth/run.py](unidepth/run.py).
3. Measure the focal-length sensitivity curve by scaling the true focal length over a fixed grid from 0.7× to 1.3× and recomputing the full metric set at each scale. See [unidepth/sensitivity.py](unidepth/sensitivity.py).
4. Measure the model's focal prediction bias by comparing the focal length returned in C1 with the ground-truth focal length for every test image, and reporting the median ratio and its distribution. See [unidepth/focal_bias.py](unidepth/focal_bias.py).
5. Run C0 (estimated intrinsics) and C1 (no intrinsics) on the self-captured images and report the median depth ratio between the two predictions plus their relative difference, which isolates the effect of intrinsic quality from model quality. See [unidepth/self_capture.py](unidepth/self_capture.py).
6. Score metric accuracy with AbsRel, SqRel, RMSE, RMSE-log, and $\delta_1/\delta_2/\delta_3$; absolute scale with the median ratio of predicted to ground-truth depth (reported as `Scale ratio`); and depth discontinuities with a defined edge precision/recall diagnostic, reported as Boundary AbsRel and Edge F1. Boundary AbsRel is AbsRel restricted to ground-truth depth-edge pixels. See [unidepth/metrics.py](unidepth/metrics.py) and [unidepth/boundary.py](unidepth/boundary.py).
7. Render per-image RGB, colour-mapped depth with a fixed range across methods, and relative-error maps; write raw float32 depth to `.npz` so later analysis does not depend on the PNG rendering. See [unidepth/visualization.py](unidepth/visualization.py).
8. Profile end to end at 640 × 480 FP16: synchronize before and after each forward pass, average over repeated runs, and record latency, FPS, peak allocated GPU memory, and parameter count. See [unidepth/profile.py](unidepth/profile.py).

## Evaluation and reproduction

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m unidepth.run --mode smoke --limit 1 --output outputs/smoke
.\.venv\Scripts\python.exe -m unidepth.run --mode nyu_ablation --output outputs/nyu_ablation
.\.venv\Scripts\python.exe -m unidepth.run --mode focal_sweep --output outputs/focal_sweep
.\.venv\Scripts\python.exe -m unidepth.run --mode self_capture --output outputs/self_capture
.\.venv\Scripts\python.exe -m unidepth.profile --runs 100 --output outputs/efficiency
.\.venv\Scripts\python.exe scripts/verify_outputs.py
```

The `smoke` command runs one image and one condition as a wiring check; the ablation command runs all four conditions over the 654 images. The retained local runs are under `outputs/`. Generated data, checkpoints, and full outputs are ignored by Git. Each output directory contains:

- `metrics_summary.csv` and `per_sample_metrics.csv`, the latter including the predicted focal length per image;
- `run_manifest.json` with command, commit, checkpoint hash, precision, resolution, and hardware;
- colour-mapped depth, relative-error maps, and per-image `.npz` depth arrays;
- the ablation bar plot, focal-bias histogram, and sensitivity curve used in the report.

These numbers are **local measurements on the public Eigen split**, computed with this repository's metric code, not a leaderboard entry and not directly comparable to papers that apply scale alignment.

## Results

| Condition | AbsRel ↓ | SqRel ↓ | RMSE ↓ | δ₁ ↑ | Scale ratio | Boundary AbsRel ↓ | Edge F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 (True K) | 0.5417 | 1.1580 | 1.4697 | 0.2985 | 1.1646 | 0.5336 | 0.4167 |
| C1 (No K) | 0.7096 | 1.9792 | 1.7316 | 0.2750 | 1.4317 | 0.6903 | 0.4027 |
| C2 (K × 0.8) | **0.4950** | **0.9665** | **1.4248** | **0.2969** | **1.0556** | **0.4903** | **0.4233** |
| C2 (K × 1.2) | 0.5931 | 1.3865 | 1.5389 | 0.2930 | 1.2569 | 0.5806 | 0.4090 |

RMSE-log for the same conditions is 0.5258, 0.5648, 0.5309, and 0.5331; $\delta_2$ is 0.5551, 0.5181, 0.5546, and 0.5496; $\delta_3$ is 0.7629, 0.7104, 0.7591, and 0.7513. Full rows are in [results/nyu_ablation_metrics_summary.csv](results/nyu_ablation_metrics_summary.csv).

Three observations follow from the table. First, withholding intrinsics is the worst condition, so the model's internal focal-length prediction is not reliable on this data. Second, scaling K by 0.8× beats the ground-truth intrinsics on almost every metric, including scale ratio (1.1646 → 1.0556), which is only explicable as the correction of a systematic bias rather than a genuine improvement in geometry. Third, scaling K by 1.2× moves every metric the other way, so the response is monotone in the scale factor.

The cause of that bias is visible in the focal-bias histogram: the median focal length predicted by the model is 1.451× the ground-truth focal length on NYUv2. Since $1.451 \times 0.8 \approx 1.16$, the 0.8× condition pushes the effective focal length back toward the true scale. The sensitivity curve confirms the same mechanism from the other direction: error grows approximately linearly as the supplied focal scale departs from 1.0.

Self-captured images, C1 versus C0 (estimated intrinsics):

| Image | Median ratio (C1/C0) | Relative difference |
|---|---:|---:|
| `inside1.jpg` | 1.204 | 0.212 |
| `inside5(mirror).jpg` | 1.179 | 0.194 |
| `outside1.jpg` | 1.706 | 0.654 |
| `outside3.jpg` | 0.940 | 0.059 |

The scale disagreement between the two conditions ranges from 0.94× to 1.71× on images taken by the same camera, which is far larger than the qualitative quality difference suggests: the depth maps look convincing in both conditions, yet their absolute scale is not interchangeable.

Efficiency at 640 × 480 FP16, no test-time refinement:

| Model | Parameters | Latency | Throughput | Peak GPU memory |
|---|---:|---:|---:|---:|
| UniDepthV2-ViT-S | 34.18 M | 37.11 ms | 26.95 FPS | 0.349 GB |

![NYUv2 intrinsics ablation, focal prediction bias, and focal-length sensitivity](report/figures/unidepth/Ablation.png)

Additional figures: focal-bias histogram `report/figures/unidepth/Focal_Hist.png`, sensitivity curve `report/figures/unidepth/Sensitivity.png`, self-captured comparison `report/figures/unidepth/inside7_compare.png`, and the raw-Kinect failure case `report/figures/unidepth/Qualitative_1_idx1422.png`. The [report section](report/unidepth_intrinsics.tex) states the protocol and gives the full figure set.

## Reproducibility and limitations

The ablation is deterministic apart from non-deterministic CUDA kernels: repeated runs reproduce the metric rows to the printed precision, while the profiled latency varies by a few milliseconds and is reported as an average over 100 runs. The 0.8× factor is a heuristic tuned on NYUv2 and does not transfer to other cameras or datasets without re-measurement; it corrects a scale bias, not the model's geometry. `Scale ratio` is a median over valid pixels, so a single image can dominate a small sample such as the self-captured set, and the four-image excerpt above is illustrative rather than a generalization claim.

One failure case is worth recording: on raw, uncropped Kinect frames the model can collapse to a near-uniform depth blob (NYUv2 index 760, AbsRel 4.915). The colour distortion, vignetting, and border padding of the raw images differ enough from modern phone photographs that feature extraction degrades. Since the same model produces detailed maps on our own images, the failure appears to be a preprocessing and domain-gap effect rather than a capacity limit. Future work would fine-tune the intrinsics head on the target dataset, add a preprocessing step for legacy RGB-D captures, and replace the fixed 0.8× factor with a learned or calibration-derived scale correction.

## References

- Piccinelli, L., et al. "UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler." arXiv:2502.20110, 2025. [Repository](https://github.com/lpiccinelli-eth/UniDepth).
- Silberman, N., et al. "Indoor Segmentation and Support Inference from RGBD Images." ECCV 2012 — NYU Depth V2. [Dataset page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html).
- Yang, L., et al. "Depth Anything V2." NeurIPS 2024 — source of the standard metric-depth evaluation protocol used here.
- Eigen, D., Puhrsch, C., Fergus, R. "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network." NeurIPS 2014 — origin of the 654-image test split.
- Bibliographic entries used in the [LaTeX report section](report/unidepth_intrinsics.bib).