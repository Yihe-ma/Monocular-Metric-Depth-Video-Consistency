# Part 1.1 — Classical Stereo: Disparity to Depth

Calibrated stereo reconstruction on the 15 Middlebury Stereo v3 quarter-resolution (`Q`) training scenes. The pipeline estimates disparity with OpenCV StereoBM and StereoSGBM, applies an explicit left–right consistency check, converts valid disparity to depth in metres, and evaluates accuracy, coverage, boundaries, efficiency, and depth sensitivity. No model training or pretrained weights are used.

## Requirements

- Python 3.12; package versions are pinned in [requirements.txt](requirements.txt).
- CPU execution; the recorded runs use one OpenCV thread.
- Approximately 45 MB for the two official Middlebury ZIP downloads, plus space for extracted data and generated results.

Run the commands below from `Part1_1`. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data preparation

The downloader retrieves the official [Middlebury image and calibration archive](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip) and [left-view ground-truth archive](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip). It checks ZIP integrity, required files, and the 15 training scenes, then records source URLs, sizes, and local SHA-256 hashes in `data/MiddEval3/download_manifest.json`.

```powershell
.\.venv\Scripts\python.exe scripts/download_middlebury.py
```

Inputs are read from `data/MiddEval3/trainingQ/<scene>/`: `im0.png`, `im1.png`, `calib.txt`, `disp0GT.pfm`, and `mask0nocc.png`. The archives also contain test images; only the 15 public training scenes are evaluated. See [scripts/download_middlebury.py](scripts/download_middlebury.py) and the [Middlebury benchmark](https://vision.middlebury.edu/stereo/submit3/).

## Method

1. Read rectified left and right images and each scene's Q-resolution calibration. StereoBM uses a 15-pixel window; StereoSGBM uses a 5-pixel window with grayscale penalties $P_1=8\cdot5^2$ and $P_2=32\cdot5^2$. The search width comes from the calibration `ndisp`, rounded up to a multiple of 16, without using ground truth. See [stereo/core.py](stereo/core.py).
2. Convert OpenCV's fixed-point disparity to pixels by dividing by 16. Estimate signed left and right disparities independently, identify their invalid sentinels, and retain a left pixel when its mapped right pixel is in bounds and $|d_L+d_R|\leq1$ Q pixel. See [stereo/core.py](stereo/core.py).
3. Convert valid disparity to optical-axis depth using the dataset's principal-point offset:

   ```text
   Z_m = f_px * baseline_mm / (1000 * (d_px + doffs_px))
   ```

   Here `doffs = cx1 - cx0`. The familiar $Z=fB/d$ applies when `doffs` is zero. Invalid depth is stored as `NaN`; no test-time scale fitting, ground-truth hole filling, or extra refinement is applied. See [stereo/core.py](stereo/core.py).
4. Back-project valid RGB pixels to a colored point cloud using the calibrated intrinsics. Analyze how disparity perturbations affect depth as distance increases. See [stereo/visualization.py](stereo/visualization.py) and [stereo/sensitivity.py](stereo/sensitivity.py).

## Evaluation and reproduction

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m stereo.run --scenes Adirondack --output outputs/smoke
.\.venv\Scripts\python.exe -m stereo.run --output outputs/baseline
.\.venv\Scripts\python.exe scripts/verify_outputs.py
```

The `smoke` command checks one scene; the full command evaluates all 15 scenes with both matchers. The retained local full run is `outputs/baseline/`. All generated data and full outputs are ignored by Git. Parameter studies can use separate output directories, for example:

```powershell
.\.venv\Scripts\python.exe -m stereo.run --sgbm-block-size 9 --output outputs/block9
.\.venv\Scripts\python.exe -m stereo.run --lr-threshold 0.5 --output outputs/lr05
```

The evaluation reports disparity EPE/RMSE and bad-pixel rates, metric-depth AbsRel/RMSE and related measures, valid-pixel coverage, and a defined depth-edge precision/recall diagnostic. Results are computed separately on all valid ground-truth pixels and the official non-occluded mask. Missing predictions are also counted in full-support bad-pixel rates. Summary rows average the 15 scenes equally. These are **local Q-resolution measurements**, not official full-resolution Middlebury leaderboard scores. See [stereo/metrics.py](stereo/metrics.py) and [results/README.md](results/README.md).

## Results

| Method and stage | Valid coverage, all region | Depth RMSE on valid pixels |
|---|---:|---:|
| StereoBM, raw | 58.98% | 0.2170 m |
| StereoBM, left–right filtered | 50.28% | 0.1851 m |
| StereoSGBM, raw | 75.83% | 0.2131 m |
| StereoSGBM, left–right filtered | 63.69% | 0.1651 m |

Filtering reduces error on retained pixels but also reduces coverage; the two quantities must be interpreted together. SGBM's raw result covers more ground-truth pixels than BM's. Full numerical summaries are in [results/metrics_summary.csv](results/metrics_summary.csv), and equal-support comparisons are in [results/metrics_common_support.csv](results/metrics_common_support.csv).

![RGB, disparity, depth, validity, and error for Adirondack](report/figures/adirondack_sgbm.png)

Download the [Adirondack SGBM point cloud sample](results/Adirondack_metric_demo.zip) and extract it. Open `cloud_m.ply` in CloudCompare and rotate the scene to compare its geometry with the left RGB image (`im0.png`) and the filtered depth panel in `comparison.png`. The cloud contains 16,285 colored points in left-camera coordinates, measured in metres. The archive also includes the filtered depth array (`depth_lr_m.npy`), the left–right validity mask (`lr_valid.png`) and the Middlebury calibration (`calib.txt`).

Additional figures: [depth sensitivity](report/figures/sensitivity.png) and [failure examples](report/figures/failure_crops.png). A full run also writes `run_manifest.json`, per-scene metrics and timings, raw `.npz` arrays, disparity `.pfm` maps, validity masks, comparison PNGs, and metric colored `.ply` point clouds under `outputs/baseline/`.

## Reproducibility and limitations

Two independent full runs and two one-scene runs produced identical prediction arrays and accuracy metrics; elapsed times differed. The duplicate output directories were removed after verification, while the [audit record](results/reproducibility_audit/REPORT.md) was retained. Left–right rejection can indicate occlusion, ambiguity, or matcher failure. The sensitivity experiment combines an analytic curve, fixed-seed synthetic disparity noise, and measured prediction errors; simulated noise is not a model of every real stereo failure.

## References

- [Middlebury Stereo v3](https://vision.middlebury.edu/stereo/submit3/) and its [calibration notes](https://vision.middlebury.edu/stereo/data/scenes2014/).
- [OpenCV StereoBM](https://docs.opencv.org/4.x/d9/dba/classcv_1_1StereoBM.html) and [StereoSGBM](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html).


## Course server inference efficiency

Both matchers ran on the course server's AMD EPYC 7763 CPU with OpenCV 4.11.0 and one OpenCV thread. Inputs were the 15 Middlebury Q stereo pairs at their original Q dimensions.

| Method | Throughput (pairs/s) | Mean latency (ms/pair) | Peak GPU memory | Model size | Input resolution (W × H) |
|---|---:|---:|---|---|---|
| StereoBM | 11.09 | 90.21 | N/A (CPU) | N/A (no weights) | 347 × 277 to 741 × 497 |
| StereoSGBM | 3.43 | 291.45 | N/A (CPU) | N/A (no weights) | 347 × 277 to 741 × 497 |

Each scene was warmed up once and then timed three times. Throughput is 1,000 divided by the mean of the per-scene median latencies. Timing includes both disparity directions, the consistency check, and depth conversion. It excludes file I/O, plotting, point cloud export, and matcher construction. The 270 saved prediction arrays matched elementwise across the two runs. See the [efficiency CSV](results/server_cpu_efficiency.csv), [per-scene timings](results/server_cpu_timings.csv), [server run manifest](results/server_cpu_run_manifest.json), and [comparison audit](results/reproducibility_audit/local_vs_server_cpu.json).
