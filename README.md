# Monocular Metric Depth and Video Consistency

Dense metric depth estimation from monocular images & videos, addressing scale ambiguity, temporal flicker, scale‑drift, and depth‑aware downstream applications. No foundation model fine‑tuning; all deep learning uses public pre‑trained checkpoints.

## Repository Guide

| Module | Experiment | Detailed Documentation |
| --- | --- | --- |
| **Part 1.1** | Classical stereo reconstruction (StereoBM / StereoSGBM) | [Part1_1/README.md](Part1_1/README.md) |
| **Part 1.2** | Frame‑wise monocular depth baseline & temporal diagnosis | [Part1_2/README.md](Part1_2/README.md) |
| **Part 2.1** | Single‑image zero‑shot metric depth with UniDepthV2, intrinsics ablation | [Part2_1/README.md](Part2_1/README.md) |
| **Part 2.2** | Video depth: Video‑Depth‑Anything‑Small vs frame‑wise Depth‑Anything‑V2‑Small | [Part2_2/README.md](Part2_2/README.md) |
| **Part 3A** | Flow‑guided temporal fusion with controlled ablation study | [Part3/README.md](Part3/README.md) |
| **Demo** | Depth‑aware application: point‑cloud export & 2.5D parallax rendering | [demo/README.md](demo/README.md) |

Generated outputs, model weights and datasets are git‑ignored and will be downloaded/generated locally during reproduction.

## Part 1.1 | Classical Stereo

Evaluate classical stereo matching on Middlebury Stereo v3 quarter‑resolution training set. Apply left‑right consistency check to reject unreliable disparity matches, convert disparity to metric depth using calibration parameters, reconstruct colored point clouds, and analyse depth error sensitivity over increasing scene distance. Runs purely on CPU.

### Reproduction (Windows PowerShell, Python3.12)

```
cd Part1_1
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_middlebury.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m stereo.run --output outputs/baseline
.\.venv\Scripts\python.exe scripts/verify_outputs.py
```

### Key Results

| Method and stage | Valid coverage | Depth RMSE on valid pixels |
| --- | --- | --- |
| StereoBM, raw | 58.98% | 0.2170 m |
| StereoBM, left‑right filtered | 50.28% | 0.1851 m |
| StereoSGBM, raw | 75.83% | 0.2131 m |
| StereoSGBM, left‑right filtered | 63.69% | **0.1651 m** |

Left‑right filtering reduces depth error at the cost of lower valid pixel coverage. Depth error grows significantly with scene distance.

- Runtime: StereoBM 90.21 ms/pair; StereoSGBM 291.45 ms/pair (AMD EPYC 7763 CPU)
- Outputs: disparity maps, metric depth arrays, validity masks, colored PLY point clouds, sensitivity plots.

## Part 1.2 | Frame‑wise Monocular Depth Baseline & Temporal Diagnosis

Run Depth‑Anything‑V2‑Small independently on each frame to produce relative depth. Measure frame‑to‑frame flicker, optical‑flow‑warped error and median scale‑drift on static‑camera / moving‑camera self‑captured clips and public dynamic sequences. Implements foreground‑median filtering to fix spurious scale‑drift artifacts caused by over‑exposed sky regions.

### Reproduction (Linux, Python3.11 + CUDA GPU)

```
cd Part1_2
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/eval_temporal.py
python scripts/davis_fixed_eval.py
```

### Key Results

Static‑camera videos maintain good temporal stability; moving‑camera and high‑motion scenes suffer heavy flicker and scale drift. Thin structures and sky content are major failure sources.

| Clip | Camera | F2F | Drift% | OPW_all |
| --- | --- | --- | --- | --- |
| Indoor | static | 0.0088 | 7.17 | 0.0106 |
| Indoor | moving | 0.0830 | 48.80 | 0.0684 |
| bmx‑trees | dynamic | 0.3332 | 37.36 | 0.2360 |

> 
> Metrics are for relative‑depth internal comparison only, without per‑sequence scale‑and‑shift alignment.

- Outputs: raw relative depth maps, temporal metric CSV, drift curve plots, difference heatmaps.

## Part 2.1 | Single‑Image Metric Depth with UniDepthV2‑ViT‑S

Zero‑shot metric depth evaluation on NYU Depth V2 Eigen test split (654 images). Perform ablation over camera intrinsics: ground‑truth K, no intrinsics, and perturbed focal length. Analyze focal‑length bias, test self‑captured photos, and investigate qualitative failure cases including mirrors, glass, reflective surfaces and thin structures.

### Reproduction

```
cd Part2_1
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/eval_unidepth_nyuv2.py `
    --mat_path ./nyu_depth_v2_labeled.mat --splits_path ./splits.mat --out_dir ./results
.\.venv\Scripts\python.exe scripts/eval_unidepth_failure_cases.py
```

### Key Results

Supplying correct camera intrinsics strongly improves metric‑depth performance. UniDepthV2 exhibits systematic focal‑length over‑estimation on NYUv2. Visually smooth depth maps can hide physically wrong geometry for mirrors and glass.

| Condition | AbsRel ↓ | RMSE ↓ | δ₁ ↑ | Scale ratio |
| --- | --- | --- | --- | --- |
| C0 (True K) | 0.5417 | 1.4697 | 0.2985 | 1.1646 |
| C1 (No K) | 0.7096 | 1.7316 | 0.2750 | 1.4317 |

- Efficiency: 34.18 M parameters, 37.11 ms latency, peak GPU memory 0.349 GB (FP16, 640×480).
- Outputs: benchmark metric tables, focal sensitivity plots, failure‑case depth maps and PLY point clouds.

## Part 2.2 | Video Depth Anything Comparison

Compare Video‑Depth‑Anything‑Small (VDA‑S, video‑aware model) against frame‑wise Depth‑Anything‑V2‑Small (DA2‑S) over four self‑recorded indoor/outdoor clips. Use fixed visualization range per clip and identical input frames/resolution. Evaluate temporal consistency and GPU resource consumption. A DAVIS roller‑coaster clip acts as supplementary stress test.

### Reproduction (Linux CUDA)

```
cd Part2_2
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
git clone --depth 1 https://github.com/DepthAnything/Video-Depth-Anything.git third_party/Video-Depth-Anything
git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2.git third_party/Depth-Anything-V2
# checkout specified revisions & download weights
python scripts/download_video_depth_weights.py

for clip in tree_stastic tree_move inside_stastic inside_move; do
  python -m video_depth.run --input "self_video/$clip.mp4" \
    --output "outputs/video_depth_self/$clip" --target-fps 10 \
    --max-frames 64 --max-res 640 --input-size 392 --eval-every 8
done
python scripts/summarize_video_depth.py
python scripts/render_video_depth_videos.py --destination results/processed_videos
```

### Key Results

VDA‑S consistently reduces flow‑aligned temporal MAE but consumes substantially more GPU memory and lower inference throughput.

| Model | FPS | ms/frame | Peak GPU memory(MiB) |
| --- | --- | --- | --- |
| DA2‑S (frame‑wise) | 22.09 | 45.28 | 291.9 |
| VDA‑S (video model) | 11.08 | 90.27 | 3071.4 |

- Outputs: normalized relative‑depth sequences, comparison videos, median‑depth trace plots, runtime manifest JSON.

## Part 3A | Flow‑Guided Fusion Ablation

Lightweight post‑processing improvement for frame‑wise DA2‑S baseline. Build incremental pipeline: raw baseline(A0) → pixel‑wise history average(A1) → Farnebäck flow warping(A2) → forward‑backward occlusion rejection(A3) → photometric confidence weighting(A4). Use VDA‑S as upper‑bound reference; evaluate on `bmx‑trees` and `tennis`.

### Reproduction (reuse Part2_2 venv)

```
cd ../Part3
PART2=../Part2_2
SOURCE=/data/disk1/shared/aiaa3201/project3_depth/dynamic_clips
python -m pip install -r requirements.txt
python scripts/prepare_dynamic.py --source "$SOURCE" --output data/dynamic_videos --fps 24
for spec in bmx-trees:80 tennis:70; do
  clip=${spec%:*}; frames=${spec#*:}
  python "$PART2/video_depth/run.py" --input "data/dynamic_videos/$clip.avi" \
    --output "cache/$clip" --target-fps -1 --max-frames "$frames" \
    --max-res 640 --input-size 392 --eval-every 8
done
python scripts/run.py --part2 "$PART2" --dynamic-cache cache --dynamic-videos data/dynamic_videos \
  --clips bmx-trees tennis --output outputs/a6000_dynamic
python scripts/export_results.py --run outputs/a6000_dynamic --output results_new
```

### Key Results

Motion‑compensated fusion A2 delivers large temporal error reduction without training. Occlusion rejection and photometric weighting bring marginal gains and may introduce ghosting on motion boundaries.

| Method | Temporal MAE | Serial FPS |
| --- | --- | --- |
| A0 (DA2‑S baseline) | 0.0580 | 16.9 |
| A2 (flow warping) | **0.0340** | 10.5 |
| VDA‑S (reference) | 0.0283 | 5.2 |

- Outputs: ablation CSV metrics, side‑by‑side comparison videos, trade‑off plot for accuracy‑speed.

## Demo | Depth‑Aware Application

Downstream application built on predicted depth maps. Export colored 3D point‑cloud `.ply` files and generate 2.5D parallax video effects. Open3D is used for point‑cloud visualization.

### Reproduction

```
cd demo
pip install opencv-python numpy open3d
python scripts/point_cloud.py
python scripts/2.5D_parallax.py
python scripts/view.py
```

- Outputs: parallax MP4 videos, colored PLY point‑cloud assets.

## Overall Key Findings

1. Classical stereo: SGBM yields better depth accuracy than BM; consistency filtering trades coverage for precision. Depth error amplifies with distance.
2. Per‑frame monocular depth produces good visual structure yet suffers severe temporal flicker and scale drift on video. Sky regions bias global median statistics.
3. Metric‑depth performance of UniDepthV2 strongly depends on accurate camera intrinsics. Mirrors, glass and reflective surfaces cause physically invalid geometry despite smooth‑looking depth images.
4. Video Depth‑Anything improves temporal consistency but comes with high GPU memory overhead.
5. Flow‑guided post‑fusion is a lightweight alternative: flow‑warped history fusion greatly reduces temporal error, approaching video model performance at moderate compute cost.

## References
1. Hirschmüller, H. “Stereo Processing by Semiglobal Matching and Mutual Information.” TPAMI, 2008.
2. Geiger, A., Lenz, P., and Urtasun, R. “Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite.” CVPR, 2012.
3. Ranftl, R., Bochkovskiy, A., and Koltun, V. “Vision Transformers for Dense Prediction.” ICCV, 2021.
4. Yang, L., Kang, B., Huang, Z., Xu, X., Feng, J., and Zhao, H. “Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data.” CVPR, 2024.
5. Yang, L., Kang, B., Huang, Z., Xu, X., Feng, J., and Zhao, H. “Depth Anything V2.” NeurIPS, 2024.
6. Piccinelli, L., Yang, Y.-H., Sakaridis, C., Segu, M., Li, S., Van Gool, L., and Yu, F. “UniDepth: Universal Monocular Metric Depth Estimation.” CVPR, 2024.
7. Bochkovskii, A., Delaunoy, A., Germain, H., Santos, M., Zhou, Y., Richter, S. R., and Koltun, V. “Depth Pro: Sharp Monocular Metric Depth in Less Than a Second.” ICLR, 2025.
8. Piccinelli, L., et al. “UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler.” arXiv:2502.20110, 2025.
9. Teed, Z., and Deng, J. “RAFT: Recurrent All-Pairs Field Transforms for Optical Flow.” ECCV, 2020.
10. Chen, S., et al. “Video Depth Anything: Consistent Depth Estimation for Super-Long Videos.” CVPR, 2025.
11. Sturm, J., Engelhard, N., Endres, F., Burgard, W., and Cremers, D. “A Benchmark for the Evaluation of RGB-D SLAM Systems.” IROS, 2012.
12. Silberman, N., Hoiem, D., Kohli, P., and Fergus, R. “Indoor Segmentation and Support Inference from RGBD Images.” ECCV, 2012.
13. Farnebäck, G. “Two-Frame Motion Estimation Based on Polynomial Expansion.” SCIA, 2003.

