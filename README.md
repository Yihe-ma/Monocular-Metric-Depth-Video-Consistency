# Monocular Metric Depth and Video Consistency

We use calibrated stereo to recover depth in metres, benchmark pretrained monocular models, and evaluate how optical-flow fusion affects video depth consistency. The experiments distinguish geometric accuracy, temporal stability, and computational cost.

## Repository guide

| Part | Experiment | Detailed documentation |
|---|---|---|
| 1.1 | Classical stereo with OpenCV StereoBM and StereoSGBM | [Stereo setup and evaluation](Part1_1/README.md) |
| 1.2 | Frame-wise monocular depth baseline | [Frame-wise baseline](Part1_2/README.md) |
| 2.1 | Single-image metric depth and camera intrinsics | [UniDepthV2 evaluation](Part2_1/README.md) |
| 2.2 | Video Depth Anything Small versus frame-wise Depth Anything V2 Small | [Video setup and evaluation](Part2_2/README.md) |
| 3A | Flow-guided fusion and controlled ablations | [Fusion implementation and results](Part3/README.md) |
| Demo | 2.5D parallax videos and point-cloud assets | [Application demo files](demo/) |

Parts 1.1, 2.2, and 3A require no training. Part 1.1 uses classical matchers with camera calibration. Parts 2.2 and 3A use released relative-depth checkpoints without fine-tuning. Model weights, extracted datasets, full inference arrays, and local environments are generated or downloaded during reproduction.

## Part 1.1 | Classical Stereo

We estimate bidirectional disparity on the 15 Middlebury Stereo v3 quarter-resolution training pairs. A one-pixel left–right consistency check flags unreliable matches. We convert valid disparity to depth using the calibrated focal length, baseline, and principal-point offset, then back-project valid pixels into a colored point cloud. A fixed-seed disparity perturbation experiment measures how depth error grows with distance.

### Reproduce the stereo results

Run from the repository root in Windows PowerShell with Python 3.12. The download script retrieves the two official Middlebury Q archives, extracts the calibrated pairs and ground truth, and records file hashes. Inference runs on the CPU. Dependencies are pinned in [Part 1.1 requirements](Part1_1/requirements.txt).

```powershell
cd Part1_1
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_middlebury.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m stereo.run --output outputs/baseline
.\.venv\Scripts\python.exe scripts/verify_outputs.py
```

### Representative stereo outputs

StereoSGBM filtering reduced mean valid-pixel depth RMSE from 0.2131 to 0.1651 m while coverage fell from 75.83% to 63.69%. The full run writes raw and filtered disparity, validity masks, depth arrays, point clouds, accuracy tables, and sensitivity plots. The course CPU benchmark reports 90.21 ms/pair for StereoBM and 291.45 ms/pair for StereoSGBM on an AMD EPYC 7763 with one OpenCV thread. [Accuracy summary](Part1_1/results/metrics_summary.csv) · [CPU efficiency](Part1_1/results/server_cpu_efficiency.csv)

![Adirondack RGB, disparity, metric depth, validity and error](Part1_1/report/figures/adirondack_sgbm.png)

The Adirondack sample contains the left RGB image, camera calibration, filtered depth in metres, a validity mask, and a colored `cloud_m.ply` file that can be rotated in a point-cloud viewer. [Download the point-cloud sample](Part1_1/results/Adirondack_metric_demo.zip) · [Depth sensitivity plot](Part1_1/report/figures/sensitivity.png) · [Failure examples](Part1_1/report/figures/failure_crops.png)

<!-- Part 1.2 reproduction and results can be added here. -->
<!-- Part 2.1 reproduction and results can be added here. -->

## Part 2.2 | Video Depth Anything

We compare Video Depth Anything Small (VDA-S) with frame-wise Depth Anything V2 Small (DA2-S) on four self-recorded indoor and tree-scene clips. The models receive the same decoded frames and resolution settings. Within each clip, evaluation uses common valid pixels and visualization uses a fixed shared color range after whole-clip normalization. The predictions represent relative depth.

### Set up the video environment

From a fresh checkout, run from the repository root in Linux Bash with Python 3.11 and a CUDA-capable GPU. The recorded runs used PyTorch 2.5.1 with CUDA 12.4, torchvision 0.20.1, and FP16 autocast on an NVIDIA RTX A6000. The source revisions and official Small checkpoint downloads are specified below. [Part 2.2 requirements](Part2_2/requirements.txt) · [Weight downloader](Part2_2/scripts/download_video_depth_weights.py)

```bash
cd Part2_2
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

git clone --depth 1 https://github.com/DepthAnything/Video-Depth-Anything.git third_party/Video-Depth-Anything
git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2.git third_party/Depth-Anything-V2
git -C third_party/Video-Depth-Anything fetch --depth 1 origin 4f5ae23172ba60fd7bc11ef671cca678842c7072
git -C third_party/Depth-Anything-V2 fetch --depth 1 origin a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
git -C third_party/Video-Depth-Anything checkout 4f5ae23172ba60fd7bc11ef671cca678842c7072
git -C third_party/Depth-Anything-V2 checkout a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
python scripts/download_video_depth_weights.py
```

### Run inference, evaluate, and render

Continue in `Part2_2/` with the environment active. The four input MP4s are included. The commands select frames at 10 FPS, retain up to 64 per clip, and use a 392-pixel model input setting with a 640-pixel decoded long-side cap. Per-clip manifests record the inference timings, peak GPU memory and checkpoint sizes. [Input clips](Part2_2/self_video/)

```bash
for clip in tree_stastic tree_move inside_stastic inside_move; do
  python -m video_depth.run --input "self_video/$clip.mp4" \
    --output "outputs/video_depth_self/$clip" --target-fps 10 \
    --max-frames 64 --max-res 640 --input-size 392 --eval-every 8
done
python scripts/summarize_video_depth.py
python scripts/render_video_depth_videos.py --destination results/processed_videos
python -m unittest discover -s tests -v
```

The course-provided rollercoaster is a supplementary stress test. The five-clip plotting script uses the four primary runs and the supplementary run recorded on an RTX A6000. Run these commands from `Part2_2/` on the course server. [Supplementary results](Part2_2/results/course/)

```bash
cp /data/disk1/shared/aiaa3201/project3_depth/davis_rollercoaster.mp4 self_video/
echo '7268cbecd9806a1e90a416de50dc02e50b4ae01428d5971837cf679dd0c87cb8  self_video/davis_rollercoaster.mp4' | sha256sum -c -
python -m video_depth.run --input self_video/davis_rollercoaster.mp4 \
  --output outputs/course/davis_rollercoaster --target-fps -1 \
  --max-frames 70 --max-res 640 --input-size 392 --eval-every 8
python scripts/render_video_depth_videos.py --runs outputs/course --clips davis_rollercoaster --destination results/course
python scripts/plot_a6000_clips.py
```

### Representative video outputs

Across the four self-recorded clips (229 selected frames), VDA-S lowered flow-aligned temporal MAE on every clip. Its frame-median variation was higher on the moving tree clip. The supplemental course clip had 27.4% mean common valid coverage, and its small VDA-S normalization divisor makes the temporal error sensitive to scaling. [Per-clip metrics](Part2_2/results/summary.csv) · [Self-recorded comparison videos](Part2_2/results/processed_videos/) · [Median-depth traces](Part2_2/report/figures/a6000_five_median_traces.png)

| Model | FPS | ms/frame | Peak GPU memory (MiB) | Checkpoint (MB) | Network input (W × H) |
|---|---:|---:|---:|---:|---|
| DA2-S | 22.09 | 45.28 | 291.9 | 99.22 | 392 × 700 |
| VDA-S | 11.08 | 90.27 | 3071.4 | 116.44 | 392 × 700 |

![RGB and relative-depth predictions for five clips](Part2_2/report/figures/a6000_five_clips.png)

## Part 3A | Flow-Guided Fusion

We fuse the current DA2 prediction with the previous fused frame. A0 is the frame-wise baseline, A1 averages at the same pixel, A2 adds optical-flow warping, A3 rejects inconsistent round-trip matches, and A4 weights the accepted history by photometric agreement. The maximum history weight is 0.5, the round-trip threshold is one pixel at fusion resolution, and the photometric decay scale is 0.1 for intensities in [0, 1]. VDA-S serves as a reference. Fusion and temporal evaluation each compute Farnebäck flow at their working resolution. [Recorded run settings](Part3/results/run.json)

### Reproduce the ablation

From `Part2_2/` with its video environment active, switch to `Part3/`. The course `dynamic_clips` directory supplies numbered RGB frames and matching mask folders for `bmx-trees` and `tennis`. The packaging script verifies lossless RGB decoding. It records mask hashes for provenance. The fusion method uses RGB and the cached model predictions. [Part 3 requirements](Part3/requirements.txt)

```bash
cd ../Part3
PART2=../Part2_2
SOURCE=/data/disk1/shared/aiaa3201/project3_depth/dynamic_clips
python -m pip install -r requirements.txt
python scripts/prepare_dynamic.py --source "$SOURCE" --output data/dynamic_videos --fps 24
for spec in bmx-trees:80 tennis:70; do
  clip=${spec%:*}
  frames=${spec#*:}
  python "$PART2/video_depth/run.py" --input "data/dynamic_videos/$clip.avi" \
    --output "cache/$clip" --target-fps -1 --max-frames "$frames" \
    --max-res 640 --input-size 392 --eval-every 8
done
python scripts/run.py --part2 "$PART2" --dynamic-cache cache --dynamic-videos data/dynamic_videos \
  --clips bmx-trees tennis --output outputs/a6000_dynamic
python scripts/export_results.py --run outputs/a6000_dynamic --cache cache --output results_new
```

### Representative ablation outputs

On the two dynamic clips, A2 reduced mean temporal MAE from 0.0580 to 0.0340. A3 and A4 scored 0.0353 and 0.0385 under the same evaluation mask and fixed settings. VDA-S recorded the lowest observed MAE of 0.0283. The per-clip efficiency table reports model inference and fusion memory separately, along with model size, resolution, and estimated serial FPS and latency. [Ablation summary](Part3/results/macro_means.csv) · [Per-clip metrics and efficiency](Part3/results/per_clip.csv)

![Part 3 error and frame-median variation across all methods](Part3/results/ablation_metrics.png)

[View bmx-trees comparison](Part3/results/bmx-trees/comparison.mp4) · [View tennis comparison](Part3/results/tennis/comparison.mp4) · [View a bmx-trees crop](Part3/results/bmx-trees/detail_0040.png)

<!-- Part 3 application demo reproduction can be added here. -->
