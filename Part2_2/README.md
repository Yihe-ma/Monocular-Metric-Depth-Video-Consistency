# Part 2.2 — Video Depth Anything on Self-Recorded Clips

This experiment compares the official **Video Depth Anything Small (VDA-S)** batch model with **frame-wise Depth Anything V2 Small (DA2-S)** on four short self-recorded videos. Both models use released **relative-depth** checkpoints, identical decoded frames, matching inference settings, shared evaluation frames, and one fixed visualization range per clip. The outputs do not represent depth in metres. No training or test-set scale fitting is performed.

## Requirements

The reported runs used Linux, Python 3.11, PyTorch 2.5.1+cu124, torchvision 0.20.1 and FP16 autocast on an NVIDIA RTX A6000. Run the following commands from `Part2_2`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Install a matching official PyTorch build if the operating system or GPU differs. `xformers` was optional and was not used in the recorded runs.

## Data and model preparation

The included [self_video](self_video/) directory contains four portrait MP4 clips at 720×1280 and 30 FPS: `tree_stastic`, `tree_move`, `inside_stastic`, and `inside_move`. The `stastic` spelling is retained from the source filenames. The tree and indoor scenes each have a static-camera and a moving-camera clip.

The runner imports the official repositories at the recorded revisions:

```bash
git clone --depth 1 https://github.com/DepthAnything/Video-Depth-Anything.git third_party/Video-Depth-Anything
git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2.git third_party/Depth-Anything-V2
git -C third_party/Video-Depth-Anything fetch --depth 1 origin 4f5ae23172ba60fd7bc11ef671cca678842c7072
git -C third_party/Depth-Anything-V2 fetch --depth 1 origin a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
git -C third_party/Video-Depth-Anything checkout 4f5ae23172ba60fd7bc11ef671cca678842c7072
git -C third_party/Depth-Anything-V2 checkout a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
python scripts/download_video_depth_weights.py
```

The downloader obtains the official [VDA-S relative checkpoint](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth?download=true) and [DA2-S relative checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth?download=true). It records source URLs, file sizes, and local SHA-256 hashes in `checkpoints/manifest.json`. The recorded weights are 116,440,756 bytes (`13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609`) and 99,218,434 bytes (`715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378`), respectively. The hashes are provenance records, not publisher signatures. Source clones and weights are excluded from Git.

## Inference and evaluation

There is **no training command**: evaluation uses the released checkpoints without fine-tuning. The following commands process each entire clip at 10 selected FPS, cap decoded frames at 360×640, and use a shared 392-pixel model size. Both models receive precisely the same selected frames within each run.

```bash
for name in tree_stastic tree_move inside_stastic inside_move; do
  python -m video_depth.run \
    --input "self_video/$name.mp4" \
    --output "outputs/video_depth_self/$name" \
    --max-frames 64 --target-fps 10 --max-res 640 --input-size 392 --eval-every 8
done
python scripts/summarize_video_depth.py
python scripts/render_video_depth_videos.py --destination results/processed_videos
python -m unittest discover -s tests -v
```

VDA-S uses the official 32-frame batch window and overlap procedure. The 392-pixel setting corresponds to a 392×700 network tensor for these portrait clips. The [runner](video_depth/run.py) records frame selection, resolution, precision, checkpoint hashes, timing, and peak PyTorch-allocated VRAM in each clip's `manifest.json`.

## Metrics and outputs

The raw `vda` and `da2` maps are saved as float32 arrays in each clip's `raw_depths.npz`. For visualization and temporal analysis only, each model is divided by one positive-pixel median computed over the **whole clip**; there is no per-frame rescaling. Both display columns share a single 2nd–98th-percentile color range per clip. The range is fixed across all frames and recorded in the manifest.

Temporal error is the mean absolute difference between adjacent normalized depth maps after Farnebäck optical-flow warping. Forward–backward flow disagreement below one pixel approximates non-occluded support; both methods use the **same valid pixels**. The per-frame positive-pixel median coefficient of variation is reported as a scale-drift proxy. Moving-camera scene changes and flow errors can affect both measures. See [video_depth/run.py](video_depth/run.py) for the protocol and [results/README.md](results/README.md) for the published artifacts.

### RTX A6000 temporal evaluation

| Clip | Frames | Temporal MAE (VDA / DA2) | Median CV (VDA / DA2) | Common valid pixels |
|---|---:|---:|---:|---:|
| tree_stastic | 64 | 0.00248 / 0.00648 | 0.00549 / 0.01583 | 98.6% |
| tree_move | 59 | 0.01022 / 0.02603 | 0.04755 / 0.01952 | 97.2% |
| inside_stastic | 58 | 0.00542 / 0.01256 | 0.01421 / 0.01752 | 99.0% |
| inside_move | 48 | 0.07404 / 0.14649 | 0.12015 / 0.21844 | 90.5% |

The moving-tree clip has higher median CV with VDA-S despite lower temporal MAE. See the [per-clip measurements](results/summary.csv).

### RTX A6000 inference efficiency

Both Small models processed the same 229 frames from the four self-recorded clips using FP16 autocast. Each decoded frame was resized to 360 × 640 pixels before model preprocessing.

| Model | Throughput (FPS) | Amortized time (ms/frame) | Peak allocated GPU memory (MiB) | Checkpoint size (MB) | Network input (W × H) |
|---|---:|---:|---:|---:|---:|
| Depth Anything V2 Small (frame-wise) | 22.09 | 45.28 | 291.9 | 99.22 | 392 × 700 |
| Video Depth Anything Small | 11.08 | 90.27 | 3071.4 | 116.44 | 392 × 700 |

Throughput is the total frame count divided by total model inference time. Each clip contributes its measured inference time and selected frame count. Timing excludes decoding, evaluation, and file output. Peak memory is the maximum PyTorch allocation across the four runs.

On the A6000, Video Depth Anything reduced flow-aligned temporal error on all four clips. It took about twice as long per frame and used 10.5 times as much peak GPU memory as the frame-wise model.

### Course clip comparison

The four self-recorded clips form the primary evaluation. The supplementary course clip contains 70 frames at 24 fps. Both models received the same frames and shared a fixed display range within each clip. At frame 32 the elapsed time is 3.20 s for the self-recorded clips and 1.33 s for the course clip.

![RGB and relative depth for five clips](report/figures/a6000_five_clips.png)

![Frame median traces for five clips](report/figures/a6000_five_median_traces.png)

On the course clip, flow-aligned MAE was 15.19557 for VDA-S and 0.08467 for DA2-S, with 27.4% mean common valid coverage. The small VDA-S clip normalization divisor (0.01375) amplifies differences. The rollercoaster median panel uses a logarithmic vertical axis. Course clip throughput was 4.29 fps for VDA-S and 11.80 fps for DA2-S. The primary efficiency table pools only the four self-recorded clips.

[Four self-recorded comparison videos](results/processed_videos/) · [Processed course video and measurements](results/course/).

#### Reproduce the course run and both five-clip figures

The course server provides the original `davis_rollercoaster.mp4` at the path below. From the experiment directory on that server, copy the input into the working tree and verify its SHA-256 against the published run. The MP4 under `results/course/` is the rendered three-panel output. The renderer looks up the original input by filename under `self_video/`.

```bash
cp /data/disk1/shared/aiaa3201/project3_depth/davis_rollercoaster.mp4 self_video/
echo '7268cbecd9806a1e90a416de50dc02e50b4ae01428d5971837cf679dd0c87cb8  self_video/davis_rollercoaster.mp4' | sha256sum -c -
python -m video_depth.run --input self_video/davis_rollercoaster.mp4 --output outputs/course/davis_rollercoaster --target-fps -1 --max-frames 70 --max-res 640 --input-size 392 --eval-every 8
python scripts/render_video_depth_videos.py --runs outputs/course --clips davis_rollercoaster --destination results/course
python scripts/plot_a6000_clips.py
```

The final command reads the four A6000 runs under `outputs/video_depth_self/` created by the primary evaluation and the course run under `outputs/course/davis_rollercoaster/`. Each run supplies its manifest, comparison PNG at frame 32, and per-frame medians CSV. For downloaded A6000 outputs stored separately from local benchmarks, pass their locations explicitly:

```bash
python scripts/plot_a6000_clips.py --self-runs outputs/a6000_video_depth_self --course-run outputs/course/davis_rollercoaster
```

## Reproducibility

The summary script checks source-video hashes, prediction shapes, evaluation-frame counts, per-pair metrics, and representative image dimensions. Full outputs are generated locally and excluded from the code repository; the included input MP4s, commands, figures, and compact results support reproduction.

## References

- [Video Depth Anything source](https://github.com/DepthAnything/Video-Depth-Anything).
- [Depth Anything V2 source](https://github.com/DepthAnything/Depth-Anything-V2).
- Bibliographic entries used in the [LaTeX report section](report/video_depth_anything.bib).
