# Part 2.2 — Video Depth Anything on Self-Recorded Clips

This experiment compares the official **Video Depth Anything Small (VDA-S)** batch model with **frame-wise Depth Anything V2 Small (DA2-S)** on four short self-recorded videos. Both models use released **relative-depth** checkpoints, identical decoded frames, matching inference settings, shared evaluation frames, and one fixed visualization range per clip. The outputs do not represent depth in metres. No training or test-set scale fitting is performed.

## Requirements

The recorded runs used Windows, Python 3.12, an NVIDIA RTX 4060 Laptop GPU, CUDA 11.8, `torch 2.5.1+cu118`, and `torchvision 0.20.1+cu118`. Other pinned packages are listed in [requirements.txt](requirements.txt). The official Small video model and FP16 autocast were selected for the available 8 GB VRAM.

Run commands from `Part2_2`. For the recorded Windows/CUDA configuration:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install a matching official PyTorch build if the operating system or GPU differs. `xformers` was optional and was not used in the recorded runs.

## Data and model preparation

The included [self_video](self_video/) directory contains four portrait MP4 clips at 720×1280 and 30 FPS: `tree_stastic`, `tree_move`, `inside_stastic`, and `inside_move`. The `stastic` spelling is retained from the source filenames. The tree and indoor scenes each have a static-camera and a moving-camera clip.

The runner imports the official repositories at the recorded revisions:

```powershell
git clone --depth 1 https://github.com/DepthAnything/Video-Depth-Anything.git third_party/Video-Depth-Anything
git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2.git third_party/Depth-Anything-V2
git -C third_party/Video-Depth-Anything fetch --depth 1 origin 4f5ae23172ba60fd7bc11ef671cca678842c7072
git -C third_party/Depth-Anything-V2 fetch --depth 1 origin a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
git -C third_party/Video-Depth-Anything checkout 4f5ae23172ba60fd7bc11ef671cca678842c7072
git -C third_party/Depth-Anything-V2 checkout a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
.\.venv\Scripts\python.exe scripts/download_video_depth_weights.py
```

The downloader obtains the official [VDA-S relative checkpoint](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth?download=true) and [DA2-S relative checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth?download=true). It records source URLs, file sizes, and local SHA-256 hashes in `checkpoints/manifest.json`. The recorded weights are 116,440,756 bytes (`13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609`) and 99,218,434 bytes (`715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378`), respectively. The hashes are provenance records, not publisher signatures. Source clones and weights are excluded from Git.

## Inference and evaluation

There is **no training command**: evaluation uses the released checkpoints without fine-tuning. The following commands process each entire clip at 10 selected FPS, cap decoded frames at 360×640, and use a shared 392-pixel model size. Both models receive precisely the same selected frames within each run.

```powershell
foreach ($name in @('tree_stastic','tree_move','inside_stastic','inside_move')) {
  .\.venv\Scripts\python.exe -m video_depth.run `
    --input "self_video/$name.mp4" `
    --output "outputs/video_depth_self/$name" `
    --max-frames 64 --target-fps 10 --max-res 640 --input-size 392 --eval-every 8
}
.\.venv\Scripts\python.exe scripts/summarize_video_depth.py
.\.venv\Scripts\python.exe scripts/render_video_depth_videos.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

VDA-S uses the official 32-frame batch window and overlap procedure. The 392-pixel setting corresponds to a 392×700 network tensor for these portrait clips. A 518-pixel test reached approximately 8 GB of allocated VRAM on the recorded machine; the 392-pixel setting provided more headroom. The [runner](video_depth/run.py) records frame selection, resolution, precision, checkpoint hashes, timing, and peak PyTorch-allocated VRAM in each clip's `manifest.json`.

## Metrics and outputs

The raw `vda` and `da2` maps are saved as float32 arrays in each clip's `raw_depths.npz`. For visualization and temporal analysis only, each model is divided by one positive-pixel median computed over the **whole clip**; there is no per-frame rescaling. Both display columns share a single 2nd–98th-percentile color range per clip. The range is fixed across all frames and recorded in the manifest.

Temporal error is the mean absolute difference between adjacent normalized depth maps after Farnebäck optical-flow warping. Forward–backward flow disagreement below one pixel approximates non-occluded support; both methods use the **same valid pixels**. The per-frame positive-pixel median coefficient of variation is reported as a scale-drift proxy. Moving-camera scene changes and flow errors can affect both measures. See [video_depth/run.py](video_depth/run.py) for the protocol and [results/README.md](results/README.md) for the published artifacts.

| Clip | Frames | Temporal MAE, VDA / DA2 ↓ | Median CV, VDA / DA2 ↓ | Common valid pixels |
|---|---:|---:|---:|---:|
| Tree static | 64 | 0.00248 / 0.00645 | 0.00550 / 0.01588 | 98.59% |
| Tree moving | 59 | 0.01023 / 0.02604 | 0.04765 / 0.01948 | 97.23% |
| Indoor static | 58 | 0.00541 / 0.01251 | 0.01419 / 0.01747 | 99.02% |
| Indoor moving | 48 | 0.07403 / 0.14643 | 0.12024 / 0.21849 | 90.55% |

VDA-S has lower flow-aligned temporal error on all four clips. The moving-tree clip is a counterexample for median-scale stability: its VDA-S median CV is higher than DA2-S. Indoor moving-video errors are substantially higher for both methods, and fine foliage and narrow chair structures remain visually difficult. Across the four runs, model-only inference speed was 3.89–5.19 selected FPS for VDA-S and 7.38–7.63 FPS for DA2-S; peak allocated VRAM was approximately 3071 and 292 MiB. Timing excludes decoding, metric computation, and file output.

![RGB and fixed-range depth comparisons for all four clips](report/figures/video_depth_four_clips.png)

The [per-frame median traces](report/figures/video_depth_median_traces.png), [summary CSV](results/summary.csv), and [four processed comparison videos](results/processed_videos/) are included. Full local runs additionally write per-pair errors (`temporal_pairs.csv`), frame medians (`frame_medians.csv`), raw depth arrays, selected-frame PNGs, and fixed-range comparison MP4s under `outputs/video_depth_self/`. The [LaTeX report section](report/video_depth_anything.tex) provides the analysis and limitations.

## Reproducibility

The summary script checks source-video hashes, prediction shapes, evaluation-frame counts, per-pair metrics, and representative image dimensions. An independent rerun of `inside_move` matched both raw arrays, CSVs, and saved comparison frames exactly (25 of 25 stable checks). Measured runtimes are not expected to be identical. Full outputs are generated locally and excluded from the code repository; the included input MP4s, commands, figures, and compact results support reproduction.

## References

- [Video Depth Anything source](https://github.com/DepthAnything/Video-Depth-Anything).
- [Depth Anything V2 source](https://github.com/DepthAnything/Depth-Anything-V2).
- Bibliographic entries used in the [LaTeX report section](report/video_depth_anything.bib).
