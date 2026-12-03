# Monocular Metric Depth and Video Consistency

We evaluate calibrated stereo, single-image depth and temporal consistency, then test whether optical-flow fusion improves frame-wise video predictions.

| Experiment | Method and measurements |
|---|---|
| [Classical stereo](Part1_1/README.md) | Middlebury disparity, metric depth, coverage and CPU efficiency |
| [Frame-wise depth](Part1_2/README.md) | Monocular relative depth, flicker and scale drift |
| [Single-image metric depth](Part2_1/README.md) | UniDepthV2, camera intrinsics and NYUv2 accuracy |
| [Video depth](Part2_2/README.md) | Video Depth Anything versus frame-wise Depth Anything V2 on matched frames |
| [Flow-guided fusion](Part3/README.md) | Controlled temporal fusion ablations on two dynamic clips |
| [Application demos](demo/) | 2.5D parallax videos and point clouds |

Each experiment links its dependencies, input preparation and evaluation commands. Classical stereo uses calibrated image pairs. Video inference uses released Small checkpoints, and fusion reuses their cached predictions without additional training.

## Representative results

- [Middlebury disparity, depth and validity](Part1_1/report/figures/adirondack_sgbm.png) and [accuracy and timing tables](Part1_1/results/).
- [Video predictions on five clips](Part2_2/report/figures/a6000_five_clips.png), [self-recorded comparison videos](Part2_2/results/processed_videos/) and [course clip](Part2_2/results/course/).
- [Fusion ablation](Part3/results/ablation_metrics.png) and [per-clip quality and efficiency](Part3/results/per_clip.csv).
