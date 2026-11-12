# Stereo Geometry and Temporally Consistent Depth

This repository contains two reproducible computer-vision experiments: calibrated stereo depth from rectified image pairs, and temporally consistent monocular video depth. Each experiment has its own environment specification, data instructions, evaluation commands, results, and report section.

| Experiment | Method | Documentation | Representative output |
|---|---|---|---|
| [Part 1.1](Part1_1/README.md) | OpenCV StereoBM and StereoSGBM on Middlebury Stereo v3 | [Setup and evaluation](Part1_1/README.md) | [Disparity and depth comparison](Part1_1/report/figures/adirondack_sgbm.png) |
| [Part 2.2](Part2_2/README.md) | Video Depth Anything Small versus frame-wise Depth Anything V2 Small | [Setup and evaluation](Part2_2/README.md) | [Four-video comparison](Part2_2/report/figures/video_depth_four_clips.png) |

## Repository layout

```text
Part1_1/  stereo code, Middlebury preparation, tests, report, selected results
Part2_2/  video code, four input clips, tests, report, selected results
```

Commands in each experiment's README are run from that experiment's directory. Neither experiment trains a model: Part 1.1 uses classical stereo matchers, while Part 2.2 evaluates released pretrained checkpoints.

## Data and artifacts

The four short input MP4 clips, representative figures, summary tables, and processed comparison videos are included. Middlebury image archives, pretrained checkpoints, complete raw prediction arrays, upstream repository clones, and local Python environments are excluded from version control. The experiment READMEs document how to obtain inputs and regenerate outputs. [Part 1.1 results](Part1_1/results/README.md) and [Part 2.2 results](Part2_2/results/README.md) describe the published artifacts and their interpretation.

## Scope

Part 1.1 produces calibrated depth in metres. Part 2.2 uses **relative-depth** checkpoints; its values and colors do not represent measured metres. The two experiments are independent components of a larger depth-estimation system and do not constitute the complete system or an application demo.
