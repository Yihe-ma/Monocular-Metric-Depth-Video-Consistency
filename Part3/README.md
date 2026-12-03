# Part 3: Flow-Guided Fusion for Temporally Consistent Depth

Code and results for Part 3 (Exploration) of the Monocular Metric Depth project. Part 2.2 predicted each frame
independently with Depth Anything V2 (DA2), so sequences flicker; this part tests whether reusing the previous
estimate stabilises them without training anything. Outputs are depth sequences and visual comparisons only — no
point clouds, no 3D reconstruction.

## Controlled comparisons

Each row adds exactly one component to the row above it.

| Method | History used at frame t | Weight |
|---|---|---|
| A0 | None, original DA2 | 0 |
| A1 | Previous fused depth, same pixel | 0.5 |
| A2 | Previous fused depth, warped to current pixel | 0.5 on valid warps |
| A3 | A2 + forward–backward rejection | 0.5 on accepted warps |
| A4 | A3 + photometric confidence | 0.5 × exp(−\|residual\| / 0.1) |
| VDA | Part 2.2 video model | reference |

## Results

Two dynamic clips (`bmx-trees`, 80 frames; `tennis`, 70), one shared mask for all methods, error computed at ≤320 px.

| Method | Temporal MAE | Frame-median CV (bmx / tennis) | Serial FPS |
|---|---|---|---|
| A0 | 0.0580 | 0.135 / 0.091 | 16.9 |
| A1 | 0.0405 | **0.104 / 0.084** | 16.7 |
| A2 | **0.0340** | 0.122 / 0.084 | 10.5 |
| A3 | 0.0353 | 0.124 / 0.085 | 8.4 |
| A4 | 0.0385 | 0.126 / 0.086 | 8.6 |
| VDA | 0.0283 | 0.056 / 0.028 | 5.2 |

![Ablation metrics](results/ablation_metrics.png)
*Left: flow-aligned temporal MAE. Right: frame-median coefficient of variation (drift).*

**A1** kills the flicker (0.058 → 0.040) and drifts least of the fusion variants, but ghosts moving objects.
**A2** is the best fusion variant: **−41.3%** against A0, because it follows the pixels instead of averaging them.
**A3/A4** reject valid history during fast motion, so they give back part of that gain (0.035, 0.038).
**VDA** is the ceiling at 0.0283 — for a much higher price.

![Trade-off](results/tradeoff_plot.png)
*Temporal MAE vs. serial FPS. Bubble = GPU memory, but VDA's 3056 MiB is full inference while A1–A4 show only the
~6.5 MiB fusion buffer. Among fusion variants only A1 and A2 are undominated.*

## Qualitative results

![bmx-trees, frame 40](results/bmx-trees/comparison_0040.png)
*RGB / A0 / A1 / A2 and A3 / A4 / VDA / A4 history weight — `bmx-trees`, frame 40.*

![tennis, frame 40](results/tennis/comparison_0040.png)
*Same panel for `tennis`, frame 40.*

- **Ghosting:** A1 and A2 double-expose the previous frame; A3/A4 restore one silhouette but stay softer on thin
  structures than VDA.
- **Disocclusions:** newly exposed surfaces fail the round-trip check and keep their unfused estimate; Farnebäck
  mis-warps fast limbs.
- **Texture:** A4's photometric term is unreliable on the graffiti wall, where a small residual is not a misalignment.

Relative-depth stability is not metric accuracy, and fusion and evaluation share one flow field, so smoothness can
flatter the scores; boundary labels would be the independent check, and the course masks are not a substitute.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/run.py` | ablation driver: fusion, metrics, timings, panels |
| `scripts/fusion.py` | A0–A4 recursion, Farnebäck flow, CUDA warping |
| `scripts/evaluation.py` | flow-aligned MAE, drift, boundary scores |
| `scripts/export_results.py` | verifies a run, exports `results/` |
| `scripts/Trade-off.py`, `scripts/prepare_dynamic.py` | efficiency plot, clip packaging |
| `results/` | per-clip tables, `comparison.mp4`, crops, figures, macro means |


## Running

Run these commands from `Part3/` on Linux in the CUDA-enabled [Part 2.2 environment](../Part2_2/README.md). Prepare the two official Small checkpoints and their source repositories as described there. The fusion stage has no additional learned weights. The recorded runs used an RTX A6000. Set `SOURCE` to the directory containing the original numbered frames for both clips.

```bash
PART2=../Part2_2
SOURCE=/data/disk1/shared/aiaa3201/project3_depth/dynamic_clips
python -m pip install -r requirements.txt
python scripts/prepare_dynamic.py --source "$SOURCE" --output data/dynamic_videos --fps 24
for spec in bmx-trees:80 tennis:70; do
  clip=${spec%:*}
  frames=${spec#*:}
  python "$PART2/video_depth/run.py" --input "data/dynamic_videos/$clip.avi" --output "cache/$clip" --target-fps -1 --max-frames "$frames" --max-res 640 --input-size 392 --eval-every 8
done
python scripts/run.py --part2 "$PART2" --dynamic-cache cache --dynamic-videos data/dynamic_videos --clips bmx-trees tennis --output outputs/a6000_dynamic
python scripts/export_results.py --run outputs/a6000_dynamic --cache cache --output results_new
```

The exporter writes a fresh directory. The published tables and figures are under [results](results/). To regenerate the optional trade-off plot, install pandas in the same environment and run `python ../scripts/Trade-off.py` from the directory containing the exported `per_clip.csv`.

Self-recorded and course clips run the same way with `--self-cache`, `--course-cache`, `--course-videos` and
`--clips tree_stastic tree_move inside_stastic inside_move davis_rollercoaster` (spelling from the source files).


## References

- Yang, L., et al. "Depth Anything V2." NeurIPS 2024.
- Chen, S., et al. "Video Depth Anything." 2025.
- Farnebäck, G. "Two-Frame Motion Estimation Based on Polynomial Expansion." SCIA 2003.
