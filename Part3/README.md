# Part 3: Flow-Guided Fusion for Temporally Consistent Depth

We test whether reusing past predictions improves the temporal stability of the frame-wise Depth Anything V2 (DA2)
baseline from Part 2.2. The fusion uses cached predictions and requires no additional training. Its outputs are
relative-depth sequences and visual comparisons.

## Controlled comparisons

The A0–A4 sequence adds history averaging, motion compensation, forward–backward rejection, and photometric
weighting in stages. Video Depth Anything (VDA) provides a separate reference.

| Method | History used at frame t | Weight |
|---|---|---|
| A0 | None, original DA2 | 0 |
| A1 | Previous fused depth, same pixel | 0.5 |
| A2 | Previous fused depth, warped to current pixel | 0.5 on valid warps |
| A3 | A2 + forward–backward rejection | 0.5 on accepted warps |
| A4 | A3 + photometric confidence | 0.5 × exp(−\|residual\| / 0.1) |
| VDA | Part 2.2 video model | reference |

## Results

The evaluation covers two dynamic clips, `bmx-trees` (80 frames) and `tennis` (70 frames), with a shared valid-pixel
mask across methods. Temporal MAE is computed at an evaluation width of up to 320 pixels and averaged equally across
the two clips. Estimated serial FPS combines cached inference time and measured fusion time.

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

A1 reduced temporal MAE from 0.0580 to 0.0405 and had the lowest mean frame-median CV among the fusion variants (0.0939).
Motion-compensated A2 achieved the lowest temporal MAE among A0–A4 at 0.0340, a 41.3% reduction from A0.
Adding forward–backward rejection and photometric weighting yielded 0.0353 for A3 and 0.0385 for A4 on these clips
with the tested parameters. VDA achieved the lowest observed temporal MAE (0.0283) and had the lowest estimated
serial throughput among the evaluated methods (5.2 FPS). [Ablation summary](results/macro_means.csv) ·
[Per-clip measurements](results/per_clip.csv)

![Trade-off](results/tradeoff_plot.png)
*(Left) Flow‑aligned temporal MAE versus estimated serial throughput. (Right) GPU memory breakdown: inference‑peak and post‑fusion peak memory per method. Among our fusion variants, A1 and A2 represent the non-dominated operating points among A1–A4 for MAE and throughput.*

## Qualitative results

![bmx-trees, frame 40](results/bmx-trees/comparison_0040.png)
*RGB / A0 / A1 / A2 and A3 / A4 / VDA / A4 history weight — `bmx-trees`, frame 40.*

![tennis, frame 40](results/tennis/comparison_0040.png)
*Same panel for `tennis`, frame 40.*

- **Ghosting** can appear when averaging across motion boundaries. The comparison panels illustrate the behavior of
  each variant on moving objects and thin structures.
- **Disocclusion** can lead to inconsistent forward and backward flow. When the round-trip check rejects a match,
  A3 and A4 retain the current frame's estimate at that pixel.
- **Photometric agreement** provides a local confidence cue. Similar intensities can occur even when an estimated
  correspondence is inaccurate.

Fusion computes Farnebäck flow at the decoded frame resolution (432 × 240 for these clips). Temporal evaluation
computes Farnebäck flow independently on frames resized to 320 pixels wide. Flow-aligned MAE measures local
consistency in relative depth and can favor smoother predictions. Assessing boundary preservation would require
independent depth-boundary annotations.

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
source ../Part2_2/.venv/bin/activate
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

On reruns, choose new destinations for the fusion and export commands and use the same run path for the exporter and demo. The published tables and figures are under [results](results/). Per-clip CV values come from [per_clip.csv](results/per_clip.csv), and the report uses the equally weighted clip means in [macro_means.csv](results/macro_means.csv). To regenerate the trade-off plot from Part3, run `python scripts/Trade-off.py --input results_new/per_clip.csv --output results_new/tradeoff_plot.png`. The script uses the inference and fusion memory fields separately. See [application demos](../demo/README.md) for both A4 renderers.

Self-recorded and course clips run the same way with `--self-cache`, `--course-cache`, `--course-videos` and
`--clips tree_stastic tree_move inside_stastic inside_move davis_rollercoaster` (spelling from the source files).


## References

- Yang, L., et al. "Depth Anything V2." NeurIPS 2024.
- Chen, S., et al. "Video Depth Anything." 2025.
- Farnebäck, G. "Two-Frame Motion Estimation Based on Polynomial Expansion." SCIA 2003.
