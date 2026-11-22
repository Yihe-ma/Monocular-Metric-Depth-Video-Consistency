# Flow-guided fusion of frame-wise relative depth

This experiment asks whether reusing the previous depth estimate reduces flicker and what that costs in boundary detail and speed. The input is the frame-wise Depth Anything V2 Small (DA2) prediction from Part 2.2. Video Depth Anything Small (VDA) provides a separate temporal reference. The fusion has no learned parameters and requires no training.

## Controlled comparisons

| Method | History used at frame t | History weight |
|---|---|---|
| A0 | None, original DA2 | 0 |
| A1 | Previous fused depth at the same pixel | 0.5 |
| A2 | Previous fused depth warped to the current pixel | 0.5 on valid warps |
| A3 | A2 with forward–backward rejection | 0.5 on accepted warps |
| A4 | A3 with photometric confidence | 0.5 × exp(−absolute grayscale residual / 0.1) on accepted warps |
| VDA | Original Part 2.2 video-model prediction | Separate reference |

All fusion variants start with the same DA2 frame. The update is current + weight × (history − current). At full decoded resolution, backward Farnebäck flow maps a current pixel to the previous frame. Bilinear sampling retrieves its history. A2–A4 discard out-of-bounds warps and require positive depth support. A3–A4 also sample the reverse flow there and reject round-trip errors of 1 pixel or more. A4 compares current and warped previous grayscale on a 0–1 scale. Rejected pixels retain their current prediction. The temporal recursion uses only present and past observations. Whole-clip DA2 scaling for analysis is constant and cancels in the linear fusion.

Compare adjacent rows to isolate smoothing, motion compensation, rejection and confidence respectively. Evaluate both static clips and both moving clips. Preserve the spelling `stastic` used by the source files. Examine per-clip results before averaging. The course rollercoaster is a separate stress test.

## Parameter selection and ablation rationale

The experiment uses fixed heuristic settings selected before the reported dynamic-sequence runs. The settings provide an interpretable starting point for controlled module comparisons. Parameter sensitivity and optimality have not been established. The project specifies flow warping, forward–backward rejection and confidence-weighted fusion; the numerical defaults below are implementation choices made by the team.

| Parameter | Default | Selection rationale and consequence |
|---|---|---|
| Maximum history weight, --alpha | 0.5 | Assign equal weight to the current prediction and accepted history in A1–A3. This provides a transparent starting balance between temporal smoothing and responsiveness. A larger value retains more history and can prolong motion errors. |
| Fusion round-trip threshold, --fb-px | 1.0 pixel | Require the backward flow followed by sampled forward flow to return within one pixel at the full decoded fusion resolution. This rejects geometrically inconsistent history. The threshold controls the trade-off between acceptance and rejection. It is a proxy for correspondence reliability. |
| Photometric decay scale, --photo-sigma | 0.1 | Use a fixed decay scale for the absolute grayscale difference after warping, with intensities divided by 255. A4 progressively reduces history weight as appearance disagreement grows. Brightness changes and repeated textures can make this confidence estimate unreliable. |
| Evaluation round-trip threshold | 1.0 pixel | Keep the evaluation mask fixed for all methods on frames resized to at most 320 pixels wide. This is measured at the evaluation resolution, independently of the fusion threshold. |

At each pixel, the update is D_fused = (1 - w) × D_current + w × D_history. D_history is the previous fused result, so older observations contribute recursively. In A4, accepted pixels use w = alpha × exp(-r / sigma), where r is the aligned grayscale residual on a 0–1 scale. With the defaults, residuals of 0, 0.05, 0.10 and 0.20 produce weights of approximately 0.500, 0.303, 0.184 and 0.068. Rejected correspondences receive zero history weight.

| Controlled comparison | Experimental question |
|---|---|
| A0 → A1 | How much does recursive temporal averaging change flicker and frame-median variation? |
| A1 → A2 | Does motion compensation improve temporal agreement compared with averaging at fixed pixel locations? |
| A2 → A3 | What changes when round-trip inconsistency rejects unreliable history? |
| A3 → A4 | What additional effect comes from reducing accepted history according to appearance agreement? |
| A0–A4 versus VDA | How does lightweight post-processing compare with the reproduced temporal model under the same evaluation protocol? |

All variants share the original DA2 predictions, initialization, frames and normalization scale. Changing the variant enables one additional component, with the other settings held fixed across clips. Evaluation uses common support, and visualizations use a fixed shared range. Confidence weighting also lowers the average history contribution, so A3 → A4 measures the combined effect of adaptive weighting and reduced smoothing. A future matched-mean-weight control would help distinguish these effects.

The current fixed-parameter study establishes the effect of the implemented components on the two tested dynamic sequences. The saved macro averages show temporal MAE of 0.057985 for A0, 0.034035 for A2, 0.038504 for A4 and 0.028291 for VDA. A2 reduces this error by approximately 41.3% relative to A0, while A4 reduces it by 33.6%. A3 and A4 have higher temporal error than A2 under these settings. Any proposed benefit at occlusions or boundaries requires supporting visual or independent boundary evidence.

The results support conclusions restricted to the tested clips and fixed settings. A parameter sweep remains future work. Candidate one-variable comparisons are alpha in {0.25, 0.5, 0.75}, fusion round-trip threshold in {0.5, 1.0, 2.0} pixels, and sigma in {0.05, 0.1, 0.2}. If parameters are selected using development clips, assess the selected configuration on separate clips and retain the fixed evaluation protocol.

## Inputs and environment

Use the existing Linux Part 2.2 environment (Python 3.11, PyTorch 2.5.1+cu124, NumPy 1.26.2, OpenCV 4.11.0) and an available CUDA device. The script reuses the decoding, hashing and normalization functions from `video_depth/run.py` in the directory passed as `--part2`. The original checkpoints were used to create the cached depth maps. No weight downloads or additional Python packages are needed in that environment.

Each clip needs its original MP4 and its corresponding Part 2.2 `manifest.json` and `raw_depths.npz` with float32 arrays `da2` and `vda`. The runner verifies the video SHA-256, frame count, decode stride, FPS, image dimensions and depth medians. It uses the source manifest's evaluation frames and visualization limits. Python source from Part 1.2 is not a dependency.

## Server commands

From local PowerShell in the repository root, copy the new code once:

~~~powershell
scp -P 10084 -r .\Part3 yma775@121.12.5.46:~/
~~~

Log in from PowerShell:

~~~powershell
ssh -p 10084 yma775@121.12.5.46
~~~

On the course server, run the four primary clips and the supplementary clip in one invocation:

~~~bash
"$HOME/part22_course/env/bin/python" "$HOME/Part3/run.py" \
  --part2 "$HOME/part22_course" \
  --self-cache "$HOME/part22_course/outputs/video_depth_self" \
  --course-cache "$HOME/part22_course/outputs/course" \
  --course-videos "$HOME/part22_course/course_video" \
  --clips tree_stastic tree_move inside_stastic inside_move davis_rollercoaster \
  --output "$HOME/Part3/outputs/a6000_ablation"
~~~

For a short first check use only `--clips inside_move` and a fresh output path. Each invocation publishes its output directory after all selected clips finish. Allow storage for four additional float32 sequences (about 1.1 GB decimal for the five existing clips) plus videos and figures. To test a different fixed history weight, change only `--alpha` and the output directory. Keep the fusion settings fixed across clips in the main table.

## Evaluation and artifacts

| File in the output | Interpretation |
|---|---|
| `per_clip.csv`, `macro_means.csv` | Per-method temporal error, drift and common coverage. Macro means weight each clip equally within its group. |
| `<clip>/temporal_pairs.csv` | Mean absolute depth difference after forward-flow alignment for each adjacent pair. The evaluation flow uses at most 320 pixels of width and a fixed 1-pixel round-trip threshold. All six methods share the same mask derived from flow and positive finite DA2/VDA support. Empty pairs have a blank error. |
| `<clip>/frame_medians.csv` | Positive-depth median per selected frame, with its original source index. The drift statistic is the population standard deviation of these medians divided by their mean. Camera motion and changing scene content can also change this statistic. |
| `<clip>/A1_relative.npy` through `A4_relative.npy` | Float32 fused depth maps in the original DA2 relative units. A0 and VDA are already available in the source NPZ. For temporal evaluation A0–A4 use the same positive-pixel whole-clip DA2 median, and VDA uses its own Part 2.2 scale. |
| `<clip>/comparison.mp4`, `comparison_*.png`, `detail_*.png` | Synchronized RGB, five DA2 variants, VDA and A4 history weight. All depth panels use the same fixed Part 2.2 clip range. Higher weight gives brighter colors in the weight panel. Detail crops center on a patch of largest mean absolute A4–A0 change. A large change alone does not establish an error. |
| `<clip>/timings.csv`, `metrics.csv` | Repeated synchronized post-processing times and peak allocated GPU memory, plus cached model size, input dimensions and inference cost. |
| `run.json`, `<clip>/inputs.json` | Run parameters, software versions, GPU, original model manifest, archive fingerprint and source-frame indices. |

Farnebäck runs on one OpenCV CPU thread. Warping, consistency checks and fusion use CUDA float32. Each variant receives a two-frame warm-up followed by three full-clip timing repetitions by default. CPU flow, transfers and the return of fused depth to host memory are timed. Disk I/O, visualization and evaluation are outside the timing window. The estimated serial FPS and amortized milliseconds per frame combine the cached model inference time with the median post-processing time. They describe throughput; first-frame latency is a separate measurement. Inference and fusion peaks are reported separately in MiB. Fusion adds zero checkpoint bytes. Compare timings on the same machine and record any competing load.

## Boundaries and failure analysis

For independent boundary evaluation, select frames with clear depth discontinuities before comparing methods. Trace visible depth boundaries on the RGB images. Store lossless grayscale PNGs at `<annotation_root>/<clip>/<decoded_frame_index>.png`, using the full decoded resolution. Use 255 for reference edges, 128 for evaluated non-edge pixels and 0 for excluded areas. Annotate all visible depth steps inside each evaluated region. Add `--boundaries <annotation_root>` to the run. Only annotated clips receive `boundary_scores.csv`. The default detector flags adjacent positive depth values differing by more than 5% of the larger value. Precision and recall use a two-pixel spatial tolerance; empty predicted sets have undefined precision. Keep these settings identical for all methods.

Review thin structures, newly exposed surfaces and rapid motion in the comparison videos. Check whether A1 leaves ghost edges, whether A3 restores the current-frame estimate at disocclusions, and whether A4 reduces history on brightness changes. Inspect coverage and scale before interpreting an extreme MAE on the supplementary clip. Matching flow-based fusion and evaluation can favor smooth outputs, so use the boundary evidence alongside temporal metrics. Relative-depth stability does not establish absolute metric accuracy.

## Course dynamic sequences

The shared directory contains 80 numbered JPEG frames for bmx-trees and 70 numbered PNG frames for tennis, with matching mask folders. Their source frame rate and mask semantics require independent confirmation. The preparation script records the requested FPS as a playback/inference setting. Masks are fingerprinted for provenance and are not consumed by fusion or used as depth ground truth.

Run the following on the server after copying this Part3 directory to the home directory. Each command is independent. The preparation step creates a new output directory, packages all frames in order using lossless FFV1 and verifies every decoded frame against the original RGB pixels. The inference step reuses the existing Small checkpoints and environment.

~~~bash
"$HOME/part22_course/env/bin/python" "$HOME/Part3/prepare_dynamic.py" --source /data/disk1/shared/aiaa3201/project3_depth/dynamic_clips --output "$HOME/Part3/data/dynamic_videos" --fps 24
~~~

~~~bash
"$HOME/part22_course/env/bin/python" "$HOME/part22_course/video_depth/run.py" --input "$HOME/Part3/data/dynamic_videos/bmx-trees.avi" --output "$HOME/Part3/cache/bmx-trees" --target-fps -1 --max-frames 80 --max-res 640 --input-size 392 --eval-every 8
~~~

~~~bash
"$HOME/part22_course/env/bin/python" "$HOME/part22_course/video_depth/run.py" --input "$HOME/Part3/data/dynamic_videos/tennis.avi" --output "$HOME/Part3/cache/tennis" --target-fps -1 --max-frames 70 --max-res 640 --input-size 392 --eval-every 8
~~~

~~~bash
"$HOME/part22_course/env/bin/python" "$HOME/Part3/run.py" --part2 "$HOME/part22_course" --dynamic-cache "$HOME/Part3/cache" --dynamic-videos "$HOME/Part3/data/dynamic_videos" --clips bmx-trees tennis --output "$HOME/Part3/outputs/a6000_dynamic"
~~~

These sequences are summarized in the dynamic group. For a combined run, supply the self-cache and course paths from the earlier example and list all seven clip names. Preserve cache folders, preparation JSON files and the original inputs when transferring results. New annotations, if supplied for boundary scoring, must use the explicit annotation format above.

## Validation and repository export

Download the server output, cache and prepared video directories before validating locally. Run the export script in the existing local project Python environment, supplying the downloaded paths. It requires NumPy, OpenCV and Matplotlib as listed in requirements.txt.

~~~powershell
python .\Part3\export_results.py --run .\Part3\outputs\a6000_dynamic --cache .\Part3\cache --output .\Part3\results\a6000_dynamic
~~~

The exporter checks cache SHA-256 against run provenance, fused array dimensions, finite values and first-frame identity, recomputes summary statistics from per-pair and per-frame tables, and checks the derived serial throughput. It copies compact CSV/JSON evidence, comparison videos and representative matched overview/crop images into results/, and draws an ablation chart from the downloaded measurements. Validation does not independently recompute optical flow. Review videos and selected frames for boundary blur and ghosting before interpreting a temporal improvement.

Commit source files, requirements.txt, README.md and the verified results directory. Raw cache archives, prepared input videos and full floating-point outputs are ignored by Git. They remain available locally for reproduction and result packaging. Source data are acquired from the course shared path documented above. The 24 FPS preparation setting is an assumption recorded in the preparation JSON.

## Remaining experimental checks

The two course sequences test dynamic scenes. Complete the four self-recorded clips with the server command in the earlier section to test static-camera flicker and moving-camera behavior. Independent boundary scores require annotated frames and --boundaries. Matching masks supplied with the course sequences have unverified semantics and cannot be substituted directly for the specified boundary labels.

Report the measured ablation outcome even if A3 or A4 has a higher temporal error than A2. Rejecting uncertain history can retain more current-frame detail while increasing temporal differences; this explanation requires visual or boundary evidence. No model improvement or accuracy claim is implied by completion of the pipeline.
