# Stereo results

The published CSV files are derived from the retained 15-scene `outputs/baseline/` run:

| File | Contents |
|---|---|
| [metrics_summary.csv](metrics_summary.csv) | Equal-scene averages for StereoBM and StereoSGBM before and after left–right filtering, on all and non-occluded ground-truth pixels. |
| [metrics_common_support.csv](metrics_common_support.csv) | Matcher comparisons restricted to pixels where both produce a valid prediction. |

Metrics are measured at Middlebury quarter resolution; they are not official full-resolution leaderboard scores. Valid-pixel errors should be read together with coverage and bad-pixel rates that include invalid predictions. Regenerate the full result set with the commands in the [experiment README](../README.md).

The [reproducibility audit](reproducibility_audit/REPORT.md) records comparisons of two full runs and two one-scene runs. Prediction arrays and accuracy CSVs matched; timings differed. The duplicate run directories were removed after validation, leaving `outputs/baseline/` as the local full run. Paths in the audit JSON files reflect the directories present when those comparisons were made.
