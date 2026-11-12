# Video-depth results

The [summary CSV](summary.csv) and [JSON](summary.json) report the four-clip VDA-S versus DA2-S comparison. They include frame counts, flow-aligned temporal error, common valid-pixel fraction, per-frame median variation, inference speed, peak allocated VRAM, and input-video hashes.

The [processed videos](processed_videos/) show RGB, VDA-S, and DA2-S side by side for every selected frame. Each clip uses one color range shared by both methods and fixed across time. Colors represent **relative depth**, not metres. Input MP4s are included in [self_video](../self_video/). The complete floating-point maps and detailed frame-level CSVs can be regenerated using the [experiment commands](../README.md); they are excluded from version control.

These artifacts document the video-depth comparison. They do not contain an application output such as a point cloud or depth-aware rendering.
