# Video-depth report assets

- [video_depth_anything.tex](video_depth_anything.tex) — experimental protocol, four-clip results, efficiency, and limitations.
- [video_depth_anything.bib](video_depth_anything.bib) — bibliography entries used by the section.
- [figures](figures/) — pipeline diagram assets. The summary script generates RGB/depth comparisons and median traces from the selected run.

From `Part2_2`, run `python scripts/summarize_video_depth.py` after evaluating all four clips to verify the underlying data and regenerate the figures. Include `\\input{report/video_depth_anything.tex}` in a LaTeX document with the bibliography entries. Figure paths are relative to `Part2_2`.
