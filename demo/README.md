# Part 3 application demos

Both demos use A4 results on the course clips bmx-trees and tennis. The recorded videos are linked below.

| Demo | Input | Panels |
| --- | --- | --- |
| [Three-panel video](Part3_A4_parallax_demo.mp4) | Synchronized RGB frames and floating-point A4 predictions | RGB, A4 relative depth, 2.5D parallax |
| Four-panel videos ([tree](outputs/final_demo_tree.mp4), [tennis](outputs/final_demo_tennis.mp4)) | One saved Part 3 comparison frame per clip | RGB, 2.5D parallax, orbiting point cloud, depth visualization |

The supplied four-panel inputs match the two Part 3 frame-40 comparison PNGs. The four-panel renderer converts the colorized A4 tile to a grayscale proxy and uses an assumed field of view. Its point clouds have illustrative relative coordinates.

## Reproduce

Run from the repository root. To generate the floating-point A4 arrays and prepared AVI files, follow the [Part 3 reproduction steps](../Part3/README.md) through the fusion run.

    python -m pip install -r demo/requirement.txt
    python demo/scripts/render_part3_a4_demo.py --videos Part3/data/dynamic_videos --run Part3/outputs/a6000_dynamic demo/outputs/Part3_A4_parallax_demo.mp4
    python demo/scripts/compile_demo.py

Both renderers run on CPU. The four-panel script uses Open3D and needs a working desktop display. The three-panel renderer also writes a PNG preview alongside its video.

For the Canvas hand-in, the course requests a separate depth_results.zip containing the processed videos and an application demo.
