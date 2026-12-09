# Part 3 application demos

Both demos use A4 results on the course clips bmx-trees and tennis. The recorded videos are linked below.

| Demo | Input | Panels |
| --- | --- | --- |
| [Three-panel video](outputs/Part3_A4_parallax_demo.mp4) | Synchronized RGB frames and floating-point A4 predictions | RGB, A4 relative depth, 2.5D parallax |
| Four-panel videos ([tree](outputs/final_demo_tree.mp4), [tennis](outputs/final_demo_tennis.mp4)) | One saved Part 3 comparison frame per clip | RGB, 2.5D parallax, orbiting point cloud, depth visualization |

The four-panel scripts read the [bmx-trees](../Part3/results/bmx-trees/comparison_0040.png) and [tennis](../Part3/results/tennis/comparison_0040.png) frame-40 comparison PNGs directly. The four-panel renderer converts the colorized A4 tile to a grayscale proxy and uses an assumed field of view. Its point clouds have illustrative relative coordinates.

## Reproduce

Run from the repository root. To generate the floating-point A4 arrays and prepared AVI files, follow the [Part 3 reproduction steps](../Part3/README.md) through the fusion run.

Create a separate Python 3.11 environment for the CPU renderers so their OpenCV installation does not conflict with the CUDA experiment environment. On Windows PowerShell:

```powershell
py -3.11 -m venv demo/.venv
.\demo\.venv\Scripts\python.exe -m pip install -r demo/requirement.txt
.\demo\.venv\Scripts\python.exe demo/scripts/render_part3_a4_demo.py --videos Part3/data/dynamic_videos --run Part3/outputs/a6000_dynamic demo/outputs/Part3_A4_parallax_demo.mp4
.\demo\.venv\Scripts\python.exe demo/scripts/compile_demo.py
```

On Linux, use `python3.11` to create the environment and `demo/.venv/bin/python` in the install and render commands. The four-panel script uses Open3D and needs a working desktop display. The three-panel renderer writes a PNG preview alongside its video. See the [published preview](outputs/Part3_A4_parallax_demo.png). The [standalone parallax](scripts/2.5D_parallax.py), [point-cloud export](scripts/point_cloud.py), and [point-cloud viewer](scripts/view.py) use the same paths.

For the Canvas hand-in, the course requests a separate depth_results.zip containing the processed videos and an application demo.
