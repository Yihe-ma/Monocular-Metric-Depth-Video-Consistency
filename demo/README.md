# Depth Demo

Directory layout for demo assets:

```
demo/
├── README.md
├── scripts/
│   ├── 2.5D_parallax.py      # Generate 2.5D parallax MP4 videos
│   └── point_cloud.py        # Export colored 3D point‑cloud PLY files
└── outputs/
   ├── 2.5D_demo_bmx‑trees.mp4
   ├── 2.5D_demo_tennis.mp4
   ├── bmx_trees_pointcloud.ply
   ├──tennis_pointcloud.ply
   └── view.py                        # Load and visualize exported PLY point clouds
```

## Dependencies

```
pip install opencv-python numpy open3d
```

## Usage

1. Generate demo outputs

```
python 2.5D_parallax.py
python point_cloud.py
```

All generated artifacts are saved to `outputs/`.

2. Inspect point clouds

```
python view.py
```

## Input format

Scripts read composite RGB‑depth images (`comparison_tree.png`, `comparison_tennis.png`).
Expected tile layout: top‑left = RGB frame, bottom‑middle = depth prediction.
Tune slicing constants inside scripts if your composite image layout changes.