from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def generate_point_cloud(input_image, output_ply):
    print(f"processing: {input_image} ...")
    img = cv2.imread(str(input_image))
    if img is None:
        print(f"error: cannot find {input_image}")
        return

    h, w = img.shape[:2]
    col_w = w // 4
    row_h = h // 2
    border = 32

    rgb_bgr = img[0:row_h, 0:col_w][border:, :]
    a4_bgr = img[row_h:h, col_w:2 * col_w][border:, :]

    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth_gray = cv2.cvtColor(a4_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    h, w = depth_gray.shape

    fov = 60
    fx = w / (2 * np.tan(np.radians(fov) / 2))
    fy = fx
    cx, cy = w / 2, h / 2

    z = (255.0 - depth_gray) * 0.01

    x, y = np.meshgrid(np.arange(w), np.arange(h))
    x_3d = (x - cx) * z / fx
    y_3d = (y - cy) * z / fy
    points = np.stack((x_3d, y_3d, z), axis=-1).reshape(-1, 3)
    colors = rgb.reshape(-1, 3) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_point_cloud(str(output_ply), pcd)
    print(f"successfully saved as: {output_ply}\n")


if __name__ == "__main__":
    demo_dir = Path(__file__).resolve().parents[1]
    results = demo_dir.parent / "Part3" / "results"
    output = demo_dir / "outputs"
    output.mkdir(exist_ok=True)
    for clip, name in (("bmx-trees", "bmx_trees_pointcloud.ply"), ("tennis", "tennis_pointcloud.ply")):
        generate_point_cloud(results / clip / "comparison_0040.png", output / name)
