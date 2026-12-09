from pathlib import Path

import open3d as o3d

cloud = Path(__file__).resolve().parents[1] / "outputs" / "tennis_pointcloud.ply"
pcd = o3d.io.read_point_cloud(str(cloud))
print("points:", len(pcd.points))
o3d.visualization.draw_geometries([pcd])