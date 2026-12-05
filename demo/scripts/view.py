import open3d as o3d

pcd = o3d.io.read_point_cloud("tennis_pointcloud.ply")
print("points:", len(pcd.points))
o3d.visualization.draw_geometries([pcd])