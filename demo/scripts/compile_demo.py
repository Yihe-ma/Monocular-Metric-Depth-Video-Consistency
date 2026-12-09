from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

def read_input_pair(img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    h, w = img.shape[:2]
    col_w = w // 4
    row_h = h // 2
    border = 32
    rgb_bgr = img[0:row_h, 0:col_w][border:, :]
    a4_bgr = img[row_h:h, col_w:2 * col_w][border:, :]
    depth_gray = cv2.cvtColor(a4_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return rgb_bgr, depth_gray


def generate_clean_25d_frames_original(rgb_bgr, depth_gray, num_frames):
    h, w = rgb_bgr.shape[:2]
    depth_norm = (depth_gray - depth_gray.min()) / (depth_gray.max() - depth_gray.min() + 1e-8)
    depth_norm = np.power(depth_norm, 1.5)

    frame_list = []
    for i in range(num_frames):
        shift = int(20 * np.sin(2 * np.pi * i / num_frames * 2))
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x - shift * (1 - depth_norm)).astype(np.float32)
        map_y = y.astype(np.float32)
        frame = cv2.remap(rgb_bgr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        frame_list.append(frame)
    return frame_list


def build_point_cloud(rgb_bgr, depth_gray):
    h, w = depth_gray.shape
    fov = 60
    fx = w / (2 * np.tan(np.radians(fov) / 2))
    fy = fx
    cx, cy = w / 2, h / 2
    z = (255.0 - depth_gray) * 0.01
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    x_3d = (x - cx) * z / fx
    y_3d = -(y - cy) * z / fy
    z_3d = z
    points = np.stack((x_3d, y_3d, z_3d), axis=-1).reshape(-1, 3)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    colors = rgb.reshape(-1, 3) / 255.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def capture_open3d_frames_fast_left_to_right(pcd, num_frames, window_size=(640, 480)):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=window_size[0], height=window_size[1], visible=True)
    vis.add_geometry(pcd)
    ctr = vis.get_view_control()
    ctr.set_up([0.0, 1.0, 0.0])
    ctr.set_zoom(0.8)

    frames_out = []
    total_angle = 360.0
    t_array = np.linspace(0, total_angle, num_frames)

    for angle_deg in t_array:
        rad = np.radians(angle_deg)
        ctr.set_front([np.cos(rad), 0.0, -np.sin(rad)])
        vis.poll_events()
        vis.update_renderer()
        buf = vis.capture_screen_float_buffer(do_render=True)
        img_np = (np.asarray(buf) * 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        frames_out.append(img_bgr)

    vis.destroy_window()
    return frames_out


def put_red_label(img, text, pos, scale=1.0):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 255), 2, cv2.LINE_AA)


def compose_one(input_png, output_mp4, duration_sec=10, fps=30, out_size=(1280, 960)):
    total_frames = int(duration_sec * fps)
    rgb_bgr, depth_gray = read_input_pair(input_png)

    print(f"create 2.5D，total frames={total_frames}")
    frames_25d = generate_clean_25d_frames_original(rgb_bgr, depth_gray, num_frames=total_frames)

    print("create point cloud，complete 360° surround sequence")
    pcd = build_point_cloud(rgb_bgr, depth_gray)
    pc_frames = capture_open3d_frames_fast_left_to_right(pcd, num_frames=total_frames,
                                                          window_size=(out_size[0] // 2, out_size[1] // 2))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_mp4), fourcc, fps, out_size)
    if not writer.isOpened():
        raise OSError(f"Could not write {output_mp4}")

    half_w = out_size[0] // 2
    half_h = out_size[1] // 2

    for idx in range(total_frames):
        canvas = np.zeros((out_size[1], out_size[0], 3), dtype=np.uint8)

        # upper left = Input RGB
        rgb_small = cv2.resize(rgb_bgr, (half_w, half_h))
        canvas[0:half_h, 0:half_w, :] = rgb_small
        put_red_label(canvas, "Input RGB", (20, 35))

        # upper right = 2.5D
        frame_25d_small = cv2.resize(frames_25d[idx], (half_w, half_h))
        canvas[0:half_h, half_w:, :] = frame_25d_small
        put_red_label(canvas, "2.5D Parallax", (half_w + 20, 35))

        # bottom left = Point Cloud
        pc_small = cv2.resize(pc_frames[idx], (half_w, half_h))
        canvas[half_h:, 0:half_w, :] = pc_small
        put_red_label(canvas, "Point Cloud (360° orbit)", (20, half_h + 35))

        # bottom right = Predicted Depth
        depth_color = cv2.applyColorMap(
            cv2.normalize(depth_gray, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U),
            cv2.COLORMAP_INFERNO
        )
        depth_small = cv2.resize(depth_color, (half_w, half_h))
        canvas[half_h:, half_w:, :] = depth_small
        put_red_label(canvas, "Predicted Depth", (half_w + 20, half_h + 35))

        writer.write(canvas)
    writer.release()
    print(f"output file：{output_mp4}")


if __name__ == "__main__":
    jobs = [
        ("bmx-trees", "final_demo_tree.mp4"),
        ("tennis", "final_demo_tennis.mp4")
    ]
    demo_dir = Path(__file__).resolve().parents[1]
    (demo_dir / "outputs").mkdir(exist_ok=True)
    results = demo_dir.parent / "Part3" / "results"
    for clip, out_mp4 in jobs:
        compose_one(results / clip / "comparison_0040.png", demo_dir / "outputs" / out_mp4, duration_sec=10)
    print("\nAll demo videos have been generated!!")
