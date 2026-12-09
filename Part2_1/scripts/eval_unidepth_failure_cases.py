import os
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from tqdm import tqdm
# ==================================
INPUT_DIR = "./self_input/input_fail"  # 玻璃/镜子图片
OUT_DIR = "./fail_test_result"
MAX_SIZE = 640
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = DEVICE.type == "cuda"
# ============================================
from unidepth.models import UniDepthV2
def load_model():
    model_id = "lpiccinelli/unidepth-v2-vits14"
    print(f"Loading UniDepthV2 from {model_id}...")
    model = UniDepthV2.from_pretrained(model_id).to(DEVICE).eval()
    if USE_FP16:
        model = model.half()
    return model
def estimate_k(rgb, f_35mm=26.0):
    H, W = rgb.shape[:2]
    if W >= H:
        fx, fy = W * f_35mm / 36.0, H * f_35mm / 24.0
    else:
        fx, fy = W * f_35mm / 24.0, H * f_35mm / 36.0
    return np.array([[fx, 0, W / 2.0], [0, fy, H / 2.0], [0, 0, 1]], dtype=np.float32)
def resize_keep_aspect(rgb, max_size):
    H, W = rgb.shape[:2]
    scale = min(1.0, max_size / max(H, W))
    if scale >= 1.0: return rgb
    return cv2.resize(rgb, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA)
@torch.no_grad()
def infer_with_camera(model, rgb_np, K_matrix=None):
    rgb_tensor = torch.from_numpy(rgb_np).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    rgb_tensor = rgb_tensor.to(DEVICE)
    if USE_FP16: rgb_tensor = rgb_tensor.half()
    cam_tensor = None
    if K_matrix is not None:
        cam_tensor = torch.from_numpy(K_matrix).float().unsqueeze(0).to(DEVICE)
        if USE_FP16: cam_tensor = cam_tensor.half()
    pred = model.infer(rgb_tensor, camera=cam_tensor) if cam_tensor is not None else model.infer(rgb_tensor)
    return pred["depth"].squeeze().float().cpu().numpy()

def save_color_ply(save_path, rgb, depth, K, step=4):
    H, W = depth.shape
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    u, v = np.meshgrid(np.arange(0, W, step), np.arange(0, H, step))
    z = depth[::step, ::step]
    valid = (z > 0.1) & (z < 10.0)

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    pts = np.stack((x[valid], -y[valid], z[valid]), axis=-1).reshape(-1,3)
    colors = rgb[::step, ::step][valid].reshape(-1,3)

    n_pts = pts.shape[0]
    with open(save_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n_pts}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for i in range(n_pts):
            x_,y_,z_ = pts[i]
            r,g,b = colors[i]
            f.write(f"{x_:.6f} {y_:.6f} {z_:.6f} {int(r)} {int(g)} {int(b)}\n")


def generate_3d_point_cloud(rgb, depth, K, save_path):
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    step = 4
    u, v = np.meshgrid(np.arange(0, W, step), np.arange(0, H, step))
    z = depth[::step, ::step]
    valid = (z > 0.1) & (z < 10.0)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts = np.stack((x[valid], y[valid], z[valid]), axis=-1).reshape(-1, 3)
    colors = rgb[::step, ::step][valid].reshape(-1, 3) / 255.0
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(pts[:, 0], -pts[:, 1], pts[:, 2], c=colors, s=1, alpha=0.8)
    ax.set_zlim([0, 10])
    ax.view_init(elev=10, azim=-90)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    model = load_model()
    exts = (".jpg", ".jpeg", ".png")
    names = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(exts)]
    for name in tqdm(names, desc="Processing"):
        bgr = cv2.imread(os.path.join(INPUT_DIR, name))
        if bgr is None: continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = resize_keep_aspect(rgb, MAX_SIZE)
        K0 = estimate_k(rgb)
        pred_c1 = infer_with_camera(model, rgb, K_matrix=None)
        pred_c0 = infer_with_camera(model, rgb, K_matrix=K0)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f"{name}\nK: estimated f35=26mm", fontsize=14)
        vmin, vmax = 0.1, 10.0
        axes[0, 0].imshow(rgb);
        axes[0, 0].set_title("RGB");
        axes[0, 0].axis("off")
        im1 = axes[0, 1].imshow(pred_c1, cmap="inferno", vmin=vmin, vmax=vmax)
        axes[0, 1].set_title("C1 No K (Metric)");
        axes[0, 1].axis("off")
        fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
        im0 = axes[1, 0].imshow(pred_c0, cmap="inferno", vmin=vmin, vmax=vmax)
        axes[1, 0].set_title("C0' Est. K (Metric)");
        axes[1, 0].axis("off")
        fig.colorbar(im0, ax=axes[1, 0], fraction=0.046, pad=0.04)
        rel_map = np.clip(np.abs(pred_c0 - pred_c1) / (pred_c0 + 1e-6), 0, 1.0)
        imr = axes[1, 1].imshow(rel_map, cmap="jet", vmin=0, vmax=1.0)
        axes[1, 1].set_title("|C0'-C1|/C0' Relative Difference");
        axes[1, 1].axis("off")
        fig.colorbar(imr, ax=axes[1, 1], fraction=0.046, pad=0.04)
        plt.tight_layout()
        base = os.path.splitext(name)[0]
        plt.savefig(os.path.join(OUT_DIR, f"{base}_depth.png"), dpi=200, bbox_inches='tight')
        plt.close()

        # 生成3D点云
        png_path = os.path.join(OUT_DIR, f"{base}_pointcloud.png")
        generate_3d_point_cloud(rgb, pred_c0, K0, png_path)

        ply_path = os.path.join(OUT_DIR, f"{base}_pointcloud.ply")
        save_color_ply(ply_path, rgb, pred_c0, K0, step=4)
        print(f"Save ply: {ply_path}")


if __name__ == "__main__":
    main()
