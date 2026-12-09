import os
import cv2
import numpy as np
import torch
import csv
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depth_anything_v2.dpt import DepthAnythingV2

# ===================== 配置区 =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DAVIS_VIDEO = os.path.join(BASE_DIR, "davis_rollercoaster.mp4")
MODEL_WEIGHT = os.path.join(BASE_DIR, "depth_anything_v2_vits.pth")
# 输出到新的文件夹，方便对比
OUTPUT_ROOT = os.path.join(BASE_DIR, "output_depth_davis_fixed")

MODEL_TYPE = "vits"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEPTH_VIS_RANGE = (0.0, 10.0)
# ==================================================

def load_model():
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    }
    print(f"Loading model on {DEVICE}...")
    model = DepthAnythingV2(**model_configs[MODEL_TYPE])
    model.load_state_dict(torch.load(MODEL_WEIGHT, map_location="cpu"))
    return model.to(DEVICE).eval()


def depth_to_color(depth, vis_range=None):
    if vis_range is not None:
        vmin, vmax = vis_range
        depth_norm = np.clip(depth, vmin, vmax) / (vmax - vmin + 1e-8)
    else:
        depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def calc_opw(depth_t, depth_t1, flow_fwd, flow_bwd, fb_thresh=1.5):
    h, w = depth_t.shape
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    grid_x, grid_y = grid_x.astype(np.float32), grid_y.astype(np.float32)

    map_x = grid_x + flow_bwd[..., 0]
    map_y = grid_y + flow_bwd[..., 1]
    warp_fwd_x = cv2.remap(flow_fwd[..., 0], map_x, map_y, cv2.INTER_LINEAR)
    warp_fwd_y = cv2.remap(flow_fwd[..., 1], map_x, map_y, cv2.INTER_LINEAR)
    fb_error = np.sqrt((warp_fwd_x + flow_bwd[..., 0]) ** 2 + (warp_fwd_y + flow_bwd[..., 1]) ** 2)
    valid_mask = fb_error < fb_thresh

    map_x = grid_x + flow_fwd[..., 0]
    map_y = grid_y + flow_fwd[..., 1]
    warped_depth = cv2.remap(depth_t1, map_x, map_y, cv2.INTER_LINEAR)
    l1_error = np.abs(depth_t - warped_depth)

    opw_all = np.mean(l1_error[valid_mask]) if np.any(valid_mask) else 0.0
    flow_mag = np.sqrt(flow_fwd[..., 0] ** 2 + flow_fwd[..., 1] ** 2)
    motion_mask = (flow_mag > 0.5) & valid_mask
    opw_motion = np.mean(l1_error[motion_mask]) if np.any(motion_mask) else 0.0

    return opw_all, opw_motion


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    model = load_model()

    print("\n" + "=" * 50)
    print("开始重新处理 DAVIS (过滤天空修正漂移)")
    print("=" * 50)

    if not os.path.exists(DAVIS_VIDEO):
        print(f"Error: 找不到视频 {DAVIS_VIDEO}")
        return

    prefix = "davis_fixed"
    npy_dir = os.path.join(OUTPUT_ROOT, f"{prefix}_depth_npy")
    os.makedirs(npy_dir, exist_ok=True)

    cap = cv2.VideoCapture(DAVIS_VIDEO)
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    if fps_video == 0 or np.isnan(fps_video): fps_video = 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(os.path.join(OUTPUT_ROOT, f"{prefix}_depth.mp4"),
                             cv2.VideoWriter_fourcc(*'mp4v'), fps_video, (w, h))

    csv_path = os.path.join(OUTPUT_ROOT, f"{prefix}_metrics.csv")
    csv_fd = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_fd)
    csv_writer.writerow(["frame_idx", "depth_median", "f2f_diff", "opw_all", "opw_motion", "drift"])

    prev_gray, prev_depth = None, None
    d0_median = None
    opw_all_list, opw_motion_list, drift_list, f2f_diff_list = [], [], [], []
    median_depth_list = []
    qualitative_frames = []

    pbar = tqdm(total=total_frames, desc=f"Processing {prefix}")
    with torch.no_grad():
        for frame_idx in range(total_frames):
            ret, raw_img = cap.read()
            if not ret: break

            depth = model.infer_image(raw_img)
            np.save(os.path.join(npy_dir, f"f{frame_idx:06d}.npy"), depth.astype(np.float32))
            depth_color = depth_to_color(depth, vis_range=DEPTH_VIS_RANGE)
            writer.write(depth_color)

            if frame_idx < 3 or (total_frames // 2 <= frame_idx < total_frames // 2 + 3):
                qualitative_frames.append((raw_img.copy(), depth_color.copy()))

            gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)

            # ================= 核心修改 =================
            # 过滤掉天空或无效区域 (深度 < 0.1)
            valid_depth = depth[depth > 0.1]
            current_median = np.median(valid_depth) if len(valid_depth) > 0 else 1.0
            # ============================================

            median_depth_list.append(current_median)

            if d0_median is None: d0_median = current_median
            drift = current_median / (d0_median + 1e-8)
            drift_list.append(drift)

            if prev_gray is not None:
                flow_fwd = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                flow_bwd = cv2.calcOpticalFlowFarneback(gray, prev_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                opw_all, opw_motion = calc_opw(prev_depth, depth, flow_fwd, flow_bwd)
                opw_all_list.append(opw_all)
                opw_motion_list.append(opw_motion)
                diff = np.abs(depth - prev_depth)
                f2f_diff_list.append(np.mean(diff))
            else:
                opw_all_list.append(np.nan)
                opw_motion_list.append(np.nan)
                f2f_diff_list.append(np.nan)

            csv_writer.writerow(
                [frame_idx, current_median, f2f_diff_list[-1], opw_all_list[-1], opw_motion_list[-1], drift])
            prev_gray, prev_depth = gray, depth
            pbar.update(1)

    cap.release()
    writer.release()
    csv_fd.close()
    pbar.close()

    frames = range(len(f2f_diff_list))
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    axes[0].plot(frames, opw_all_list, label='OPW All', color='purple')
    axes[0].plot(frames, opw_motion_list, label='OPW Motion', color='orange')
    axes[0].set_ylabel("OPW Error");
    axes[0].legend();
    axes[0].grid(alpha=0.3)

    axes[1].plot(frames, drift_list, label='Scale Drift (Fixed)', color='red')
    axes[1].axhline(1.0, color='gray', linestyle='--')
    axes[1].set_ylabel("Drift");
    axes[1].legend();
    axes[1].grid(alpha=0.3)

    axes[2].plot(frames, f2f_diff_list, label='F2F Diff', color='blue')
    axes[2].set_xlabel("Frame");
    axes[2].set_ylabel("F2F Diff");
    axes[2].legend();
    axes[2].grid(alpha=0.3)

    plt.suptitle("Temporal Consistency - DAVIS (Sky Filtered)", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_ROOT, "fig_davis_fixed_temporal.png"), dpi=300)
    plt.close()

    n = len(qualitative_frames)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 5))
    for i, (rgb, depth_color) in enumerate(qualitative_frames):
        axes[0, i].imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
        axes[0, i].axis('off')
        if i == 0: axes[0, i].set_title("RGB Input", loc='left')
        axes[1, i].imshow(cv2.cvtColor(depth_color, cv2.COLOR_BGR2RGB))
        axes[1, i].axis('off')
        if i == 0: axes[1, i].set_title("Pred Depth", loc='left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_ROOT, "davis_fixed_qualitative.png"), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n处理完成！所有输出已保存至: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()