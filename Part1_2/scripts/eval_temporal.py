import os
import cv2
import numpy as np
import torch
import csv
import time
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depth_anything_v2.dpt import DepthAnythingV2

# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FOLDER = os.path.join(BASE_DIR, "input")  # 自拍动静视频
DAVIS_VIDEO = os.path.join(BASE_DIR, "davis_rollercoaster.mp4")  # 老师单视频
DYNAMIC_CLIPS_DIR = os.path.join(BASE_DIR, "dynamic_clips")  # 老师序列文件夹
MODEL_WEIGHT = os.path.join(BASE_DIR, "depth_anything_v2_vits.pth")
OUTPUT_ROOT = os.path.join(BASE_DIR, "output_depth")
SHARED_VIDEOS = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "Part2_2", "self_video"))

MODEL_TYPE = "vits"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEPTH_VIS_RANGE = (0.0, 10.0)
DIFF_VIS_MAX = 0.20

plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12})
# ==================================================

def load_model():
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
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


def process_video(video_path_or_dir, save_dir, prefix, model):
    os.makedirs(save_dir, exist_ok=True)
    npy_dir = os.path.join(save_dir, f"{prefix}_depth_npy")
    os.makedirs(npy_dir, exist_ok=True)
    heatmap_dir = os.path.join(save_dir, f"{prefix}_diff_heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)

    is_dir = os.path.isdir(video_path_or_dir)
    if is_dir:
        img_files = sorted([f for f in os.listdir(video_path_or_dir) if f.endswith(('.jpg', '.png'))])
        total_frames = len(img_files)
        fps_video = 30
        raw_img_first = cv2.imread(os.path.join(video_path_or_dir, img_files[0]))
        h, w = raw_img_first.shape[:2]
    else:
        cap = cv2.VideoCapture(video_path_or_dir)
        fps_video = cap.get(cv2.CAP_PROP_FPS)
        if fps_video == 0 or np.isnan(fps_video): fps_video = 30
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(os.path.join(save_dir, f"{prefix}_depth.mp4"),
                             cv2.VideoWriter_fourcc(*'mp4v'), fps_video, (w, h))

    csv_path = os.path.join(save_dir, f"{prefix}_metrics.csv")
    csv_fd = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_fd)
    csv_writer.writerow(["frame_idx", "depth_median", "f2f_diff", "opw_all", "opw_motion", "drift"])

    prev_gray, prev_depth = None, None
    d0_median = None
    opw_all_list, opw_motion_list, drift_list, f2f_diff_list = [], [], [], []
    median_depth_list = []

    # 用于生成报告定性对比图的关键帧缓存
    qualitative_frames = []

    if DEVICE == "cuda": torch.cuda.reset_peak_memory_stats()
    inference_times = []

    pbar = tqdm(total=total_frames, desc=f"Processing {prefix}")
    with torch.no_grad():
        for frame_idx in range(total_frames):
            if is_dir:
                if frame_idx >= len(img_files): break
                raw_img = cv2.imread(os.path.join(video_path_or_dir, img_files[frame_idx]))
                ret = True
            else:
                ret, raw_img = cap.read()
            if not ret: break

            t0 = time.time()
            depth = model.infer_image(raw_img)
            if DEVICE == "cuda": torch.cuda.synchronize()
            inference_times.append(time.time() - t0)

            np.save(os.path.join(npy_dir, f"f{frame_idx:06d}.npy"), depth.astype(np.float32))
            depth_color = depth_to_color(depth, vis_range=DEPTH_VIS_RANGE)
            writer.write(depth_color)

            # 选取前3帧和中间3帧作为定性图素材
            if frame_idx < 3 or (total_frames // 2 <= frame_idx < total_frames // 2 + 3):
                qualitative_frames.append((raw_img.copy(), depth_color.copy()))

            gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
            current_median = np.median(depth)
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

                if frame_idx % 20 == 0 and frame_idx < 100:
                    diff_norm = np.clip(diff / DIFF_VIS_MAX, 0, 1)
                    diff_color = cv2.applyColorMap((diff_norm * 255).astype(np.uint8), cv2.COLORMAP_HOT)
                    cv2.imwrite(os.path.join(heatmap_dir, f"f{frame_idx:06d}_diff.png"), diff_color)
            else:
                opw_all_list.append(np.nan)
                opw_motion_list.append(np.nan)
                f2f_diff_list.append(np.nan)

            csv_writer.writerow(
                [frame_idx, current_median, f2f_diff_list[-1], opw_all_list[-1], opw_motion_list[-1], drift])
            prev_gray, prev_depth = gray, depth
            pbar.update(1)

    if not is_dir: cap.release()
    writer.release()
    csv_fd.close()
    pbar.close()

    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2) if DEVICE == "cuda" else 0
    fps = 1.0 / np.mean(inference_times) if inference_times else 0
    print(
        f"[{prefix.upper()}] Efficiency: FPS={fps:.2f}, Latency={np.mean(inference_times) * 1000:.2f}ms, Peak GPU Memory={peak_mem:.2f}MB")

    # 生成报告用的定性拼图
    if qualitative_frames:
        generate_qualitative_figure(qualitative_frames, save_dir, f"{prefix}_qualitative.png")

    return {"opw_all": opw_all_list, "opw_motion": opw_motion_list,
            "drift": drift_list, "f2f_diff": f2f_diff_list,
            "median_depth": median_depth_list, "fps": fps, "mem": peak_mem}


def generate_qualitative_figure(frames_data, save_dir, filename):
    n = len(frames_data)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 5))

    for i, (rgb, depth_color) in enumerate(frames_data):
        axes[0, i].imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
        axes[0, i].axis('off')
        if i == 0: axes[0, i].set_title("RGB Input", loc='left')

        axes[1, i].imshow(cv2.cvtColor(depth_color, cv2.COLOR_BGR2RGB))
        axes[1, i].axis('off')
        if i == 0: axes[1, i].set_title("Pred Depth", loc='left')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()


def generate_pair_figures(scene_name, save_dir, s1_data, s2_data):
    frames_s1 = range(len(s1_data["f2f_diff"]))
    frames_s2 = range(len(s2_data["f2f_diff"]))

    # OPW 曲线
    plt.figure(figsize=(8, 4))
    plt.plot(frames_s1, s1_data["opw_all"], label='Static - All', color='blue', alpha=0.7)
    plt.plot(frames_s2, s2_data["opw_all"], label='Moving - All', color='red', alpha=0.9)
    plt.plot(frames_s2, s2_data["opw_motion"], label='Moving - Motion Mask', color='red', linestyle='--', alpha=0.7)
    plt.title(f"OPW Error - {scene_name.capitalize()}");
    plt.xlabel("Frame");
    plt.ylabel("OPW L1 Error")
    plt.grid(alpha=0.3);
    plt.legend();
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_opw.png"), dpi=300);
    plt.close()

    # 尺度漂移曲线
    plt.figure(figsize=(8, 4))
    plt.plot(frames_s1, s1_data["drift"], label='Static', color='blue')
    plt.plot(frames_s2, s2_data["drift"], label='Moving', color='red')
    plt.axhline(1.0, color='gray', linestyle='--')
    plt.title(f"Scale Drift - {scene_name.capitalize()}");
    plt.xlabel("Frame");
    plt.ylabel(r"Median Depth Ratio (\(D_t / D_0\))")
    plt.grid(alpha=0.3);
    plt.legend();
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_drift.png"), dpi=300);
    plt.close()

    # 生成直接可用的 LaTeX 表格
    def calc_stats(data_list):
        return {
            "F2F Diff (Mean)": np.nanmean(data_list["f2f_diff"]),
            "Drift (Max % change)": np.nanmax(np.abs(np.array(data_list["drift"]) - 1.0) * 100),
            "FPS": data_list["fps"],
            "Peak Mem (MB)": data_list["mem"]
        }

    s1_stats, s2_stats = calc_stats(s1_data), calc_stats(s2_data)

    # 保存 CSV
    df_metrics = pd.DataFrame([{"Clip": "Static", **s1_stats}, {"Clip": "Moving", **s2_stats}])
    df_metrics.to_csv(os.path.join(save_dir, "temporal_metrics.csv"), index=False)

    # 保存 LaTeX
    with open(os.path.join(save_dir, "table_temporal.tex"), "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write(f"\\caption{{Temporal consistency metrics on {scene_name.capitalize()} clip.}}\n")
        f.write("\\begin{tabular}{lcc}\n\\toprule\n")
        f.write("Metric & Static Camera & Moving Camera \\\\\n\\midrule\n")
        f.write(
            f"F2F Depth Diff ($\\downarrow$) & {s1_stats['F2F Diff (Mean)']:.4f} & {s2_stats['F2F Diff (Mean)']:.4f} \\\\\n")
        f.write(
            f"Max Scale Drift (\\%) ($\\downarrow$) & {s1_stats['Drift (Max % change)']:.2f} & {s2_stats['Drift (Max % change)']:.2f} \\\\\n")
        f.write(f"FPS ($\\uparrow$) & {s1_stats['FPS']:.2f} & {s2_stats['FPS']:.2f} \\\\\n")
        f.write(
            f"Peak GPU Mem (MB) ($\\downarrow$) & {s1_stats['Peak Mem (MB)']:.0f} & {s2_stats['Peak Mem (MB)']:.0f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def generate_single_figures(video_name, save_dir, data):
    frames = range(len(data["f2f_diff"]))
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))

    axes[0].plot(frames, data["opw_all"], label='OPW All', color='purple')
    axes[0].plot(frames, data["opw_motion"], label='OPW Motion', color='orange')
    axes[0].set_ylabel("OPW Error");
    axes[0].legend();
    axes[0].grid(alpha=0.3)

    axes[1].plot(frames, data["drift"], label='Scale Drift', color='red')
    axes[1].axhline(1.0, color='gray', linestyle='--')
    axes[1].set_ylabel("Drift");
    axes[1].legend();
    axes[1].grid(alpha=0.3)

    axes[2].plot(frames, data["f2f_diff"], label='F2F Diff', color='blue')
    axes[2].set_xlabel("Frame");
    axes[2].set_ylabel("F2F Diff");
    axes[2].legend();
    axes[2].grid(alpha=0.3)

    plt.suptitle(f"Temporal Consistency - {video_name}", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_single_temporal.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    model = load_model()

    print("\n" + "=" * 50)
    print("开始处理【自拍动静视频对】")
    print("=" * 50)

    if os.path.exists(INPUT_FOLDER):
        all_files = os.listdir(INPUT_FOLDER)
        stable_videos = [f for f in all_files if f.startswith("stable_") and f.endswith(".mp4")]

        for s_file in stable_videos:
            scene_name = s_file.replace("stable_", "").replace(".mp4", "")
            m_file = f"moving_{scene_name}.mp4"
            if m_file in all_files:
                scene_out_dir = os.path.join(OUTPUT_ROOT, "pairs", scene_name)
                s_path, m_path = os.path.join(INPUT_FOLDER, s_file), os.path.join(INPUT_FOLDER, m_file)

                s1_data = process_video(s_path, scene_out_dir, "stable", model)
                s2_data = process_video(m_path, scene_out_dir, "moving", model)
                generate_pair_figures(scene_name, scene_out_dir, s1_data, s2_data)
                torch.cuda.empty_cache()

    else:
        for scene, static, moving in (
            ("room", "inside_stastic.mp4", "inside_move.mp4"),
            ("tree", "tree_stastic.mp4", "tree_move.mp4"),
        ):
            scene_out = os.path.join(OUTPUT_ROOT, "pairs", scene)
            static_result = process_video(os.path.join(SHARED_VIDEOS, static), scene_out, "stable", model)
            moving_result = process_video(os.path.join(SHARED_VIDEOS, moving), scene_out, "moving", model)
            generate_pair_figures(scene, scene_out, static_result, moving_result)
            torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    print("开始处理【老师的单视频及动态序列】")
    print("=" * 50)

    if os.path.exists(DAVIS_VIDEO):
        print("正在处理 davis_rollercoaster.mp4")
        out_dir = os.path.join(OUTPUT_ROOT, "teacher_data", "davis_rollercoaster")
        davis_data = process_video(DAVIS_VIDEO, out_dir, "davis", model)
        generate_single_figures("DAVIS Rollercoaster", out_dir, davis_data)
        torch.cuda.empty_cache()

    if os.path.exists(DYNAMIC_CLIPS_DIR):
        clip_folders = [d for d in os.listdir(DYNAMIC_CLIPS_DIR)
                        if os.path.isdir(os.path.join(DYNAMIC_CLIPS_DIR, d)) and not d.endswith('_mask')]
        for clip_name in clip_folders:
            print(f"正在处理 dynamic_clips/{clip_name} ")
            clip_path = os.path.join(DYNAMIC_CLIPS_DIR, clip_name)
            out_dir = os.path.join(OUTPUT_ROOT, "teacher_data", clip_name)
            clip_data = process_video(clip_path, out_dir, clip_name, model)
            generate_single_figures(clip_name, out_dir, clip_data)
            torch.cuda.empty_cache()

    print("\n所有数据处理完毕！")