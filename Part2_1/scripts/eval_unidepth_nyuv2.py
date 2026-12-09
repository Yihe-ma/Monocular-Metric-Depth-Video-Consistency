import os
import time
import json
import argparse
import scipy.io as sio
import cv2
import numpy as np
import torch
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Part 2-1 UniDepthV2 NYUv2 Evaluation")
    parser.add_argument("--mat_path", type=str, default="./nyu_depth_v2_labeled.mat", help="Path to NYUv2 .mat file")
    parser.add_argument("--splits_path", type=str, default="./splits.mat", help="Path to splits.mat")
    parser.add_argument("--out_dir", type=str, default="./part2_1_outputs", help="Output directory")
    parser.add_argument("--self_dir", type=str, default="./self_input/self_captured", help="Directory for self-captured images")
    parser.add_argument("--max_size", type=int, default=640, help="Max size for self-captured images")
    return parser.parse_args()


def get_device_and_precision():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    USE_FP16 = DEVICE.type == "cuda"
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
    print(f"Running on device: {DEVICE}, FP16: {USE_FP16}")
    return DEVICE, USE_FP16


DEVICE, USE_FP16 = get_device_and_precision()

# NYUv2 Kinect 标准内参 (640x480)
GT_FX = 518.8579
GT_FY = 519.4696
GT_CX = 325.5824
GT_CY = 253.7362
K_GT = np.array([[GT_FX, 0, GT_CX],
                 [0, GT_FY, GT_CY],
                 [0, 0, 1]], dtype=np.float32)

# 模型
from unidepth.models import UniDepthV2


def load_unidepth_v2():
    model_id = "lpiccinelli/unidepth-v2-vits14"
    print(f"Loading UniDepthV2 from {model_id}...")
    model = UniDepthV2.from_pretrained(model_id)
    model = model.to(DEVICE)
    model.eval()
    if USE_FP16:
        model = model.half()
    return model


def compute_depth_metrics(pred_depth_m, gt_depth_m):
    # 只计算有效深度 (0.1m - 10m)
    mask = (gt_depth_m > 0.1) & (gt_depth_m < 10.0) & np.isfinite(gt_depth_m) & np.isfinite(pred_depth_m)
    if not np.any(mask):
        return {k: float('nan') for k in ["AbsRel", "SqRel", "RMSE", "RMSE_log", "δ1", "δ2", "δ3", "scale_ratio"]}

    pred = np.clip(pred_depth_m[mask], 1e-3, None)
    gt = np.clip(gt_depth_m[mask], 1e-3, None)

    abs_rel = np.mean(np.abs(pred - gt) / gt)
    sq_rel = np.mean(((pred - gt) ** 2) / gt)
    rmse = np.sqrt(np.mean((pred - gt) ** 2))
    rmse_log = np.sqrt(np.mean((np.log(pred) - np.log(gt)) ** 2))
    thresh = np.maximum((pred / gt), (gt / pred))

    return {
        "AbsRel": float(abs_rel),
        "SqRel": float(sq_rel),
        "RMSE": float(rmse),
        "RMSE_log": float(rmse_log),
        "δ1": float(np.mean(thresh < 1.25)),
        "δ2": float(np.mean(thresh < 1.25 ** 2)),
        "δ3": float(np.mean(thresh < 1.25 ** 3)),
        "scale_ratio": float(np.median(pred) / np.median(gt)),
    }


def compute_boundary_metrics(pred_depth_m, gt_depth_m, tol=3):
    valid = (gt_depth_m > 0.1) & (gt_depth_m < 10.0) & np.isfinite(gt_depth_m) & np.isfinite(pred_depth_m)
    if np.sum(valid) < 50:
        return {"boundary_abs_rel": float('nan'), "edge_precision": float('nan'),
                "edge_recall": float('nan'), "depth_edge_f1": float('nan')}

    gt = gt_depth_m.astype(np.float32).copy();
    gt[~valid] = 0
    pred = pred_depth_m.astype(np.float32).copy();
    pred[~valid] = 0

    def edge_map(depth):
        gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx ** 2 + gy ** 2);
        mag[~valid] = 0
        thresh = np.percentile(mag[valid], 95)
        return (mag > thresh).astype(np.uint8)

    e_gt = edge_map(gt)
    e_pred = edge_map(pred)

    union = (e_gt | e_pred).astype(bool) & valid
    boundary_abs_rel = float(np.mean(np.abs(pred[union] - gt[union]) / gt[union])) if np.sum(union) > 0 else float(
        'nan')

    kernel = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    e_gt_dil = cv2.dilate(e_gt, kernel)
    e_pred_dil = cv2.dilate(e_pred, kernel)

    tp = np.sum((e_pred == 1) & (e_gt_dil == 1))
    fp = np.sum((e_pred == 1) & (e_gt_dil == 0))
    fn = np.sum((e_gt == 1) & (e_pred_dil == 0))

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {"boundary_abs_rel": boundary_abs_rel,
            "edge_precision": float(precision),
            "edge_recall": float(recall),
            "depth_edge_f1": float(f1)}


def aggregate_metrics(metrics_list):
    keys = metrics_list[0].keys()
    return {k: float(np.nanmean([m[k] for m in metrics_list])) for k in keys}


def _safe_infer(model, rgb_tensor, cam_tensor=None):
    global USE_FP16
    try:
        if cam_tensor is not None:
            return model.infer(rgb_tensor, camera=cam_tensor)
        return model.infer(rgb_tensor)
    except RuntimeError as e:
        if USE_FP16:
            print(f"\n[警告] FP16 推理失败，自动切换为 FP32：{e}")
            USE_FP16 = False
            model.float()
            rgb_tensor = rgb_tensor.float()
            if cam_tensor is not None:
                return model.infer(rgb_tensor, camera=cam_tensor.float())
            return model.infer(rgb_tensor)
        raise


@torch.no_grad()
def infer_with_camera(model, rgb_np, K_matrix=None, return_intrinsics=False):
    rgb_tensor = torch.from_numpy(rgb_np).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    rgb_tensor = rgb_tensor.to(DEVICE)
    if USE_FP16:
        rgb_tensor = rgb_tensor.half()

    cam_tensor = None
    if K_matrix is not None:
        cam_tensor = torch.from_numpy(K_matrix).float().unsqueeze(0).to(DEVICE)
        if USE_FP16:
            cam_tensor = cam_tensor.half()

    pred = _safe_infer(model, rgb_tensor, cam_tensor)
    depth_m = pred["depth"].squeeze().float().cpu().numpy()

    if return_intrinsics:
        K_pred = None
        for key in ("intrinsics", "K", "camera"):
            if key in pred:
                K_pred = pred[key].squeeze().float().cpu().numpy()
                break
        return depth_m, K_pred
    return depth_m


# NYUv2 定性图
def save_qualitative_grids(vis_data, out_dir, num_show=4):
    if not vis_data:
        print("[定性图] 没有缓存样本，跳过。")
        return
    vis_data = sorted(vis_data, key=lambda x: x["diff"], reverse=True)[:num_show]
    for j, d in enumerate(vis_data):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f"NYUv2 IDX {d['idx']} | C0 AbsRel {d['abs_rel_c0']:.3f} | "
                     f"C1 AbsRel {d['abs_rel_c1']:.3f} | Δ {d['diff']:.3f}", fontsize=13)
        vmin, vmax, ev = 0.1, 10.0, 3.0

        axes[0, 0].imshow(d["rgb"]);
        axes[0, 0].set_title("RGB");
        axes[0, 0].axis("off")
        im_gt = axes[0, 1].imshow(d["gt"], cmap="inferno", vmin=vmin, vmax=vmax)
        axes[0, 1].set_title("GT (m)");
        axes[0, 1].axis("off")
        im_c0 = axes[0, 2].imshow(d["pred_c0"], cmap="inferno", vmin=vmin, vmax=vmax)
        axes[0, 2].set_title("C0 True K");
        axes[0, 2].axis("off")
        axes[1, 0].imshow(d["pred_c1"], cmap="inferno", vmin=vmin, vmax=vmax)
        axes[1, 0].set_title("C1 No K");
        axes[1, 0].axis("off")
        im_e0 = axes[1, 1].imshow(np.abs(d["pred_c0"] - d["gt"]), cmap="jet", vmin=0, vmax=ev)
        axes[1, 1].set_title("C0 Error (m)");
        axes[1, 1].axis("off")
        im_e1 = axes[1, 2].imshow(np.abs(d["pred_c1"] - d["gt"]), cmap="jet", vmin=0, vmax=ev)
        axes[1, 2].set_title("C1 Error (m)");
        axes[1, 2].axis("off")

        for im, ax in [(im_gt, axes[0, 1]), (im_c0, axes[0, 2]), (im_e0, axes[1, 1]), (im_e1, axes[1, 2])]:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"Qualitative_{j}_idx{d['idx']}.png"), dpi=200, bbox_inches='tight')
        plt.close(fig)


# 自拍泛化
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
    if scale >= 1.0: return rgb, 1.0, 1.0
    nW, nH = int(round(W * scale)), int(round(H * scale))
    return cv2.resize(rgb, (nW, nH), interpolation=cv2.INTER_AREA), nW / W, nH / H


def scale_k(K, sx, sy):
    K2 = K.copy()
    K2[0, 0] *= sx;
    K2[0, 2] *= sx
    K2[1, 1] *= sy;
    K2[1, 2] *= sy
    return K2


def run_self_captured(model, self_dir, out_dir, max_size):
    if not os.path.isdir(self_dir):
        print(f"[自拍] 文件夹不存在，跳过：{self_dir}")
        return

    qual_dir = os.path.join(out_dir, "self_qualitative")
    os.makedirs(qual_dir, exist_ok=True)

    exts = (".jpg", ".jpeg", ".png", ".bmp")
    names = sorted([f for f in os.listdir(self_dir) if f.lower().endswith(exts)])
    if not names:
        print("[自拍] 没有图片，跳过。")
        return

    rows = []
    for name in tqdm(names, desc="Self-captured"):
        bgr = cv2.imread(os.path.join(self_dir, name))
        if bgr is None: continue
        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb, sx, sy = resize_keep_aspect(rgb_orig, max_size)
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

        K0 = estimate_k(rgb)
        k_src = "estimated f35=26mm"

        pred_c1 = infer_with_camera(model, rgb, K_matrix=None)
        pred_c0 = infer_with_camera(model, rgb, K_matrix=K0)

        valid = np.isfinite(pred_c0) & np.isfinite(pred_c1) & (pred_c0 > 0.1) & (pred_c1 > 0.1)
        if np.any(valid):
            med_ratio = float(np.median(pred_c1[valid]) / np.median(pred_c0[valid]))
            rel_diff = float(np.mean(np.abs(pred_c0[valid] - pred_c1[valid]) / (pred_c0[valid] + 1e-6)))
        else:
            med_ratio = rel_diff = float('nan')

        rows.append({"name": name, "median_ratio": med_ratio, "rel_diff": rel_diff})

        # 生成对比图
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f"{name}\nK: {k_src}", fontsize=11)
        vmin, vmax = 0.1, 10.0
        axes[0, 0].imshow(rgb);
        axes[0, 0].set_title("RGB");
        axes[0, 0].axis("off")
        im1 = axes[0, 1].imshow(pred_c1, cmap="inferno", vmin=vmin, vmax=vmax)
        axes[0, 1].set_title("C1 No K");
        axes[0, 1].axis("off")
        im0 = axes[1, 0].imshow(pred_c0, cmap="inferno", vmin=vmin, vmax=vmax)
        axes[1, 0].set_title("C0' Est. K");
        axes[1, 0].axis("off")
        rel_map = np.clip(np.abs(pred_c0 - pred_c1) / (pred_c0 + 1e-6), 0, 1.0)
        imr = axes[1, 1].imshow(rel_map, cmap="jet", vmin=0, vmax=1.0)
        axes[1, 1].set_title("|C0'-C1|/C0'");
        axes[1, 1].axis("off")

        for im, ax in [(im1, axes[0, 1]), (im0, axes[1, 0]), (imr, axes[1, 1])]:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        base = os.path.splitext(name)[0]
        fig.savefig(os.path.join(qual_dir, f"{base}_compare.png"), dpi=200, bbox_inches='tight')
        plt.close(fig)

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df.to_csv(os.path.join(out_dir, "self_captured_summary.csv"), index=False)


# Efficiency
def profile_efficiency(model, rgb_sample, out_dir):
    rgb_tensor = torch.from_numpy(rgb_sample).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    rgb_tensor = rgb_tensor.to(DEVICE)
    if USE_FP16:
        rgb_tensor = rgb_tensor.half()

    for _ in range(10):
        with torch.no_grad(): model.infer(rgb_tensor)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    n = 30
    if DEVICE.type == "cuda":
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n):
            with torch.no_grad(): model.infer(rgb_tensor)
        e.record()
        torch.cuda.synchronize()
        latency_ms = s.elapsed_time(e) / n
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    else:
        t0 = time.perf_counter()
        for _ in range(n):
            with torch.no_grad(): model.infer(rgb_tensor)
        latency_ms = (time.perf_counter() - t0) / n * 1000
        peak_gb = float('nan')

    H, W = rgb_sample.shape[:2]
    result = {
        "device": str(DEVICE), "model": "UniDepthV2-ViT-S",
        "input_resolution": f"{W}x{H}", "precision": "FP16" if USE_FP16 else "FP32",
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "latency_ms": round(latency_ms, 2), "fps": round(1000.0 / latency_ms, 2) if latency_ms > 0 else float('nan'),
        "peak_gpu_memory_GB": round(peak_gb, 3) if not np.isnan(peak_gb) else "N/A",
        "batch_size": 1, "test_time_refinements": "none"
    }
    with open(os.path.join(out_dir, "efficiency.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print("\n=== Efficiency ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))


# ==========================================
if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 提取官方测试集
    print(f"\n[1/5] 加载 NYUv2 Test Split: {args.mat_path}")
    if not os.path.exists(args.mat_path) or not os.path.exists(args.splits_path):
        raise FileNotFoundError("请确保 .mat 文件和 splits.mat 均存在！")

    print("Reading splits.mat to get official test indices...")
    splits = sio.loadmat(args.splits_path)
    test_indices = splits['testNdxs'].flatten() - 1
    test_indices = np.sort(test_indices)

    with h5py.File(args.mat_path, 'r') as f:
        images_raw = f['images'][test_indices]
        images_subset = images_raw.transpose(2, 3, 1, 0)

        depths_raw = f['depths'][test_indices].astype(np.float32)
        if depths_raw.max() > 100: depths_raw /= 1000.0
        depths_subset = depths_raw.transpose(1, 2, 0)

    NUM_SAMPLES = len(test_indices)
    print(f"NYUv2 官方 Test Set 加载完成，共 {NUM_SAMPLES} 张。")

    # 加载模型
    print("\n[2/5] 加载 UniDepthV2...")
    model = load_unidepth_v2()

    # 消融实验
    results = {"C0": [], "C1": [], "C2_0.8": [], "C2_1.2": []}
    vis_cache = []
    focal_ratios = []
    scale_factors = np.arange(0.7, 1.35, 0.1)
    scale_results = {s: [] for s in scale_factors}

    print("\n[3/5] NYUv2 推理与消融...")
    for i in tqdm(range(NUM_SAMPLES), desc="NYUv2 Eval"):
        rgb = np.ascontiguousarray(images_subset[..., i], dtype=np.uint8)
        gt = depths_subset[..., i].astype(np.float32)

        # C0: 传真实内参
        pred_c0 = infer_with_camera(model, rgb, K_GT)
        m0 = compute_depth_metrics(pred_c0, gt)
        m0.update(compute_boundary_metrics(pred_c0, gt))
        results["C0"].append(m0)

        # C1: 不传内参
        pred_c1, K_pred = infer_with_camera(model, rgb, K_matrix=None, return_intrinsics=True)
        m1 = compute_depth_metrics(pred_c1, gt)
        m1.update(compute_boundary_metrics(pred_c1, gt))
        results["C1"].append(m1)

        if K_pred is not None:
            f_pred = float(K_pred[0, 0])
            if np.isfinite(f_pred) and f_pred > 0:
                focal_ratios.append(f_pred / GT_FX)

        # C2: 传扰动内参 (0.8x 和 1.2x)
        for tag, s in [("C2_0.8", 0.8), ("C2_1.2", 1.2)]:
            K_s = K_GT.copy()
            K_s[0, 0] *= s;
            K_s[1, 1] *= s
            ps = infer_with_camera(model, rgb, K_s)
            ms = compute_depth_metrics(ps, gt)
            ms.update(compute_boundary_metrics(ps, gt))
            results[tag].append(ms)

        # 生成敏感度曲线数据
        for s in scale_factors:
            if np.isclose(s, 1.0):
                scale_results[s].append(m0["AbsRel"])
            else:
                K_s = K_GT.copy()
                K_s[0, 0] *= s;
                K_s[1, 1] *= s
                ps = infer_with_camera(model, rgb, K_s)
                scale_results[s].append(compute_depth_metrics(ps, gt)["AbsRel"])

        # 缓存定性对比图（保存误差最大的样本）
        diff = abs(m0["AbsRel"] - m1["AbsRel"])
        if i < 5 or diff > 0.15:
            vis_cache.append({"idx": test_indices[i], "rgb": rgb.copy(), "gt": gt.copy(),
                              "pred_c0": pred_c0.copy(), "pred_c1": pred_c1.copy(),
                              "abs_rel_c0": m0["AbsRel"], "abs_rel_c1": m1["AbsRel"], "diff": diff})

    # 生成报告表格和图表
    print("\n[4/5] 生成 NYUv2 图表...")
    summary = {c: aggregate_metrics(results[c]) for c in ["C0", "C1", "C2_0.8", "C2_1.2"]}

    # 表格
    header = ["Condition", "AbsRel↓", "SqRel↓", "RMSE↓", "RMSE-log↓", "δ1↑", "δ2↑", "δ3↑", "Scale ratio",
              "Boundary AbsRel↓", "Edge F1↑"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for cond, label in [("C0", "C0 true K"), ("C1", "C1 no K"), ("C2_0.8", "C2 ×0.8"), ("C2_1.2", "C2 ×1.2")]:
        m = summary[cond]
        lines.append(f"| {label} | {m['AbsRel']:.4f} | {m['SqRel']:.4f} | {m['RMSE']:.4f} | "
                     f"{m['RMSE_log']:.4f} | {m['δ1']:.4f} | {m['δ2']:.4f} | {m['δ3']:.4f} | "
                     f"{m['scale_ratio']:.4f} | {m['boundary_abs_rel']:.4f} | {m['depth_edge_f1']:.4f} |")

    with open(os.path.join(args.out_dir, "Table1.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n" + "\n".join(lines))

    # 柱状图
    fig, ax1 = plt.subplots(figsize=(8, 5))
    conds = ['C0', 'C1', 'C2×0.8', 'C2×1.2']
    x = np.arange(len(conds));
    w = 0.35
    ax1.bar(x - w / 2, [summary[c]["AbsRel"] for c in ["C0", "C1", "C2_0.8", "C2_1.2"]], w, label='AbsRel↓',
            color='tab:blue')
    ax1.set_ylabel('AbsRel (lower is better)', color='tab:blue')
    ax2 = ax1.twinx()
    ax2.bar(x + w / 2, [summary[c]["δ1"] for c in ["C0", "C1", "C2_0.8", "C2_1.2"]], w, label='δ1↑', color='tab:orange')
    ax2.set_ylabel('δ1 < 1.25 (higher is better)', color='tab:orange')
    ax1.set_xticks(x);
    ax1.set_xticklabels(conds)
    ax1.set_title('NYUv2 Intrinsics Ablation')
    fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.9))
    plt.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "Fig4_Ablation.png"), dpi=300)
    plt.close()

    # 焦距敏感度曲线
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(scale_factors, [np.nanmean(scale_results[s]) for s in scale_factors], 'o-', color='b')
    ax.axvline(1.0, color='r', ls='--', label='True focal')
    ax.set_xlabel('Focal length scale factor')
    ax.set_ylabel('AbsRel (error)')
    ax.set_title('Focal Length Sensitivity Curve')
    ax.legend();
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "Fig5_Sensitivity.png"), dpi=300)
    plt.close()

    # 焦距预测偏差直方图
    if focal_ratios:
        fig, ax = plt.subplots(figsize=(8, 5))
        r = np.array(focal_ratios);
        r = r[np.isfinite(r)]
        ax.hist(r, bins=40, color='steelblue', edgecolor='white', alpha=0.85)
        ax.axvline(1.0, color='r', ls='--', label='GT focal')
        ax.axvline(np.median(r), color='orange', ls='-', label=f'Median={np.median(r):.3f}')
        ax.set_xlabel('Predicted focal / GT focal')
        ax.set_ylabel('Count')
        ax.set_title('UniDepthV2 Focal Prediction Bias (C1)')
        ax.legend();
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "Fig6_Focal_Hist.png"), dpi=300)
        plt.close()

    save_qualitative_grids(vis_cache, args.out_dir)

    # 自拍与效率测试
    print("\n[5/5] 自拍泛化 + Efficiency...")
    run_self_captured(model, args.self_dir, args.out_dir, args.max_size)
    profile_efficiency(model, np.ascontiguousarray(images_subset[..., 0], dtype=np.uint8), args.out_dir)

    print(f"\n全部完成！结果已保存至: {args.out_dir}")