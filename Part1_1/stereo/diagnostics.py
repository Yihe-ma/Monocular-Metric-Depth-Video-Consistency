"""Rebuild failure crops and a point-cloud preview from saved results, without rerunning matchers."""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import read_calibration, read_image, read_pfm


def generate(data, output):
    with (output / "metrics_per_scene.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    candidates = [r for r in rows if r["method"] == "sgbm" and r["stage"] == "raw" and r["region"] == "all"]
    if not candidates:
        return
    worst = sorted(candidates, key=lambda r: float(r["bad2_including_invalid"]), reverse=True)[:3]
    folder = output / "diagnostics"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(worst), 4, figsize=(12, 3.2 * len(worst)), squeeze=False, constrained_layout=True)
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("black")
    notes = ["# 失败区域诊断", "", "以下按 SGBM raw 的全域 bad2（包含无效预测）选出较困难场景。",
             "裁剪区域使用GT定位，限于定性诊断，不用于调参或重新定义评估区域。黑色为无效。",
             "每个场景选择一个高错误密度窗口，排除左侧算法搜索边界及无GT过多的区域。", ""]
    for row_index, row in enumerate(worst):
        scene = row["scene"]
        source = data / scene
        rgb = read_image(source / "im0.png")
        gt = read_pfm(source / "disp0GT.pfm")
        cal = read_calibration(source / "calib.txt")
        with np.load(output / scene / "sgbm" / "arrays.npz") as saved:
            pred, valid = saved["disparity"], saved["raw_valid"]
            support = np.isfinite(gt)
            error = np.where(support & valid, np.abs(pred - gt), np.nan)
            bad = support & (~valid | (np.nan_to_num(error) > 2))
            window = min(100, gt.shape[0] // 3, gt.shape[1] // 3)
            # boxFilter anchor uses integer halves; use an even window and symmetric crop.
            half = window // 2
            window = 2 * half
            score = cv2.boxFilter(bad.astype(np.float32), -1, (window, window), normalize=True)
            gt_density = cv2.boxFilter(support.astype(np.float32), -1, (window, window), normalize=True)
            allowed = np.zeros(gt.shape, bool)
            border = int(np.ceil(cal["ndisp"] / 16)) * 16
            allowed[half:-half, border + half:-half] = True
            score[~allowed | (gt_density < .8)] = -1
            cy, cx = np.unravel_index(np.argmax(score), score.shape)
            if score[cy, cx] < 0:
                cy, cx = gt.shape[0] // 2, gt.shape[1] // 2
            ys, xs = slice(cy - half, cy + half), slice(cx - half, cx + half)
            panels = [rgb[ys, xs], gt[ys, xs], np.where(valid, pred, np.nan)[ys, xs], error[ys, xs]]
            for col, (image, label) in enumerate(zip(panels, ("RGB crop", "GT disparity (px)", "SGBM raw (px)", "Absolute error (px)"))):
                ax = axes[row_index, col]
                if col == 0:
                    ax.imshow(image)
                else:
                    handle = ax.imshow(np.ma.masked_invalid(image), cmap=cmap, vmin=0, vmax=8 if col == 3 else cal["ndisp"])
                    fig.colorbar(handle, ax=ax, shrink=.7)
                ax.set_title(f"{scene}: {label}", fontsize=10)
                ax.axis("off")
            notes.extend([f"- {scene}: 全域 bad2={float(row['bad2_including_invalid']):.2%}，有效覆盖率={float(row['coverage']):.2%}；窗口 x=[{cx-half},{cx+half})、y=[{cy-half},{cy+half})。"])
    fig.savefig(folder / "failure_crops.png", dpi=160)
    plt.close(fig)
    notes.extend(["", "结合原图可区分纹理不足、重复图案和物体边缘附近的误匹配；遮挡只能结合双目对应关系进一步确认。不能从误差图直接认定镜面或玻璃材质。",
                  "", "LR过滤可剔除不一致预测，也会减少覆盖率；对被剔除像素的几何深度没有可靠估计。本实现保留空洞，未用真值或邻域插值填充。"])
    (folder / "NOTES.md").write_text("\n".join(notes), encoding="utf-8")
    # Render one actual metric cloud; no synthetic geometry or extra fitting.
    scene = "Adirondack" if (output / "Adirondack" / "sgbm" / "arrays.npz").exists() else candidates[0]["scene"]
    cal = read_calibration(data / scene / "calib.txt")
    rgb = read_image(data / scene / "im0.png")
    with np.load(output / scene / "sgbm" / "arrays.npz") as result:
        z = result["depth_lr_m"][::4, ::4]
        yy, xx = np.indices(result["depth_lr_m"].shape)
        xx, yy = xx[::4, ::4], yy[::4, ::4]
        keep = np.isfinite(z) & (z > 0)
        x = (xx[keep] - cal["cam0"][0, 2]) * z[keep] / cal["cam0"][0, 0]
        y = (yy[keep] - cal["cam0"][1, 2]) * z[keep] / cal["cam0"][1, 1]
        zz = z[keep]
        colors = rgb[::4, ::4][keep] / 255.
        fig = plt.figure(figsize=(9, 7), constrained_layout=True)
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(x, zz, -y, c=colors, s=1, depthshade=False, rasterized=True)
        ax.set(xlabel="X right (m)", ylabel="Z forward (m)", zlabel="-Y up (m)", title=f"{scene}: SGBM LR-filtered metric point cloud")
        ax.view_init(elev=18, azim=-65)
        extent = [np.ptp(x), np.ptp(zz), np.ptp(y)]
        ax.set_box_aspect(np.maximum(extent, .01))
        fig.savefig(folder / "pointcloud_preview.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/MiddEval3/trainingQ"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    args = parser.parse_args()
    generate(args.data, args.output)
