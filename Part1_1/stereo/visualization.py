"""Fixed-range comparisons and metric-scale point-cloud export."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def comparison(path, rgb, gt_disparity, gt_depth, result, error, method, depth_max, disp_max):
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("black")
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.8), constrained_layout=True)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Left RGB")
    maps = [(0, 1, gt_disparity, "GT disparity (px)", disp_max),
            (0, 2, np.where(result["raw_valid"], result["disparity"], np.nan), f"{method.upper()} disparity (px)", disp_max),
            (0, 3, gt_depth, "GT depth (m)", depth_max),
            (1, 0, result["depth_lr_m"], "LR-filtered depth (m)", depth_max),
            (1, 1, np.where(result["lr_comparable"], result["lr_error"], np.nan), "LR residual (px; black=unavailable)", 4),
            (1, 3, error, "Absolute disparity error (px)", 8)]
    for row, col, data, title, maximum in maps:
        handle = axes[row, col].imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=0, vmax=maximum)
        axes[row, col].set_title(title)
        fig.colorbar(handle, ax=axes[row, col], shrink=.7)
    status = np.zeros((*gt_depth.shape, 3), dtype=np.uint8)
    status[~result["raw_valid"]] = (220, 50, 50)
    status[result["raw_valid"] & ~result["lr_valid"]] = (255, 180, 30)
    status[result["lr_valid"]] = (40, 180, 90)
    axes[1, 2].imshow(status)
    axes[1, 2].set_title("Red: invalid; amber: LR rejected; green: kept")
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_cloud(path, rgb, depth, calibration, stride=4):
    yy, xx = np.indices(depth.shape)
    mask = np.isfinite(depth) & (depth > 0) & (xx % stride == 0) & (yy % stride == 0)
    camera = calibration["cam0"]
    z = depth[mask]
    points = np.column_stack(((xx[mask] - camera[0, 2]) * z / camera[0, 0],
                              (yy[mask] - camera[1, 2]) * z / camera[1, 1], z, rgb[mask]))
    with path.open("w", encoding="ascii") as stream:
        stream.write(f"ply\nformat ascii 1.0\ncomment units meters; x right, y down, z forward\nelement vertex {len(z)}\n")
        stream.write("property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(stream, points, fmt="%.6f %.6f %.6f %d %d %d")
