"""Controlled disparity perturbations, with GT and measured errors binned by distance."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import disparity_to_depth, read_calibration, read_pfm


def write_csv(path, rows):
    if rows:
        with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def analyze(scene_paths, output, seed=42):
    output.mkdir(parents=True, exist_ok=True)
    # Fixed metric bins across scenes, noise levels and methods.
    bins = np.array([0, 1, 2, 3, 5, 8, 12, 20, 40, np.inf])
    rng = np.random.default_rng(seed)
    rows, measured = [], []
    for scene in scene_paths:
        cal = read_calibration(scene / "calib.txt")
        d = read_pfm(scene / "disp0GT.pfm")
        gt = disparity_to_depth(d, cal)
        k = cal["cam0"][0, 0] * cal["baseline"] / 1000
        for sigma in (.25, .5, 1., 2.):
            noisy = d + rng.normal(0, sigma, d.shape).astype(np.float32)
            perturbed = disparity_to_depth(noisy, cal)
            for low, high in zip(bins[:-1], bins[1:]):
                support = np.isfinite(gt) & (gt >= low) & (gt < high)
                valid = support & np.isfinite(perturbed)
                count = int(valid.sum())
                if not support.any():
                    continue
                rows.append(dict(scene=scene.name, sigma_px=sigma, distance_low_m=low,
                                 distance_high_m=high, gt_pixels=int(support.sum()), valid_pixels=count,
                                 mean_depth_m=float(gt[valid].mean()) if count else None,
                                 mae_m=float(np.abs(perturbed[valid] - gt[valid]).mean()) if count else None,
                                 rmse_m=float(np.sqrt(np.mean((perturbed[valid] - gt[valid])**2))) if count else None,
                                 linearized_rmse_m=float(np.sqrt(np.mean((sigma * gt[valid]**2 / k)**2))) if count else None))
        for method in ("bm", "sgbm"):
            path = output.parent / scene.name / method / "arrays.npz"
            if not path.exists():
                continue
            with np.load(path) as result:
                for stage in ("raw", "lr"):
                    pred = result[f"depth_{stage}_m"]
                    valid_pred = result[f"{stage}_valid"] & np.isfinite(pred)
                    for low, high in zip(bins[:-1], bins[1:]):
                        support = np.isfinite(gt) & (gt >= low) & (gt < high)
                        valid = support & valid_pred
                        n = int(valid.sum())
                        if not support.any():
                            continue
                        measured.append(dict(scene=scene.name, method=method, stage=stage,
                                             distance_low_m=low, distance_high_m=high,
                                             gt_pixels=int(support.sum()), valid_pixels=n,
                                             coverage=float(n / support.sum()),
                                             depth_mae_m=float(np.abs(pred[valid] - gt[valid]).mean()) if n else None,
                                             disparity_mae_px=float(np.abs(result["disparity"][valid] - d[valid]).mean()) if n else None))
    write_csv(output / "noise_by_distance.csv", rows)
    write_csv(output / "measured_by_distance.csv", measured)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    # Use first scene's actual focal-length/baseline for the analytical illustration.
    cal = read_calibration(scene_paths[0] / "calib.txt")
    k = cal["cam0"][0, 0] * cal["baseline"] / 1000
    z = np.linspace(.5, 20, 250)
    for delta in (.25, .5, 1, 2):
        axes[0].plot(z, np.abs(k / (k / z + delta) - z), label=f"+{delta} px (exact)")
        axes[0].plot(z, delta * z**2 / k, "--", alpha=.45)
    axes[0].set(xlabel="True depth (m)", ylabel="Absolute depth error (m)",
                title=f"{scene_paths[0].name}: exact vs dashed first-order")
    axes[0].legend(fontsize=8)
    for sigma in (.25, .5, 1., 2.):
        xs, ys = [], []
        for low in bins[:-1]:
            selected = [r for r in rows if r["sigma_px"] == sigma and r["distance_low_m"] == low and r["valid_pixels"]]
            n = sum(r["valid_pixels"] for r in selected)
            if n:
                xs.append(sum(r["mean_depth_m"] * r["valid_pixels"] for r in selected) / n)
                ys.append(np.sqrt(sum(r["rmse_m"]**2 * r["valid_pixels"] for r in selected) / n))
        axes[1].plot(xs, ys, "o-", label=f"Gaussian sigma={sigma} px")
    axes[1].set(xlabel="Mean true depth in bin (m)", ylabel="Depth RMSE (m)", title="GT perturbation; pooled across selected scenes")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.25)
    fig.savefig(output / "sensitivity.png", dpi=160)
    plt.close(fig)
    (output / "protocol.json").write_text(json.dumps({"seed": seed, "noise": "independent zero-mean Gaussian disparity noise",
        "bins_m": [str(b) for b in bins], "alignment": "none", "units": "m", "analytical_example_scene": scene_paths[0].name,
        "note": "Invalid perturbed depths excluded, counts reported. Measured errors use finite positive-depth GT, all regions."}, indent=2), encoding="utf-8")
