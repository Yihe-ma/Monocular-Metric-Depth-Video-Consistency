"""Verify four real-video runs and prepare reproducible report artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "video_depth_self"
FIGURES = ROOT / "report" / "figures"
NAMES = ("tree_stastic", "tree_move", "inside_stastic", "inside_move")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    records = []
    panels = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharey=True)
    for name, ax in zip(NAMES, axes.flat):
        folder = RESULTS / name
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        source = ROOT / "self_video" / f"{name}.mp4"
        assert source.is_file() and sha256(source) == manifest["source_sha256"], name
        assert manifest["source_kind"] == "user-provided; check recording provenance", name
        assert manifest["input_size"] == 392 and manifest["decode_stride"] == 3, name
        assert manifest["precision"] == "FP16 autocast" and manifest["device"] == "cuda", name
        n, h, w = (manifest[k] for k in ("frames", "height", "width"))
        with np.load(folder / "raw_depths.npz") as depths:
            assert depths["vda"].shape == depths["da2"].shape == (n, h, w), name
            assert np.isfinite(depths["vda"]).all() and np.isfinite(depths["da2"]).all(), name
        with (folder / "temporal_pairs.csv").open(newline="", encoding="utf-8") as stream:
            pairs = list(csv.DictReader(stream))
        with (folder / "frame_medians.csv").open(newline="", encoding="utf-8") as stream:
            medians = list(csv.DictReader(stream))
        assert len(pairs) == n - 1 and len(medians) == n, name
        assert all(int(row["frame_i"]) == i and int(row["frame_j"]) == i + 1 for i, row in enumerate(pairs)), name
        assert all(int(row["frame"]) == i for i, row in enumerate(medians)), name
        pair_v = np.array([float(row["vda_flow_mae"]) for row in pairs])
        pair_d = np.array([float(row["da2_flow_mae"]) for row in pairs])
        coverage = np.array([float(row["valid_fraction"]) for row in pairs])
        assert np.isfinite(pair_v).all() and np.isfinite(pair_d).all(), name
        assert np.isclose(pair_v.mean(), manifest["vda_flow_mae_mean"]), name
        assert np.isclose(pair_d.mean(), manifest["da2_flow_mae_mean"]), name
        assert np.all((0 < coverage) & (coverage <= 1)), name
        frame_idx = np.arange(n) / manifest["fps"]
        ax.plot(frame_idx, [float(row["vda_median_normalized"]) for row in medians], label="VDA-S", linewidth=1.7)
        ax.plot(frame_idx, [float(row["da2_median_normalized"]) for row in medians], label="DA2-S", linewidth=1.4)
        ax.set_title(name.replace("_stastic", " static").replace("_move", " moving"))
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=.25)
        records.append({
            "clip": name, "frames": n, "fps": manifest["fps"], "resolution": f"{w}x{h}",
            "vda_temporal_mae": float(pair_v.mean()), "da2_temporal_mae": float(pair_d.mean()),
            "valid_fraction_mean": float(coverage.mean()), "valid_fraction_min": float(coverage.min()),
            "vda_median_cv": manifest["vda_frame_median_cv"], "da2_median_cv": manifest["da2_frame_median_cv"],
            "vda_fps": manifest["performance"]["video_depth_anything"]["fps"],
            "da2_fps": manifest["performance"]["depth_anything_v2"]["fps"],
            "vda_peak_mib": manifest["performance"]["video_depth_anything"]["peak_allocated_mib"],
            "da2_peak_mib": manifest["performance"]["depth_anything_v2"]["peak_allocated_mib"],
            "source_sha256": manifest["source_sha256"],
        })
        # Frame 32 is available for all four clips and is a saved evaluation frame.
        image = cv2.imread(str(folder / "comparison_0032.png"))
        assert image is not None and image.shape[:2] == (h, w * 3), name
        header = np.full((34, w * 3, 3), 255, dtype=np.uint8)
        for j, label in enumerate((name, "VDA-S", "DA2-S")):
            cv2.putText(header, label, (j * w + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(np.vstack((header, image)))
    axes[0, 0].set_ylabel("Clip-normalized median")
    axes[1, 0].set_ylabel("Clip-normalized median")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "video_depth_median_traces.png", dpi=180)
    plt.close(fig)
    # Keep two representative scene/motion pairs in one wide figure.
    grid = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
    cv2.imwrite(str(FIGURES / "video_depth_four_clips.png"), grid)
    with (RESULTS / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (RESULTS / "summary.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in records:
        print(f"{row['clip']}: {row['frames']} frames; flow MAE {row['vda_temporal_mae']:.5f} / {row['da2_temporal_mae']:.5f}; CV {row['vda_median_cv']:.5f} / {row['da2_median_cv']:.5f}; valid {row['valid_fraction_mean']:.3f}")


if __name__ == "__main__":
    main()
