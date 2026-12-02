"""Verify downloaded ablation artifacts and export compact publication results."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_close(actual, expected, label):
    if actual == "" and expected is None:
        return
    if expected is None or not np.isclose(float(actual), expected, rtol=1e-6, atol=1e-8):
        raise ValueError(f"Inconsistent {label}: {actual} vs {expected}")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new export directory")
    rows = records(args.run / "per_clip.csv")
    if not rows:
        raise ValueError("Empty per-clip table")
    evidence = []
    for clip in sorted({r["clip"] for r in rows}):
        folder = args.run / clip
        provenance = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
        manifest = provenance["source_manifest"]
        archive = args.cache / clip / "raw_depths.npz"
        if sha(archive) != provenance["raw_depths_sha256"]:
            raise ValueError(f"Cache fingerprint mismatch: {clip}")
        pairs = records(folder / "temporal_pairs.csv")
        medians = records(folder / "frame_medians.csv")
        if len(pairs) != manifest["frames"]-1 or len(medians) != manifest["frames"]:
            raise ValueError(f"Incomplete temporal tables: {clip}")
        subset = [r for r in rows if r["clip"] == clip]
        if {r["method"] for r in subset} != {"A0", "A1", "A2", "A3", "A4", "VDA"} or len(subset) != 6:
            raise ValueError(f"Incomplete methods: {clip}")
        with np.load(archive, allow_pickle=False) as raw:
            for method, key in (("A0", "da2"), ("VDA", "vda")):
                valid = raw[key][np.isfinite(raw[key]) & (raw[key] > 0)]
                check_close(manifest[f"{key}_raw_median"], float(np.median(valid)), clip + key)
            for method in ("A1", "A2", "A3", "A4"):
                fused = np.load(folder / f"{method}_relative.npy", mmap_mode="r", allow_pickle=False)
                if fused.dtype != np.float32 or fused.shape != raw["da2"].shape or not np.isfinite(fused).all():
                    raise ValueError(f"Invalid fused array: {clip}/{method}")
                if not np.allclose(fused[0], raw["da2"][0], rtol=1e-6, atol=1e-6):
                    raise ValueError(f"First-frame mismatch: {clip}/{method}")
        for row in subset:
            method = row["method"]
            errors = [float(p[method]) for p in pairs if p[method] != ""]
            trace = [float(m[method]) for m in medians if m[method] != ""]
            check_close(row["flow_mae"], np.mean(errors) if errors else None, clip + method)
            check_close(row["frame_median_cv"], np.std(trace)/np.mean(trace) if trace else None, clip + method)
            check_close(row["coverage"], np.mean([float(p["coverage"]) for p in pairs]), clip + method)
            seconds = float(row["cached_inference_s"]) + float(row["post_s"])
            check_close(row["estimated_serial_fps"], int(row["frames"])/seconds, clip + method)
        if not (folder / "comparison.mp4").is_file() or not list(folder.glob("detail_*.png")):
            raise ValueError(f"Missing visual artifacts: {clip}")
        evidence.append({"clip": clip, "frames": manifest["frames"], "cache_sha256_verified": True,
                         "methods": 6, "metrics_recomputed_from_tables": True, "arrays_validated": True})
    macro = records(args.run / "macro_means.csv")
    for row in macro:
        subset = [r for r in rows if (r["group"], r["method"]) == (row["group"], row["method"])]
        for key in ("flow_mae", "frame_median_cv", "coverage"):
            values = [float(r[key]) for r in subset if r[key] != ""]
            check_close(row[key], np.mean(values) if values else None, "macro " + key)
    args.output.mkdir(parents=True)
    for name in ("per_clip.csv", "macro_means.csv", "run.json"):
        shutil.copy2(args.run / name, args.output / name)
    for item in evidence:
        clip = item["clip"]
        dest = args.output / clip
        dest.mkdir()
        for name in ("inputs.json", "metrics.csv", "timings.csv", "temporal_pairs.csv", "frame_medians.csv", "comparison.mp4"):
            shutil.copy2(args.run / clip / name, dest / name)
        for prefix in ("comparison_", "detail_"):
            images = sorted((args.run / clip).glob(prefix + "*.png"))
            # Same middle selected frame for the overview and its crop.
            shutil.copy2(images[len(images)//2], dest / images[len(images)//2].name)
    methods = ("A0", "A1", "A2", "A3", "A4", "VDA")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, metric, title in zip(axes, ("flow_mae", "frame_median_cv"),
                                ("Flow-aligned temporal MAE", "Frame-median coefficient of variation")):
        for clip in sorted({r["clip"] for r in rows}):
            values = {r["method"]: float(r[metric]) for r in rows if r["clip"] == clip}
            ax.plot(methods, [values[m] for m in methods], marker="o", label=clip)
        ax.set_title(title)
        ax.set_ylabel("Lower is better")
        ax.grid(axis="y", alpha=.25)
        ax.legend()
    fig.savefig(args.output / "ablation_metrics.png", dpi=180)
    plt.close(fig)
    (args.output / "validation.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    (args.output / "README.md").write_text(
        "# Ablation results\n\n"
        "Tables and visuals are copied from the server run. validation.json records consistency checks "
        "against the downloaded source depth archive, fused arrays and per-frame tables. "
        "Original floating-point predictions remain in the local outputs and cache directories.\n\n"
        "Efficiency columns combine cached model inference with measured fusion time. "
        "Temporal errors use a shared valid mask. Inspect comparison videos and boundary evidence "
        "alongside the temporal scores.\n", encoding="utf-8")
    print(f"Verified {len(evidence)} clips; exported {args.output}")


if __name__ == "__main__":
    main()
