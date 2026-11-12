"""Compare two completed video runs without conflating timings with predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rerun", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a = json.loads((args.original / "manifest.json").read_text(encoding="utf-8"))
    b = json.loads((args.rerun / "manifest.json").read_text(encoding="utf-8"))
    stable_keys = ("source_sha256", "frames", "height", "width", "fps", "decode_stride", "input_size", "precision", "visualization_range_shared", "vda_flow_mae_mean", "da2_flow_mae_mean", "vda_frame_median_cv", "da2_frame_median_cv")
    checks = {f"manifest:{key}": a[key] == b[key] for key in stable_keys}
    with np.load(args.original / "raw_depths.npz") as left, np.load(args.rerun / "raw_depths.npz") as right:
        for key in ("vda", "da2"):
            checks[f"array:{key}"] = bool(np.array_equal(left[key], right[key]))
    names = ("raw_depths.npz", "temporal_pairs.csv", "frame_medians.csv")
    names += tuple(sorted(p.name for p in args.original.glob("comparison_*.png")))
    for name in names:
        checks[f"sha256:{name}"] = digest(args.original / name) == digest(args.rerun / name)
    result = {"original": str(args.original.resolve()), "rerun": str(args.rerun.resolve()), "all_stable_outputs_identical": all(checks.values()), "checks": checks,
              "timing_seconds_not_compared": {"original_vda": a["performance"]["video_depth_anything"]["seconds"], "rerun_vda": b["performance"]["video_depth_anything"]["seconds"], "original_da2": a["performance"]["depth_anything_v2"]["seconds"], "rerun_da2": b["performance"]["depth_anything_v2"]["seconds"]}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"All stable outputs identical: {result['all_stable_outputs_identical']} ({sum(checks.values())}/{len(checks)} checks)")
    if not result["all_stable_outputs_identical"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
