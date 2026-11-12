"""Run: python -m stereo.run --methods bm sgbm --output outputs/baseline"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import matplotlib
import numpy as np

from .core import (MatcherConfig, compute_stereo, disparity_to_depth, read_calibration,
                   read_image, read_pfm, save_image, write_pfm)
from .metrics import boundary_metrics, evaluate
from .sensitivity import analyze, write_csv
from .visualization import comparison, write_cloud
from .diagnostics import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/MiddEval3/trainingQ"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--scenes", nargs="+", help="Default: all 15 training scenes")
    parser.add_argument("--methods", nargs="+", choices=["bm", "sgbm"], default=["bm", "sgbm"])
    parser.add_argument("--bm-block-size", type=int, default=15)
    parser.add_argument("--sgbm-block-size", type=int, default=5)
    parser.add_argument("--lr-threshold", type=float, default=1.)
    parser.add_argument("--uniqueness", type=int, default=10)
    parser.add_argument("--depth-max", type=float, default=20., help="Fixed depth color scale in meters")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3, help="Timed repetitions after one warmup")
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1 or args.depth_max <= 0:
        parser.error("repeats, threads and depth-max must be positive")
    cv2.setNumThreads(args.threads)
    cv2.setRNGSeed(42)
    config = MatcherConfig(bm_block_size=args.bm_block_size, sgbm_block_size=args.sgbm_block_size,
                           lr_threshold=args.lr_threshold, uniqueness=args.uniqueness)
    all_scenes = sorted(p.parent for p in args.data.glob("*/calib.txt"))
    if not all_scenes:
        parser.error(f"No scenes in {args.data}; run scripts/download_middlebury.py first")
    if args.scenes:
        missing = set(args.scenes) - {p.name for p in all_scenes}
        if missing:
            parser.error(f"Unknown scenes: {sorted(missing)}")
    scenes = [p for p in all_scenes if not args.scenes or p.name in args.scenes]
    args.output.mkdir(parents=True, exist_ok=True)
    rows, timings, common_rows = [], [], []
    start = perf_counter()
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                "opencv": cv2.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                "platform": platform.platform(), "processor": platform.processor(),
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "matcher": config.__dict__, "scenes": [p.name for p in scenes],
                "gpu_memory": "N/A: CPU-only classical OpenCV", "model_weights": "N/A",
                "alignment": "none; calibrated metric geometry",
                "evaluation": "Local Q-resolution metrics. Equal-scene macro average; not official full-resolution Middlebury scores."}
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for scene in scenes:
        cal = read_calibration(scene / "calib.txt")
        rgb = read_image(scene / "im0.png")
        left, right = read_image(scene / "im0.png", True), read_image(scene / "im1.png", True)
        gt = read_pfm(scene / "disp0GT.pfm")
        mask_nocc = read_image(scene / "mask0nocc.png", True) == 255
        if left.shape != right.shape or left.shape != gt.shape or left.shape != mask_nocc.shape:
            raise ValueError(f"Inconsistent image/GT sizes for {scene.name}")
        if left.shape != (int(cal["height"]), int(cal["width"])):
            raise ValueError("Calibration and image resolution disagree; do not rescale calibration twice")
        gt_depth = disparity_to_depth(gt, cal)
        regions = {"all": np.ones(gt.shape, bool), "nocc": mask_nocc}
        results = {}
        for method in args.methods:
            compute_stereo(left, right, cal, method, config)  # untimed warmup
            runs = [compute_stereo(left, right, cal, method, config) for _ in range(args.repeats)]
            result = runs[-1]
            results[method] = result
            folder = args.output / scene.name / method
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / "arrays.npz", **{k: v for k, v in result.items() if isinstance(v, np.ndarray)})
            write_pfm(folder / "disparity_raw.pfm", np.where(result["raw_valid"], result["disparity"], np.inf))
            write_pfm(folder / "disparity_lr.pfm", np.where(result["lr_valid"], result["disparity"], np.inf))
            for key in ("raw_valid", "right_valid", "lr_valid", "lr_comparable"):
                save_image(folder / f"{key}.png", result[key].astype(np.uint8) * 255)
            save_image(folder / "invalid_raw.png", (~result["raw_valid"]).astype(np.uint8) * 255)
            save_image(folder / "lr_rejected.png", (result["raw_valid"] & ~result["lr_valid"]).astype(np.uint8) * 255)
            error = np.full(gt.shape, np.nan, np.float32)
            valid = np.isfinite(gt) & result["raw_valid"]
            error[valid] = np.abs(result["disparity"][valid] - gt[valid])
            comparison(folder / "comparison.png", rgb, gt, gt_depth, result, error, method, args.depth_max, cal["ndisp"])
            write_cloud(folder / "cloud_m.ply", rgb, result["depth_lr_m"], cal)
            matching_ms = float(np.median([r["matching_ms"] for r in runs]))
            pipeline_ms = float(np.median([r["pipeline_ms"] for r in runs]))
            timings.append(dict(scene=scene.name, method=method, width=left.shape[1], height=left.shape[0],
                                num_disparities=result["num_disparities"], matching_ms=matching_ms,
                                pipeline_ms=pipeline_ms, fps=1000 / pipeline_ms))
            for stage in ("raw", "lr"):
                for region, mask in regions.items():
                    row = dict(scene=scene.name, method=method, stage=stage, region=region)
                    row.update(evaluate(result["disparity"], result[f"depth_{stage}_m"], gt, gt_depth, mask, result[f"{stage}_valid"]))
                    row.update(boundary_metrics(result[f"depth_{stage}_m"], gt_depth,
                                                mask & np.isfinite(gt_depth), result[f"{stage}_valid"]))
                    rows.append(row)
            print(f"{scene.name:14} {method:4} {pipeline_ms:7.1f} ms; LR coverage={result['lr_valid'].mean():.1%}", flush=True)
        # Compare methods on exactly the same intersection of valid predictions, per stage.
        if len(results) > 1:
            for stage in ("raw", "lr"):
                common = np.logical_and.reduce([r[f"{stage}_valid"] & np.isfinite(r[f"depth_{stage}_m"]) for r in results.values()])
                for region, mask in regions.items():
                    for method, result in results.items():
                        row = dict(scene=scene.name, method=method, stage=stage, region=region)
                        row.update(evaluate(result["disparity"], result[f"depth_{stage}_m"], gt, gt_depth, mask, common))
                        common_rows.append(row)
    write_csv(args.output / "metrics_per_scene.csv", rows)
    write_csv(args.output / "metrics_common_support.csv", common_rows)
    write_csv(args.output / "timings.csv", timings)
    summary = []
    for method in args.methods:
        for stage in ("raw", "lr"):
            for region in regions:
                group = [r for r in rows if (r["method"], r["stage"], r["region"]) == (method, stage, region)]
                row = dict(method=method, stage=stage, region=region, scenes=len(group))
                for key in group[0]:
                    if key not in ("scene", "method", "stage", "region"):
                        values = [r[key] for r in group if r[key] is not None]
                        row[key] = float(np.mean(values)) if values else None
                summary.append(row)
    write_csv(args.output / "metrics_summary.csv", summary)
    analyze(scenes, args.output / "sensitivity")
    report = ["# Classical Stereo: local Q-resolution experiment", "", "Equal-scene macro averages. Depth is in meters; no test-time alignment.",
              "Errors on valid predictions must be read with coverage and bad2 including invalids. Raw and LR metrics use different support; common-support CSV compares BM and SGBM fairly.", "",
              "|Method|Stage|Region|Coverage|EPE (px)|Bad2 incl. invalid|AbsRel|RMSE (m)|delta1|Edge F1|",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        def fmt(key):
            return f"{r[key]:.4f}" if r[key] is not None else "N/A"
        report.append(f"|{r['method']}|{r['stage']}|{r['region']}|" + "|".join(fmt(k) for k in ("coverage", "epe_px_valid", "bad2_including_invalid", "abs_rel", "rmse_m", "delta1", "edge_f1")) + "|")
    report.extend(["", "Timing includes both directional matches, explicit LR checking and depth conversion, excluding IO/plots/PLY and matcher construction. One warmup, median of timed repeats; CPU only. FPS is 1000/pipeline_ms.",
                   "", "Boundary protocol: adjacent log-depth jumps >0.05, both endpoints marked; matching tolerance is a Chebyshev radius of 2 Q pixels. GT edges do not depend on prediction availability. This is a local diagnostic, not an official boundary benchmark.",
                   "", "See sensitivity/sensitivity.png and CSVs for controlled noise and measured errors by distance. See README.md for formulas, masks, limitations and reproducible commands.",
                   "", f"Total experiment wall time: {perf_counter() - start:.1f} seconds."])
    (args.output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    generate(args.data, args.output)
    print(f"Done. Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
