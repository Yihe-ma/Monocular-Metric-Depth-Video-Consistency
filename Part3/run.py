"""Run the direction-A ablation on matched RGB and cached Part 2.2 predictions."""
import argparse
import importlib.util
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluation import boundary_scores, evaluate, mean_finite, table, visuals
from fusion import fuse


SELF = ("tree_stastic", "tree_move", "inside_stastic", "inside_move")
COURSE = "davis_rollercoaster"
DYNAMIC = ("bmx-trees", "tennis")


def upstream(root):
    path = root / "video_depth" / "run.py"
    spec = importlib.util.spec_from_file_location("part22_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_clip(api, cache, video):
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if api.sha256(video) != manifest["source_sha256"]:
        raise ValueError(f"RGB source hash differs from the Part 2.2 run: {video}")
    shape = tuple(manifest[k] for k in ("frames", "height", "width"))
    frames, fps, stride = api.read_frames(video, shape[0], max(shape[1:]), manifest["fps"])
    if frames.shape[:3] != shape or stride != manifest["decode_stride"] or not np.isclose(fps, manifest["fps"]):
        raise ValueError(f"Frame sampling differs from the Part 2.2 manifest: {video}")
    maps = {}
    with np.load(cache / "raw_depths.npz", allow_pickle=False) as data:
        for key, name in (("da2", "A0"), ("vda", "VDA")):
            raw = data[key]
            if raw.shape != shape or raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise ValueError(f"Unexpected {key} array in {cache}")
            maps[name], scale = api.normalized(raw)
            if not np.isclose(scale, manifest[f"{key}_raw_median"]):
                raise ValueError(f"{key} median differs from the manifest")
    return manifest, frames, maps


def measure(frames, depths, variant, args):
    fuse(frames[:2], depths[:2], variant, args)
    samples = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = fuse(frames, depths, variant, args)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start, torch.cuda.max_memory_allocated() / 1024**2))
    return result, samples


def run_clip(args, api, clip, out):
    is_course = clip == COURSE
    if clip in DYNAMIC:
        cache = args.dynamic_cache / clip
        video = args.dynamic_videos / (clip + ".avi")
    elif is_course:
        cache = args.course_cache / clip
        video = args.course_videos / (clip + ".mp4")
    else:
        cache = args.self_cache / clip
        video = args.part2 / "self_video" / (clip + ".mp4")
    manifest, frames, maps = read_clip(api, cache, video)
    if manifest["visualization_range_shared"][1] <= manifest["visualization_range_shared"][0]:
        raise ValueError(f"Invalid visualization limits in {cache}")
    out.mkdir()
    timings = []
    costs = {}
    for variant in range(1, 5):
        name = f"A{variant}"
        maps[name], samples = measure(frames, maps["A0"], variant, args)
        costs[name] = (float(np.median([s for s, _ in samples])), max(p for _, p in samples))
        timings.extend({"method": name, "repeat": j + 1, "post_seconds": s, "post_peak_gpu_mib": p}
                       for j, (s, p) in enumerate(samples))
        np.save(out / f"{name}_relative.npy", maps[name] * np.float32(manifest["da2_raw_median"]))
    weights = dict.fromkeys(range(1, len(frames)))
    fuse(frames, maps["A0"], 4, args, weights)
    rows = evaluate(frames, maps, manifest["decode_stride"], out)
    if args.boundaries and (args.boundaries / clip).is_dir():
        boundary_scores(args.boundaries / clip, maps, out, args.edge_jump, args.edge_tolerance)
    visuals(frames, maps, manifest, weights, out)
    for row in rows:
        name = row["method"]
        source = manifest["performance"]["video_depth_anything" if name == "VDA" else "depth_anything_v2"]
        seconds, peak = costs.get(name, (0., 0.))
        total = source["seconds"] + seconds
        row.update(clip=clip, group="dynamic" if clip in DYNAMIC else ("supplementary" if is_course else "self_recorded"),
                   frames=len(frames), width=manifest["width"], height=manifest["height"],
                   model_input_size_setting=manifest["input_size"], weights_mb=source["checkpoint_bytes"]/1e6,
                   cached_inference_s=source["seconds"], post_s=seconds,
                   estimated_serial_fps=len(frames)/total, estimated_serial_ms_frame=1000*total/len(frames),
                   inference_peak_gpu_mib=source["peak_allocated_mib"], post_peak_gpu_mib=peak,
                   inference_gpu=manifest["gpu"], post_gpu=torch.cuda.get_device_name(0))
    table(out / "metrics.csv", rows)
    table(out / "timings.csv", timings)
    provenance = {"source_manifest": manifest, "source_video": str(video),
                  "raw_depths_sha256": api.sha256(cache / "raw_depths.npz"),
                  "selected_source_frames": [i * manifest["decode_stride"] for i in range(len(frames))]}
    (out / "inputs.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part2", type=Path, required=True, help="Part 2.2 root with video_depth/run.py and self_video/")
    parser.add_argument("--self-cache", type=Path, help="Directory of per-clip Part 2.2 run folders")
    parser.add_argument("--course-cache", type=Path, help="Parent of the davis_rollercoaster run folder")
    parser.add_argument("--course-videos", type=Path, help="Directory containing davis_rollercoaster.mp4")
    parser.add_argument("--dynamic-cache", type=Path)
    parser.add_argument("--dynamic-videos", type=Path)
    parser.add_argument("--clips", nargs="+", choices=(*SELF, COURSE, *DYNAMIC), default=list(SELF))
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--alpha", type=float, default=.5, help="Maximum history weight")
    parser.add_argument("--fb-px", type=float, default=1., help="Rejection threshold at fusion resolution")
    parser.add_argument("--photo-sigma", type=float, default=.1, help="Photometric residual decay on a 0 to 1 scale")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boundaries", type=Path, help="Optional independently annotated clip/frame PNGs")
    parser.add_argument("--edge-jump", type=float, default=.05)
    parser.add_argument("--edge-tolerance", type=int, default=2)
    args = parser.parse_args()
    if len(set(args.clips)) != len(args.clips) or args.repeats < 1:
        parser.error("Specify unique clips and a positive repeat count")
    if not (0 < args.alpha <= 1 and 0 < args.fb_px < float("inf") and 0 < args.photo_sigma < float("inf")):
        parser.error("Invalid fusion parameters")
    if COURSE in args.clips and not (args.course_cache and args.course_videos):
        parser.error("The supplementary clip needs --course-cache and --course-videos")
    if any(c in SELF for c in args.clips) and args.self_cache is None:
        parser.error("Self-recorded clips need --self-cache")
    if any(c in DYNAMIC for c in args.clips) and not (args.dynamic_cache and args.dynamic_videos):
        parser.error("Dynamic clips need --dynamic-cache and --dynamic-videos")
    if args.boundaries and not any((args.boundaries / clip).is_dir() for clip in args.clips):
        parser.error("No selected clip has an annotation folder under --boundaries")
    if not 0 < args.edge_jump < 1 or args.edge_tolerance < 0:
        parser.error("Invalid boundary evaluation settings")
    if args.output.exists():
        parser.error("Output path exists. Select a new run directory.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this benchmark")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    api = upstream(args.part2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        root = Path(staging) / "run"
        root.mkdir()
        rows = []
        for clip in args.clips:
            print(f"Processing {clip}", flush=True)
            rows.extend(run_clip(args, api, clip, root / clip))
        table(root / "per_clip.csv", rows)
        means = []
        for group, method in sorted({(r["group"], r["method"]) for r in rows}):
            subset = [r for r in rows if (r["group"], r["method"]) == (group, method)]
            means.append({"group": group, "method": method, "clips": len(subset),
                          **{key: mean_finite(r[key] for r in subset)
                             for key in ("flow_mae", "frame_median_cv", "coverage")}})
        table(root / "macro_means.csv", means)
        config = {**vars(args), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                  "cuda": torch.version.cuda, "opencv": cv2.__version__, "numpy": np.__version__,
                  "python": platform.python_version(), "opencv_threads": cv2.getNumThreads()}
        (root / "run.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
        os.rename(root, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
