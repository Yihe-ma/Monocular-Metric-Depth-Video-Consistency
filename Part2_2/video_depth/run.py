"""Run official VDA-S and frame-wise DA-V2-S on identical decoded frames.

The raw maps are relative depth, so no metres or ground-truth accuracy are claimed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
VDA_REPO = ROOT / "third_party" / "Video-Depth-Anything"
DA2_REPO = ROOT / "third_party" / "Depth-Anything-V2"
CONFIG = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_frames(path: Path, max_frames: int, max_res: int, target_fps: float) -> tuple[np.ndarray, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if source_fps <= 0:
        raise ValueError("Video has no valid FPS metadata")
    stride = max(1, round(source_fps / target_fps)) if target_fps > 0 else 1
    frames = []
    index = 0
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if index % stride == 0:
            h, w = bgr.shape[:2]
            if max(h, w) > max_res:
                scale = max_res / max(h, w)
                bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        index += 1
    cap.release()
    if len(frames) < 2:
        raise ValueError("At least two decoded frames are needed")
    return np.stack(frames), source_fps / stride, stride


def load_vda(device: str):
    sys.path.insert(0, str(VDA_REPO))
    from video_depth_anything.video_depth import VideoDepthAnything

    path = ROOT / "checkpoints" / "video_depth_anything_vits.pth"
    model = VideoDepthAnything(**CONFIG)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), path


def load_da2(device: str):
    sys.path.insert(0, str(DA2_REPO))
    from depth_anything_v2.dpt import DepthAnythingV2

    path = ROOT / "checkpoints" / "depth_anything_v2_vits.pth"
    model = DepthAnythingV2(**CONFIG)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), path


def predict(frames: np.ndarray, fps: float, input_size: int, device: str) -> tuple[np.ndarray, np.ndarray, dict]:
    model, vda_path = load_vda(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    vda, _ = model.infer_video_depth(frames, fps, input_size=input_size, device=device, fp32=device != "cuda")
    if device == "cuda":
        torch.cuda.synchronize()
        vda_peak = torch.cuda.max_memory_allocated() / 1024**2
    else:
        vda_peak = None
    vda_sec = time.perf_counter() - start
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    model, da2_path = load_da2(device)
    h, w = frames.shape[1:3]
    # Match the upstream VDA width adjustment for extra-wide clips.
    ratio = max(h, w) / min(h, w)
    da2_size = round((int(input_size * 1.777 / ratio) if ratio > 1.78 else input_size) / 14) * 14 if ratio > 1.78 else input_size
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        # DA2's official infer_image uses FP32; autocast gives the matching FP16 setting.
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            da2 = np.stack([model.infer_image(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), input_size=da2_size) for frame in frames])
    if device == "cuda":
        torch.cuda.synchronize()
        da2_peak = torch.cuda.max_memory_allocated() / 1024**2
    else:
        da2_peak = None
    da2_sec = time.perf_counter() - start
    del model
    return vda, da2, {
        "video_depth_anything": {"seconds": vda_sec, "fps": len(frames) / vda_sec, "amortized_ms_per_frame": 1000 * vda_sec / len(frames), "peak_allocated_mib": vda_peak, "checkpoint": str(vda_path), "checkpoint_bytes": vda_path.stat().st_size, "checkpoint_sha256": sha256(vda_path)},
        "depth_anything_v2": {"seconds": da2_sec, "fps": len(frames) / da2_sec, "amortized_ms_per_frame": 1000 * da2_sec / len(frames), "peak_allocated_mib": da2_peak, "checkpoint": str(da2_path), "checkpoint_bytes": da2_path.stat().st_size, "checkpoint_sha256": sha256(da2_path)},
    }


def normalized(depths: np.ndarray) -> tuple[np.ndarray, float]:
    valid = depths[np.isfinite(depths) & (depths > 0)]
    if valid.size == 0:
        raise ValueError("Model returned no positive finite depths")
    scale = float(np.median(valid))
    return depths / scale, scale


def positive_frame_medians(depths: np.ndarray) -> np.ndarray:
    result = []
    for depth in depths:
        valid = depth[np.isfinite(depth) & (depth > 0)]
        result.append(float(np.median(valid)) if valid.size else float("nan"))
    return np.asarray(result)


def flow_error(frames: np.ndarray, vda: np.ndarray, da2: np.ndarray, width: int = 320) -> tuple[list[float], list[float], list[float]]:
    """FB-consistent flow; both methods use exactly the same valid pixels."""
    h, w = frames.shape[1:3]
    size = (min(width, w), round(h * min(width, w) / w))
    grey = [cv2.cvtColor(cv2.resize(f, size), cv2.COLOR_RGB2GRAY) for f in frames]
    maps_v = [cv2.resize(d, size) for d in vda]
    maps_d = [cv2.resize(d, size) for d in da2]
    grid_x, grid_y = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
    errors_v, errors_d, coverage = [], [], []
    for i in range(len(frames) - 1):
        fwd = cv2.calcOpticalFlowFarneback(grey[i], grey[i + 1], None, .5, 3, 15, 3, 5, 1.2, 0)
        bwd = cv2.calcOpticalFlowFarneback(grey[i + 1], grey[i], None, .5, 3, 15, 3, 5, 1.2, 0)
        xy = np.stack((grid_x + fwd[..., 0], grid_y + fwd[..., 1]), axis=-1)
        back = cv2.remap(bwd, xy, None, cv2.INTER_LINEAR)
        fb = np.linalg.norm(fwd + back, axis=2)
        warped_v = cv2.remap(maps_v[i + 1], xy, None, cv2.INTER_LINEAR)
        warped_d = cv2.remap(maps_d[i + 1], xy, None, cv2.INTER_LINEAR)
        valid = (xy[..., 0] >= 0) & (xy[..., 0] < size[0] - 1) & (xy[..., 1] >= 0) & (xy[..., 1] < size[1] - 1)
        valid &= (fb < 1.0)
        valid &= np.isfinite(maps_v[i]) & np.isfinite(warped_v) & (maps_v[i] > 0) & (warped_v > 0)
        valid &= np.isfinite(maps_d[i]) & np.isfinite(warped_d) & (maps_d[i] > 0) & (warped_d > 0)
        errors_v.append(float(np.mean(np.abs(maps_v[i][valid] - warped_v[valid]))) if np.any(valid) else float("nan"))
        errors_d.append(float(np.mean(np.abs(maps_d[i][valid] - warped_d[valid]))) if np.any(valid) else float("nan"))
        coverage.append(float(np.mean(valid)))
    return errors_v, errors_d, coverage


def colorize(depth: np.ndarray, lo: float, hi: float) -> np.ndarray:
    q = np.clip((depth - lo) / (hi - lo), 0, 1)
    rgb = cv2.applyColorMap((q * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=48)
    parser.add_argument("--max-res", type=int, default=640)
    parser.add_argument("--target-fps", type=float, default=-1)
    parser.add_argument("--input-size", type=int, default=392)
    parser.add_argument("--eval-every", type=int, default=8)
    args = parser.parse_args()
    if args.max_frames < 2 or args.max_res < 32 or args.input_size < 14 or args.eval_every < 1:
        parser.error("Invalid frame count, resolution, input size, or evaluation interval")
    args.output.mkdir(parents=True, exist_ok=True)
    frames, fps, stride = read_frames(args.input, args.max_frames, args.max_res, args.target_fps)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vda, da2, performance = predict(frames, fps, args.input_size, device)
    if vda.shape != da2.shape or vda.shape != frames.shape[:3]:
        raise ValueError(f"Output shapes differ: {frames.shape}, {vda.shape}, {da2.shape}")
    np.savez_compressed(args.output / "raw_depths.npz", vda=vda.astype(np.float32), da2=da2.astype(np.float32))
    vn, vs = normalized(vda)
    dn, ds = normalized(da2)
    pooled = np.concatenate((vn.ravel(), dn.ravel()))
    lo, hi = [float(x) for x in np.percentile(pooled[np.isfinite(pooled)], [2, 98])]
    ve, de, coverage = flow_error(frames, vn, dn)
    with (args.output / "temporal_pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_i", "frame_j", "vda_flow_mae", "da2_flow_mae", "valid_fraction"])
        writer.writerows((i, i + 1, ve[i], de[i], coverage[i]) for i in range(len(ve)))
    median_v = positive_frame_medians(vn)
    median_d = positive_frame_medians(dn)
    with (args.output / "frame_medians.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "vda_median_normalized", "da2_median_normalized"])
        writer.writerows((i, float(median_v[i]), float(median_d[i])) for i in range(len(frames)))
    eval_ids = sorted(set(range(0, len(frames), args.eval_every)) | {len(frames) - 1})
    for i in eval_ids:
        panel = np.concatenate((frames[i], colorize(vn[i], lo, hi), colorize(dn[i], lo, hi)), axis=1)
        cv2.imwrite(str(args.output / f"comparison_{i:04d}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    manifest = {
        "source": str(args.input.resolve()), "source_sha256": sha256(args.input),
        "source_kind": "official demonstration, not self-recorded" if VDA_REPO / "assets" in args.input.resolve().parents else "user-provided; check recording provenance",
        "frames": len(frames), "height": int(frames.shape[1]), "width": int(frames.shape[2]), "fps": fps, "decode_stride": stride,
        "input_size": args.input_size, "device": device, "precision": "FP16 autocast" if device == "cuda" else "FP32",
        "normalization": "one positive-pixel median per whole clip per model; visualization and temporal metrics only",
        "raw_output_units": "relative; not metres", "visualization_range_shared": [lo, hi], "evaluation_frames": eval_ids,
        "flow": "Farneback forward-backward, <1 px consistency on <=320 px-wide frames; common positive finite support; no per-frame scale fitting",
        "vda_raw_median": vs, "da2_raw_median": ds,
        "vda_flow_mae_mean": float(np.nanmean(ve)), "da2_flow_mae_mean": float(np.nanmean(de)),
        "vda_frame_median_cv": float(np.nanstd(median_v) / np.nanmean(median_v)),
        "da2_frame_median_cv": float(np.nanstd(median_d) / np.nanmean(median_d)),
        "performance": performance, "torch": torch.__version__, "opencv": cv2.__version__,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "official_repository_commits": {"VDA": "4f5ae23172ba60fd7bc11ef671cca678842c7072", "DA2": "a561b849ebae10a6f5ef49e26c83cbbcd36c71bf"},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("frames", "vda_flow_mae_mean", "da2_flow_mae_mean", "vda_frame_median_cv", "da2_frame_median_cv")}, indent=2))


if __name__ == "__main__":
    main()
