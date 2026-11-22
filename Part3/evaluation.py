"""Shared-support temporal evaluation and fixed-range visual comparisons."""
import csv
from pathlib import Path

import cv2
import numpy as np

from fusion import flow


def table(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_finite(values):
    valid = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(valid)) if valid else None


def evaluate(frames, maps, stride, out):
    h, w = frames.shape[1:3]
    size = min(320, w), round(h * min(320, w) / w)
    x, y = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
    base = np.stack((x, y), axis=-1)
    pairs, medians = [], []
    for i, frame in enumerate(frames):
        row = {"frame": i, "source_frame": i * stride}
        small = {}
        for name, depths in maps.items():
            depth = depths[i]
            positive = depth[depth > 0]
            row[name] = float(np.median(positive)) if positive.size else None
            small[name] = cv2.resize(depth, size)
        medians.append(row)
        gray = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_RGB2GRAY)
        if i:
            forward = flow(last_gray, gray)
            xy = base + forward
            back = cv2.remap(flow(gray, last_gray), xy, None, cv2.INTER_LINEAR)
            valid = ((xy[..., 0] >= 0) & (xy[..., 0] < size[0] - 1)
                     & (xy[..., 1] >= 0) & (xy[..., 1] < size[1] - 1)
                     & (np.linalg.norm(forward + back, axis=-1) < 1.0))
            warped = {k: cv2.remap(v, xy, None, cv2.INTER_LINEAR) for k, v in small.items()}
            # Freeze support using only the two original Part 2.2 methods.
            for name in ("A0", "VDA"):
                valid &= (last[name] > 0) & (warped[name] > 0)
            pair = {"frame_i": i - 1, "frame_j": i, "valid_pixels": int(valid.sum()),
                    "coverage": float(valid.mean())}
            for name in maps:
                pair[name] = (float(np.abs(last[name][valid] - warped[name][valid]).mean())
                              if valid.any() else None)
            pairs.append(pair)
        last, last_gray = small, gray
    table(out / "temporal_pairs.csv", pairs)
    table(out / "frame_medians.csv", medians)
    rows = []
    for name in maps:
        trace = np.array([r[name] for r in medians if r[name] is not None])
        rows.append({"method": name, "flow_mae": mean_finite(r[name] for r in pairs),
                     "frame_median_cv": float(trace.std() / trace.mean()) if trace.size else None,
                     "valid_pairs": sum(r[name] is not None for r in pairs),
                     "median_frames": len(trace), "coverage": mean_finite(r["coverage"] for r in pairs)})
    return rows


def color(depth, limits):
    lo, hi = limits
    index = (255 * np.clip((depth - lo) / (hi - lo), 0, 1)).astype(np.uint8)
    return cv2.applyColorMap(index, cv2.COLORMAP_INFERNO)


def label(panel, name):
    panel = cv2.resize(panel, (round(panel.shape[1] * 300 / panel.shape[0]), 300))
    panel = cv2.copyMakeBorder(panel, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(panel, name, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .53, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def visuals(frames, maps, manifest, weights, out):
    limits = manifest["visualization_range_shared"]
    ids = set(manifest["evaluation_frames"])
    writer = None
    try:
        for i, rgb in enumerate(frames):
            panels = [label(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "RGB")]
            panels.extend(label(color(maps[k][i], limits), k) for k in ("A0", "A1", "A2", "A3", "A4", "VDA"))
            w = weights.get(i)
            diagnostic = (cv2.applyColorMap(np.uint8(255 * w), cv2.COLORMAP_VIRIDIS)
                          if w is not None else np.zeros_like(rgb))
            panels.append(label(diagnostic, "A4 history weight"))
            panel = np.vstack((np.hstack(panels[:4]), np.hstack(panels[4:])))
            if writer is None:
                writer = cv2.VideoWriter(str(out / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         manifest["fps"], (panel.shape[1], panel.shape[0]))
                if not writer.isOpened():
                    raise OSError("Cannot initialize MP4 encoder")
            writer.write(panel)
            if i in ids:
                write_image(out / f"comparison_{i:04d}.png", panel)
                # Largest local A4 vs A0 change, selected without any depth labels.
                diff = np.abs(maps["A4"][i] - maps["A0"][i])
                side = max(2, min(diff.shape) // 4)
                scores = cv2.boxFilter(diff, -1, (side, side))
                radius = side // 2
                interior = scores[radius:diff.shape[0]-radius, radius:diff.shape[1]-radius]
                y, x = np.unravel_index(interior.argmax(), interior.shape)
                crop = np.s_[y:y+side, x:x+side]
                context = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.rectangle(context, (int(x), int(y)), (int(x+side-1), int(y+side-1)), (0,255,0), 2)
                zoom = [label(context, "Selected region"), label(cv2.cvtColor(rgb[crop], cv2.COLOR_RGB2BGR), "RGB crop")]
                zoom.extend(label(color(maps[k][i][crop], limits), k) for k in ("A0", "A4", "VDA"))
                write_image(out / f"detail_{i:04d}.png", np.hstack(zoom))
    finally:
        if writer is not None:
            writer.release()


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def boundary_scores(directory, maps, out, threshold, tolerance):
    """Compare depth steps to independently traced discontinuities in labeled ROIs."""
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise ValueError(f"Missing annotated frames in {directory}")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*tolerance+1, 2*tolerance+1))
    rows = []
    for path in paths:
        i = int(path.stem)
        labels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if (not 0 <= i < len(maps["A0"]) or labels is None or labels.shape != maps["A0"].shape[1:]
                or not np.isin(labels, [0, 128, 255]).all()):
            raise ValueError(f"Invalid annotation or frame index: {path}")
        roi, truth = labels > 0, labels == 255
        if not truth.any():
            raise ValueError(f"No reference boundary: {path}")
        near_truth = cv2.dilate(truth.astype(np.uint8), kernel).astype(bool)
        for name, depths in maps.items():
            d = depths[i]
            # Relative jump across valid positive neighboring pixels.
            pred = np.zeros_like(roi)
            for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
                pair_valid = roi[a] & roi[b] & (d[a] > 0) & (d[b] > 0)
                jump = np.abs(d[a] - d[b]) > threshold * np.maximum(d[a], d[b])
                pred[a] |= pair_valid & jump
            near_pred = cv2.dilate(pred.astype(np.uint8), kernel).astype(bool)
            rows.append({"frame": i, "method": name, "roi_pixels": int(roi.sum()),
                         "predicted_edge_pixels": int(pred.sum()), "reference_edge_pixels": int(truth.sum()),
                         "precision": float(near_truth[pred].mean()) if pred.any() else None,
                         "recall": float(near_pred[truth].mean())})
    table(out / "boundary_scores.csv", rows)
