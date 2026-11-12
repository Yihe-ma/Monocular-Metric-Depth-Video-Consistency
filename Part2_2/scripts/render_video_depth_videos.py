"""Render fixed-scale RGB/VDA/DA2 MP4 comparisons from saved real runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from video_depth.run import colorize, normalized, read_frames, sha256

NAMES = ("tree_stastic", "tree_move", "inside_stastic", "inside_move")


def main() -> None:
    for name in NAMES:
        folder = ROOT / "outputs" / "video_depth_self" / name
        info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        source = ROOT / "self_video" / f"{name}.mp4"
        assert sha256(source) == info["source_sha256"], name
        frames, fps, stride = read_frames(source, 64, 640, 10)
        assert len(frames) == info["frames"] and stride == info["decode_stride"] and fps == info["fps"], name
        with np.load(folder / "raw_depths.npz") as depths:
            vn, _ = normalized(depths["vda"])
            dn, _ = normalized(depths["da2"])
        assert vn.shape == dn.shape == frames.shape[:3], name
        lo, hi = info["visualization_range_shared"]
        h, w = frames.shape[1:3]
        output = folder / "comparison_video.mp4"
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 3, h + 28))
        if not writer.isOpened():
            raise RuntimeError(f"Could not create {output}")
        header = np.full((28, w * 3, 3), 255, dtype=np.uint8)
        for j, label in enumerate(("RGB", "VDA-S", "DA2-S")):
            cv2.putText(header, label, (j * w + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
        for frame, v, d in zip(frames, vn, dn):
            panel = np.concatenate((frame, colorize(v, lo, hi), colorize(d, lo, hi)), axis=1)
            writer.write(np.vstack((header, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))))
        writer.release()
        check = cv2.VideoCapture(str(output))
        count = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
        check.release()
        if count != len(frames):
            raise RuntimeError(f"Rendered frame count mismatch for {name}: {count} != {len(frames)}")
        print(f"{name}: {count} frames, {fps:g} fps, fixed range [{lo:.4g}, {hi:.4g}], {output}")


if __name__ == "__main__":
    main()
