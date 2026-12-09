"""Render a recorded 2.5D parallax demo from Part 3 RGB videos and floating-point A4 outputs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np


CLIPS = ("tennis", "bmx-trees")
DEMO_FPS = 24
WIDTH, HEIGHT = 1360, 384


def read_clip(video_dir, run_dir, clip):
    manifest = json.loads((run_dir / clip / "inputs.json").read_text(encoding="utf-8"))["source_manifest"]
    path = video_dir / f"{clip}.avi"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["source_sha256"]:
        raise ValueError(f"RGB video hash mismatch for {clip}")
    depths = np.load(run_dir / clip / "A4_relative.npy", allow_pickle=False)
    shape = (manifest["frames"], manifest["height"], manifest["width"])
    if depths.shape != shape or depths.dtype != np.float32 or not np.isfinite(depths).all():
        raise ValueError(f"Invalid A4 array for {clip}")
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), DEMO_FPS):
            raise ValueError(f"Could not open {clip} at {DEMO_FPS} FPS")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) != shape[0] or any(frame.shape != (*shape[1:], 3) for frame in frames):
        raise ValueError(f"RGB frames and A4 maps do not align for {clip}")
    return frames, depths


def label(image, text, x, y, size, color, thickness=1):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def render_clip(writer, clip, frames, depths):
    # Display and warp share one range across every frame of a clip.
    lo, hi = np.percentile(depths[depths > 0], (2, 98))
    if hi <= lo:
        raise ValueError(f"No usable variation in the relative depth for {clip}")
    height, width = depths.shape[1:]
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    neutral_text = (230, 238, 244)
    accent = (208, 220, 132)
    canvas = np.full((HEIGHT, WIDTH, 3), (29, 23, 19), np.uint8)
    label(canvas, "A4 Flow-Guided Depth | 2.5D Parallax", 20, 42, 1.1, neutral_text, 2)
    for panel, title in enumerate(("RGB input", "A4 relative-depth prediction", "2.5D parallax output")):
        label(canvas, title, 20 + panel * 444, 101, 0.66, neutral_text, 2)
    label(canvas, "A4 relative inverse depth: brighter = closer. Parallax is rendered from the same RGB frame and A4 values.",
          20, 373, 0.52, neutral_text)
    hold_index = len(frames) // 2
    preview = None
    for t in range(len(frames) + 3 * DEMO_FPS):
        held = t >= len(frames)
        index = hold_index if held else t
        step = t - len(frames) if held else t
        period = 3 * DEMO_FPS if held else len(frames)
        shift = 18 * math.sin(2 * math.pi * step / period)
        closeness = np.clip((depths[index] - lo) / (hi - lo), 0, 1).astype(np.float32)
        rgb = frames[index]
        heatmap = cv2.applyColorMap(np.uint8(255 * closeness), cv2.COLORMAP_INFERNO)
        # Illustrative horizontal image warp, with larger shifts for nearer pixels.
        parallax = cv2.remap(rgb, x - shift * closeness, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        frame = canvas.copy()
        phase = "Frozen frame | virtual camera moves" if held else "Video playback"
        label(frame, f"{clip}  /  {phase}", 20, 70, 0.6, accent)
        for panel, view in enumerate((rgb, heatmap, parallax)):
            offset = 20 + panel * 444
            frame[110:110 + height, offset:offset + width] = view
        writer.write(frame)
        if held and step == period // 4:
            preview = frame
    return preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True, help="Prepared Part 3 AVI directory")
    parser.add_argument("--run", type=Path, required=True, help="Part 3 run directory with A4 arrays and inputs.json")
    parser.add_argument("output", type=Path, help="Output MP4 file")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        folder = Path(temp)
        video = folder / "demo.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), DEMO_FPS, (WIDTH, HEIGHT))
        if not writer.isOpened():
            raise OSError("Could not open MP4 writer")
        expected = 0
        try:
            for clip in CLIPS:
                frames, depths = read_clip(args.videos, args.run, clip)
                preview = render_clip(writer, clip, frames, depths)
                expected += len(frames) + 3 * DEMO_FPS
        finally:
            writer.release()
        reader = cv2.VideoCapture(str(video))
        count = 0
        try:
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                if frame.shape != (HEIGHT, WIDTH, 3):
                    raise ValueError("Unexpected demo output resolution")
                count += 1
        finally:
            reader.release()
        if count != expected:
            raise ValueError(f"Expected {expected} output frames, decoded {count}")
        video.replace(args.output)
        if not cv2.imwrite(str(args.output.with_suffix(".png")), preview):
            raise OSError("Could not write preview image")
    print(f"{args.output} | {count} frames, {count / DEMO_FPS:.2f} s")


if __name__ == "__main__":
    main()
