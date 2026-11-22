"""Package numbered course RGB sequences as verified lossless FFV1 videos."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, destination, name, fps):
    files = sorted(p for p in (source / name).iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
    if len(files) < 2:
        raise ValueError(f"Too few frames in {source / name}")
    ids = [int(p.stem) for p in files]
    if ids != list(range(len(files))):
        raise ValueError(f"Expected consecutive frames starting at 00000 in {name}")
    first = cv2.imread(str(files[0]))
    if first is None:
        raise ValueError(f"Cannot decode {files[0]}")
    h, w = first.shape[:2]
    if w % 2 or h % 2:
        raise ValueError("FFV1 packaging requires even dimensions to avoid encoder truncation")
    path = destination / (name + ".avi")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
    if not writer.isOpened():
        raise OSError("FFV1 encoder unavailable in this OpenCV build")
    records = []
    try:
        for p in files:
            image = cv2.imread(str(p))
            if image is None or image.shape != first.shape:
                raise ValueError(f"Invalid image dimensions: {p}")
            mask = source / (name + "_mask") / (p.stem + ".png")
            if not mask.is_file():
                raise ValueError(f"Missing mask: {mask}")
            writer.write(image)
            records.append({"frame": p.name, "sha256": digest(p), "mask_sha256": digest(mask)})
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(path))
    try:
        for p in files:
            ok, decoded = cap.read()
            if not ok or not np.array_equal(decoded, cv2.imread(str(p))):
                raise ValueError(f"Lossless round-trip verification failed: {p}")
        if cap.read()[0]:
            raise ValueError("Unexpected extra video frames")
    finally:
        cap.release()
    metadata = {"source": str(source / name), "codec": "FFV1", "fps": fps,
                "fps_provenance": "user-selected playback/inference setting; source FPS unverified",
                "width": w, "height": h, "video_sha256": digest(path), "frames": records,
                "mask_use": "fingerprinted only; annotation semantics unverified"}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{name}: verified {len(files)} lossless frames, {w}x{h}, {fps} FPS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for both sequences")
    parser.add_argument("--fps", type=float, required=True)
    args = parser.parse_args()
    if not 0 < args.fps < 1000:
        parser.error("FPS must be positive and finite")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("bmx-trees", "tennis"):
        prepare(args.source, args.output, name, args.fps)


if __name__ == "__main__":
    main()
