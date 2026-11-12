"""Download the two official relative-depth Small checkpoints and record hashes."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "checkpoints"
WEIGHTS = {
    "video_depth_anything_vits.pth": "https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth?download=true",
    "depth_anything_v2_vits.pth": "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth?download=true",
}


def main() -> None:
    DEST.mkdir(exist_ok=True)
    manifest = {}
    for name, url in WEIGHTS.items():
        target = DEST / name
        if not target.exists() or target.stat().st_size < 1_000_000:
            partial = target.with_suffix(".part")
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            partial.replace(target)
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        manifest[name] = {"url": url, "bytes": target.stat().st_size, "sha256": digest.hexdigest()}
        print(f"{name}: {target.stat().st_size:,} bytes, SHA256 {digest.hexdigest()}")
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
