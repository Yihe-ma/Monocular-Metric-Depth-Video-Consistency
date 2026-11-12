"""Download the two assignment-specified public Middlebury quarter-resolution ZIPs."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

BASE = "https://vision.middlebury.edu/stereo/submit3/zip/"
ARCHIVES = ("MiddEval3-data-Q.zip", "MiddEval3-GT0-Q.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/MiddEval3"))
    args = parser.parse_args()
    root = args.root.resolve()
    cache = root / "archives"
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ARCHIVES:
        target = cache / name
        if not target.exists():
            temporary = target.with_suffix(".zip.part")
            print(f"Downloading {BASE + name}", flush=True)
            request = urllib.request.Request(BASE + name, headers={"User-Agent": "CV-course-stereo/1.0"})
            with urllib.request.urlopen(request, timeout=120) as source, temporary.open("wb") as dest:
                while block := source.read(1024 * 1024):
                    dest.write(block)
            temporary.replace(target)
        with zipfile.ZipFile(target) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Corrupt archive member: {bad}")
            for member in archive.infolist():
                # Official archives already contain a top-level MiddEval3/ folder.
                relative = Path(member.filename)
                if relative.parts[0] == "MiddEval3":
                    relative = Path(*relative.parts[1:])
                resolved = (root / relative).resolve()
                if not resolved.is_relative_to(root):
                    raise ValueError(f"Unsafe archive path: {member.filename}")
                if member.is_dir():
                    resolved.mkdir(parents=True, exist_ok=True)
                else:
                    resolved.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source, resolved.open("wb") as dest:
                        import shutil
                        shutil.copyfileobj(source, dest)
        records.append({"url": BASE + name, "bytes": target.stat().st_size,
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
        print(f"Extracted {name}", flush=True)
    scenes = sorted((root / "trainingQ").glob("*/calib.txt"))
    if len(scenes) != 15:
        raise RuntimeError(f"Expected 15 training scenes, got {len(scenes)}")
    for calibration in scenes:
        for name in ("im0.png", "im1.png", "disp0GT.pfm", "mask0nocc.png"):
            if not (calibration.parent / name).is_file():
                raise FileNotFoundError(calibration.parent / name)
    manifest = {"resolution": "Q", "archives": records, "training_scenes": [p.parent.name for p in scenes]}
    (root / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified all 15 training scenes in {root / 'trainingQ'}")


if __name__ == "__main__":
    main()
