
"""Summarize the archived Part 1.2 measurements without rerunning inference."""

import csv
import math
from pathlib import Path
from statistics import mean
import sys


RESULTS = Path(__file__).resolve().parents[1] / "results" / "other results"
RAW = RESULTS / "output_depth"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def average(rows, column):
    return mean(value for row in rows if math.isfinite(value := float(row[column])))


def summarize():
    for scene, name in (("room", "Indoor"), ("tree", "Outdoor")):
        directory = RAW / "pairs" / scene
        timing = {row["Clip"].lower(): row for row in read_csv(directory / "temporal_metrics.csv")}
        for file, key, camera in (("stable", "static", "static"), ("moving", "moving", "moving")):
            yield summarize_clip(name, camera, directory / f"{file}_metrics.csv", timing[key])
    for clip in ("bmx-trees", "tennis"):
        yield summarize_clip(clip, "dynamic", RAW / "teacher_data" / clip / f"{clip}_metrics.csv")
    yield summarize_clip("DAVIS", "dynamic", RESULTS / "output_depth_davis_fixed" / "davis_fixed_metrics.csv")


def summarize_clip(name, camera, source, timing=None):
    rows = read_csv(source)
    drift = max(abs(float(row["drift"]) - 1.0) for row in rows) * 100
    return {
        "clip": name,
        "camera": camera,
        "frames": len(rows),
        "f2f_mean": f"{average(rows, 'f2f_diff'):.4f}",
        "max_drift_percent": f"{drift:.2f}",
        "legacy_opw_all": f"{average(rows, 'opw_all'):.4f}",
        "legacy_opw_motion": f"{average(rows, 'opw_motion'):.4f}",
        "fps": f"{float(timing['FPS']):.2f}" if timing else "",
        "peak_mib": f"{float(timing['Peak Mem (MB)']):.1f}" if timing else "",
        "source": source.relative_to(RESULTS.parent).as_posix(),
    }


if __name__ == "__main__":
    records = list(summarize())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
