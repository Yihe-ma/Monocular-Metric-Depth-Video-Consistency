"""Plot five RTX A6000 runs using saved comparisons and per-frame medians."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-runs", type=Path, default=ROOT / "outputs/video_depth_self",
                        help="Directory containing the four self-recorded run folders")
    parser.add_argument("--course-run", type=Path, default=ROOT / "outputs/course/davis_rollercoaster",
                        help="Course clip run folder containing manifest.json")
    args = parser.parse_args()
    runs = [
        ("Tree / static", args.self_runs / "tree_stastic"),
        ("Tree / moving", args.self_runs / "tree_move"),
        ("Indoor / static", args.self_runs / "inside_stastic"),
        ("Indoor / moving", args.self_runs / "inside_move"),
        ("Rollercoaster", args.course_run),
    ]
    figures = ROOT / "report/figures"
    images, panels = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    traces, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    panels.flat[-1].axis("off")
    axes.flat[-1].axis("off")
    for i, (label, folder) in enumerate(runs):
        meta = json.loads((folder / "manifest.json").read_text())
        if meta["gpu"] != "NVIDIA RTX A6000":
            parser.error(f"{folder} was recorded on {meta['gpu']}; select the A6000 run directory")
        kind = "Course" if i == 4 else "Self-recorded"
        title = f"{label} | {kind}"
        frame = cv2.imread(str(folder / "comparison_0032.png"))
        panels.flat[i].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        panels.flat[i].set_title(f"{title}\nFrame 32 at {32/meta['fps']:.2f} s")
        panels.flat[i].axis("off")
        with (folder / "frame_medians.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == meta["frames"]
        ax = axes.flat[i]
        for key, name in [("vda", "VDA-S"), ("da2", "DA2-S")]:
            ax.plot([int(r["frame"])/meta["fps"] for r in rows],
                    [float(r[f"{key}_median_normalized"]) for r in rows], label=name)
        if i == 4:
            ax.set_yscale("log")
            ax.set_ylabel("Median (log scale)")
        else:
            ax.set_ylabel("Median")
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=.25)
    axes.flat[0].legend()
    images.suptitle("RGB input   /   Video Depth Anything   /   Depth Anything V2", fontsize=16)
    traces.suptitle("Relative depth: positive-pixel frame medians after clip normalization")
    figures.mkdir(parents=True, exist_ok=True)
    images.savefig(figures / "a6000_five_clips.png", dpi=150)
    traces.savefig(figures / "a6000_five_median_traces.png", dpi=150)


if __name__ == "__main__":
    main()
