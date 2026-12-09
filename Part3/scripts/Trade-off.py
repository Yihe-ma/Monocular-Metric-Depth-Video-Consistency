
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

def main():
    parser = argparse.ArgumentParser(description="Plot temporal MAE, throughput and stage-specific GPU memory.")
    parser.add_argument("--input", type=Path, default=Path("per_clip.csv"))
    parser.add_argument("--output", type=Path, default=Path("tradeoff_plot.png"))
    args = parser.parse_args()
    by_method = defaultdict(list)
    with args.input.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            by_method[row["method"]].append(row)

    methods = ["A0", "A1", "A2", "A3", "A4", "VDA"]
    def averages(key):
        return [mean(float(row[key]) for row in by_method[method]) for method in methods]

    rates = averages("estimated_serial_fps")
    errors = averages("flow_mae")
    inference = averages("inference_peak_gpu_mib")
    fusion = averages("post_peak_gpu_mib")

    fig, (tradeoff, memory) = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for i, method in enumerate(methods):
        tradeoff.scatter(rates[i], errors[i], color="#ca711e" if method == "VDA" else "#2c6594")
        tradeoff.annotate(method, (rates[i], errors[i]), xytext=(5, 5), textcoords="offset points")
    tradeoff.set(xlabel="Estimated serial throughput (FPS)", ylabel="Flow-aligned temporal MAE")
    tradeoff.margins(.10, .13)
    tradeoff.grid(alpha=.25)

    positions = list(range(len(methods)))
    memory.barh([p - .17 for p in positions], inference, height=.30, label="Model inference", color="#2c6594")
    for i, value in enumerate(fusion):
        if value:
            memory.barh(i + .17, value, height=.30, color="#2c8560", label="Fusion" if i == 1 else None)
            memory.annotate(f"{value:.1f}", (value, i + .17), xytext=(4, 0), textcoords="offset points", va="center")
        else:
            memory.text(1.12, i + .17, "No fusion stage", va="center", fontsize=8)
        memory.annotate(f"{inference[i]:.1f}", (inference[i], i - .17), xytext=(4, 0), textcoords="offset points", va="center")
    memory.set(xscale="log", xlim=(1, 9500), xlabel="Peak allocated GPU memory (MiB)",
               yticks=positions, yticklabels=methods)
    memory.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    memory.legend(loc="lower right", fontsize=8)
    memory.grid(axis="x", alpha=.25)
    fig.savefig(args.output, dpi=220)

if __name__ == "__main__":
    main()
