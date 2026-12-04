import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

CSV_PATH = "per_clip.csv"
OUT_PATH = "tradeoff_plot.png"

df = pd.read_csv(CSV_PATH)

mean_df = (
    df.groupby("method")
    .agg(
        flow_mae=("flow_mae", "mean"),
        fps=("estimated_serial_fps", "mean"),
        infer_peak=("inference_peak_gpu_mib", "mean"),
        post_peak=("post_peak_gpu_mib", "mean"),
    )
    .reset_index()
)

order = ["A0", "A1", "A2", "A3", "A4", "VDA"]
mean_df["method"] = pd.Categorical(mean_df["method"], categories=order, ordered=True)
mean_df = mean_df.sort_values("method").reset_index(drop=True)

print(mean_df.round(3).to_string(index=False))

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]}
)

# accuracy and spped
is_video = mean_df["method"].astype(str).eq("VDA")
ax1.scatter(
    mean_df.loc[~is_video, "fps"], mean_df.loc[~is_video, "flow_mae"],
    s=140, c="steelblue", edgecolors="k", linewidths=0.8,
    label="frame-wise + fusion (A0-A4)", zorder=3,
)
ax1.scatter(
    mean_df.loc[is_video, "fps"], mean_df.loc[is_video, "flow_mae"],
    s=140, c="darkorange", edgecolors="k", linewidths=0.8,
    label="video depth model (VDA)", zorder=3,
)

offsets = {
    "A0": (0.15, 0.0012),
    "A1": (0.15, 0.0010),
    "A2": (0.15, 0.0010),
    "A3": (-0.55, -0.0018),
    "A4": (0.15, 0.0006),
    "VDA": (0.15, 0.0008),
}
for _, r in mean_df.iterrows():
    dx, dy = offsets[str(r["method"])]
    ax1.annotate(
        str(r["method"]), (r["fps"], r["flow_mae"]),
        xytext=(r["fps"] + dx, r["flow_mae"] + dy),
        fontsize=11, fontweight="bold",
    )

ax1.set_xlabel("Estimated serial FPS (higher is better)", fontsize=11)
ax1.set_ylabel("Flow-aligned temporal MAE (lower is better)", fontsize=11)
ax1.set_title("(a) Temporal accuracy vs. speed", fontsize=12)
ax1.set_xlim(4.0, 18.5)
ax1.set_ylim(0.024, 0.067)
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)

# memory
y = range(len(mean_df))
h = 0.36

bars_inf = ax2.barh(
    [i + h / 2 for i in y], mean_df["infer_peak"], height=h,
    color="steelblue", edgecolor="k", linewidth=0.6, label="model inference peak",
)
bars_post = ax2.barh(
    [i - h / 2 for i in y], mean_df["post_peak"], height=h,
    color="seagreen", edgecolor="k", linewidth=0.6, label="fusion / post peak",
)

ax2.set_xscale("log")
ax2.set_xlim(0.7, 25000)
ax2.set_yticks(list(y))
ax2.set_yticklabels(mean_df["method"].astype(str), fontsize=11)
ax2.set_xlabel("Peak GPU memory (MiB, log scale)", fontsize=11)
ax2.set_title("(b) GPU memory by stage", fontsize=12)
ax2.grid(True, axis="x", linestyle="--", alpha=0.6)
ax2.xaxis.set_major_formatter(ScalarFormatter())

for i, r in mean_df.iterrows():
    ax2.text(r["infer_peak"] * 1.12, i + h / 2, f'{r["infer_peak"]:.1f} MiB',
             va="center", fontsize=9)
    if r["post_peak"] > 0:
        ax2.text(r["post_peak"] * 1.12, i - h / 2, f'{r["post_peak"]:.1f} MiB',
                 va="center", fontsize=9)
    else:
        ax2.text(0.78, i - h / 2, "no fusion stage (0 MiB)",
                 va="center", fontsize=8.5, color="gray", style="italic")

ax2.legend(loc="lower right", fontsize=9, framealpha=0.9)

fig.suptitle(
    "Efficiency vs. Temporal Accuracy Trade-off (memory reported per stage)",
    fontsize=13,
)
fig.tight_layout()
fig.savefig(OUT_PATH, dpi=300)
print(f"Saved: {OUT_PATH}")