# Part 3: Flow-Guided Fusion for Temporally Consistent Depth

This repository contains the code and results for **Part 3 (Exploration)** of the Monocular Metric Depth project. 

We investigate a **training-free, causal flow-guided fusion method** (Direction A) to reduce temporal flicker and scale drift in frame-wise Depth Anything V2 (DA2) predictions. We perform a controlled ablation to analyze the trade-off between temporal consistency and boundary sharpness, comparing our lightweight fusion against a heavy video foundation model, Video Depth Anything (VDA).

## Key Quantitative Results

We evaluate on two dynamic clips (`bmx-trees` and `tennis`). Our ablation study demonstrates a clear efficiency-accuracy trade-off.

### 1. Temporal Consistency vs. Method Evolution
![Ablation Metrics](ablation_metrics.png)
*Left: Flow-aligned temporal MAE. Right: Frame-median coefficient of variation (scale drift).*

*   **A1 (Direct Average)** efficiently reduces Temporal MAE from 0.058 to 0.040 but introduces ghosting artifacts and slight scale drift.
*   **A2 (Flow-Warped Fusion)** achieves the best temporal accuracy among fusion variants, reducing the MAE by **41.3%** relative to A0, proving the necessity of motion compensation.
*   **A3/A4 (Over-Rejection)** inadvertently increase the MAE to 0.035 and 0.038. The strict forward-backward (FB) consistency checks and photometric masks wrongly reject valid historical pixels during rapid motion, causing the fused depth to revert closer to the noisy A0 baseline.

### 2. Efficiency vs. Accuracy Trade-off
![Trade-off Plot](tradeoff_plot.png)
*(Bubble size represents peak GPU memory usage. A2 sits on the Pareto front for lightweight methods.)*

*   **A2 offers the best cost-efficiency:** It adds zero checkpoint weights and only ~6.5 MiB of GPU memory, while maintaining a post-processing speed of ~10 FPS.
*   **VDA (Video Model):** Achieves the best consistency (MAE 0.0283) but demands a massive **3056 MiB** of GPU memory and drops to ~5 FPS.

## Qualitative Results & Failure Case Analysis

*(See `results/` folder for detailed crops.)*

Despite numerical improvements in temporal consistency, the flow-guided fusion introduces specific structural degradation:
*   **Edge Blurring on Thin Structures:** Flow fusion tends to average out fine details. For instance, in the `tennis` clip, the thin racket handle and the player's arm are severely blurred in A4 compared to the sharp boundaries preserved by VDA.
*   **Disocclusions & Fast Motion:** In the `bmx-trees` clip, newly exposed surfaces behind moving objects fail the FB consistency check (A3), leaving isolated noisy pixels. Farnebäck optical flow also struggles with rapid limb movements, causing incorrect historical warping.
*   **Textureless/Illumination Issues:** The photometric confidence (A4) is unreliable on the graffiti wall where grayscale residuals are not indicative of geometric misalignment.

## Environment Setup

This project requires both **GPU** (for the core fusion pipeline) and **CPU** (for visualizations and application demos).

```bash
# Core dependencies (GPU)
pip install torch torchvision numpy opencv-python

# For data analysis, plots, and Demos (CPU)
pip install pandas matplotlib open3d
