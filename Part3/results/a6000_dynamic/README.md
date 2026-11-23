# Part 3: Flow-Guided Fusion for Temporally Consistent Depth

This repository contains the code and results for **Part 3 (Exploration)** of the Monocular Metric Depth project. 

We investigate a training-free, causal flow-guided fusion method to reduce temporal flicker in frame-wise Depth Anything V2 (DA2) predictions. We compare our proposed fusion variants against a strong video foundation model, Video Depth Anything (VDA).

## Key Results

We evaluate on two dynamic clips (`bmx-trees` and `tennis`). Our ablation study demonstrates a clear efficiency-accuracy trade-off:

![Trade-off Plot](results/tradeoff_plot.png)
*(Bubble size represents GPU memory usage. A2 offers the best balance of temporal accuracy and computational cost.)*

### Quantitative Metrics
| Method | Temporal MAE ¡ý | Frame Median CV ¡ý | Estimated FPS ¡ü | Peak GPU Memory (MiB) ¡ý |
| :--- | :---: | :---: | :---: | :---: |
| **A0 (Baseline DA2)** | 0.0580 | 0.1127 | **15.6** | **~292** |
| **A1 (Direct Avg)** | 0.0405 | 0.0939 | 15.5 | ~292 |
| **A2 (Flow-Warped)** | 0.0340 | 0.1031 | 9.9 | ~292 |
| **A3 (+ FB Check)** | 0.0353 | 0.1047 | 7.5 | ~292 |
| **A4 (+ Photo Conf)** | 0.0385 | 0.1061 | 7.0 | ~292 |
| **VDA (Video Model)** | **0.0283** | **0.0419** | 5.0 | 3056 |

- **A2 outperforms others in cost-efficiency**, reducing temporal error by 41.3% over A0 with zero additional model weights.
- **A3/A4 suffer from over-rejection** in fast dynamic scenes, reverting predictions closer to the noisy baseline.

### Qualitative Results & Failure Cases
*   **Edge Blurring:** Flow fusion (A4) significantly blurs thin structures (e.g., a tennis racket) compared to VDA.
*   **Disocclusions:** Newly revealed surfaces behind moving objects fail the forward-backward consistency check, leaving isolated noisy pixels.

*(See the `results/` folder for detailed crops and comparison images.)*

## Environment Setup

This project requires both **GPU** (for the core fusion pipeline) and **CPU** (for visualizations and demos).

```bash
# Core dependencies
pip install torch torchvision numpy opencv-python

# For point cloud generation
pip install open3d

# For data analysis and plots
pip install pandas matplotlib
