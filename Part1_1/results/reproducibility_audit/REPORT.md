# 两次运行的可重复性核验

**归档说明：**下文记录的是清理重复文件之前完成的核验。核验后本地只保留 `outputs/baseline/`；`baseline_rerun`、`smoke`、`smoke_rerun` 及旧 `outputs.zip` 已不在当前目录。JSON 中的路径是历史路径，无法直接对已删除的目录重新执行末尾比较命令。新运行仍可按 `Part1_1/README.md` 重新生成。

结论：保存的两次运行具有相同的预测与评估结果。差异仅为输出目录、运行记录时间和实际耗时。本次检查没有覆盖或重写原有实验输出。

## 对比范围

- 完整实验：`outputs/baseline` 与 `outputs/baseline_rerun`，15个场景、BM/SGBM两种方法。
- 单场景实验：`outputs/smoke` 与 `outputs/smoke_rerun`。
- 完整实验 manifest 记录时间（北京时间）：2026-11-05 18:10:19 与 2026-11-06 13:52:40。
- Python、OpenCV、NumPy、Matplotlib版本以及算法参数、线程数、输入路径、场景列表完全一致。

## 文件与数组比较

| 检查项 | 结果 |
|---|---|
| 完整实验文件 | 每次343个，无缺失；340个SHA256一致 |
| 完整实验原始结果 | 30个NPZ、270个数组、85,448,430个元素全部一致；NaN位置一致 |
| 指标 | 每场景120行、共同有效区域120行、汇总8行全部一致 |
| 敏感性实验 | 两个CSV分别148行，全部一致 |
| PFM、PNG、PLY | 对应文件内容全部一致 |
| 单场景实验 | 每次35个文件，32个SHA256一致；18个数组全部一致 |

两组实验中不同的文件都只有三项：

1. `run_manifest.json`：只有 `arguments.output` 与 `created_utc` 不同。
2. `timings.csv`：实测耗时/FPS变化。
3. `REPORT.md`：只有记录流程耗时的一行不同，所有结果表内容相同。

完整实验中，REPORT记录的流程耗时为49.8秒和42.2秒。BM逐场景pipeline耗时的平均值为46.7481毫秒和38.9506毫秒；SGBM为132.5643毫秒和113.0328毫秒。这些变化不涉及预测结果，符合实际运行计时受机器状态影响的特点。

## 本次重新计算验证

此次核验还直接读取原始图像与标定，重新调用当前OpenCV匹配流程，在内存中生成全部30组预测，再与用户复跑结果比较：

- 270个数组完全一致。
- 从新预测重新计算120行视差、深度和边界指标，与已保存CSV数值完全一致。
- 6项单元测试通过。
- 75个必要输入文件与原下载ZIP中的对应内容逐一一致。
- 两个数据ZIP的SHA256与原下载manifest记录一致。这是本地溯源一致性核对，不是对官方独立签名的验证。
- `outputs.zip`中的756个文件与本地对应文件内容全部一致。

## 证据与解释边界

- `baseline_comparison.json`：完整实验逐项比较结果。
- `smoke_comparison.json`：单场景逐项比较结果。
- `fresh_validation.json`：重新计算、指标核验、数据档案及ZIP核验记录。
- `scripts/compare_runs.py`：可以重新执行的目录/文件/数组比较工具。

结论适用于当前数据、代码、参数和运行环境；不能据此保证更换OpenCV版本或算法参数仍逐位一致。可重复性也不等于算法每个像素都正确。当前仍是本地Q分辨率评估，未用官方全分辨率SDK独立复核全部指标。

敏感性图中的理论曲线由公式计算，Gaussian噪声由固定seed=42生成，是受控模拟实验；真实BM/SGBM预测和测量误差由下载图像与真值计算。说明文字由人工编写，实验数值和图像来自程序输出。

在project目录执行：

```powershell
.\.venv\Scripts\python.exe scripts/compare_runs.py outputs/baseline outputs/baseline_rerun
.\.venv\Scripts\python.exe scripts/compare_runs.py outputs/smoke outputs/smoke_rerun
```
