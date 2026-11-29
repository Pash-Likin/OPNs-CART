# 双通道 OPNs-CART 结构消融

当前分组协议通过 [`classification_benchmark/run.py`](../classification_benchmark/run.py) 的 `--preset structure` 运行。归档 `structure_w32` 使用 24 个数据集和 32 个 worker，六种训练设置各完成 360 个外层折，共 **2,160/2,160** 项。每种设置独立用内层 Macro-F1 选参，并在冻结的重复外层划分上评估。 [运行协议](../classification_benchmark/outputs/structure_w32/PROTOCOL.json) · [主项目说明](../README.md)

| 设置 | 检验的变化 |
|---|---|
| `fast_exact` | 轴向与有预算的配对候选、双阈值、联合增益及叶概率等权平均。 |
| `axis_only` | 只保留轴向候选并沿用节点子采样，同一个轴向投影只扫描一次。 |
| `shared_threshold` | P/Q 共用一个数值阈值，分别验证两路最小叶支持。在两路断点的并集上计数。 |
| `expanded_real_cart` | 将负和与差展开为可独立获选的实值方向，训练单路径树。 |
| `p_only`、`q_only` | 分别独立训练只使用 P 或 Q 路的单路径模型。 |

`decode_p`、`decode_q` 在已训练的联合树上仅读取一路叶概率。它们使用同一模型检查解码效果，单通道训练效果由 `p_only`、`q_only` 给出。 [解码汇总](../classification_benchmark/outputs/structure_w32/results/DECODE_MODEL_SUMMARY.csv)

`fast_exact` 相对 `expanded_real_cart`、`p_only`、`q_only` 的 Accuracy 分别高 **1.210、1.252、1.335 个百分点**，结构实验内 Holm 校正后的 p 分别为 **0.0280、0.0144、0.0144**。五项训练消融的 Macro-F1 差均未达显著。 [模型汇总](../classification_benchmark/outputs/structure_w32/results/MODEL_SUMMARY.csv) · [配对检验](../classification_benchmark/outputs/structure_w32/results/METRIC_CONTRASTS.csv)

逐折和逐数据集报表记录扫描量、树复杂度、一路支持不足而停止及单路零增益的次数。配对机会表给出每对入池、被节点采样及实际选用的外层折数。解释特征对复现时可同时查看入池和抽样覆盖。共享阈值的断点并集与双阈值的通道断点分别标注。 [逐折结果](../classification_benchmark/outputs/structure_w32/results/FOLD_RESULTS.csv) · [配对机会](../classification_benchmark/outputs/structure_w32/results/PAIR_OPPORTUNITIES.csv)

在主项目的 `classification_benchmark` 目录可查看归档状态。后续如需重跑，使用同一入口和新的运行 ID。

```bash
.venv/bin/python -B run.py status --run-id structure_w32
.venv/bin/python -B run.py run --preset structure --profile retuned --workers 32 --run-id structure_rerun
```

本目录中保留的历史逐行划分实验及其原始命令见 [历史 README](README_CN.md)。
