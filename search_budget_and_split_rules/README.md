# 双通道 OPNs-CART 搜索预算与分裂评分

当前分组协议通过 [`classification_benchmark/run.py`](../classification_benchmark/run.py) 的 `--preset budget` 运行。固定超参和分别选参两组归档均使用 24 个数据集、32 个 worker，各完成 **2,520/2,520** 项外层任务。 [主项目说明](../README.md)

| 归档 | 协议 | 表和图 |
|---|---|---|
| `search_budget_fixed_w32` | 固定最大深度 5、最小叶支持 5 | [预算表](../classification_benchmark/outputs/search_budget_fixed_w32/results/BUDGET_TRADEOFF.csv) · [性能配对](../classification_benchmark/outputs/search_budget_fixed_w32/results/METRIC_CONTRASTS.csv) · [结果图](../classification_benchmark/outputs/search_budget_fixed_w32/results/POOL_COVERAGE_AND_NODE_COST.png) |
| `search_budget_retuned_w32` | 各设置独立按内层 Macro-F1 选参 | [预算表](../classification_benchmark/outputs/search_budget_retuned_w32/results/BUDGET_TRADEOFF.csv) · [性能配对](../classification_benchmark/outputs/search_budget_retuned_w32/results/METRIC_CONTRASTS.csv) · [结果图](../classification_benchmark/outputs/search_budget_retuned_w32/results/POOL_COVERAGE_AND_NODE_COST.png) |

- **配对池覆盖。** `pool_half` 和 `pool_all` 改变池大小，保留节点轴向与配对槽位。图的横轴是池中配对数，表中另给实际扫描位置。预算表提供全部 24 集的配对统计，以及池实际改变的子集统计，其中 `pool_half` 为 23 集，`pool_all` 为 17 集。
- **节点搜索槽位。** `slots_low`、`fast_exact`、`slots_high` 在同一配对池策略下使用节点预算系数 1、2、3。图的横轴是实际扫描的阈值位置。在固定超参组中，`slots_low` 的平均阈值位置数约 **10,580**，`fast_exact` 约 **17,783**，其 Macro-F1 比 `fast_exact` 低 **1.852 个百分点**。这是本组数据上的搜索量与得分权衡。
- **候选排序。** `rank_p`、`rank_q` 分别只用 P、Q 通道增益为候选排序，同时保留双通道合法性筛选、正平均增益过滤、双路路由和等权融合。独立单通道训练见 [结构消融](../structure_ablation/README.md)。

预算表的分数差为参考方法减对照方法，单位为百分点。成本百分差是参考成本减对照成本后除以对照成本，参考方法为 `fast_exact`。表中的 CPU 秒数衡量最终拟合，配对数和阈值位置数分别衡量候选覆盖和实际搜索量。预算表的 Wilcoxon p 值为原始值，校正值见对应的性能配对表。

进入主项目的 `classification_benchmark` 目录后，可用以下命令查看两项归档。如需重跑，分别使用对应 profile 和新的运行 ID。

```bash
.venv/bin/python -B run.py status --run-id search_budget_fixed_w32
.venv/bin/python -B run.py status --run-id search_budget_retuned_w32
.venv/bin/python -B run.py run --preset budget --profile fixed --workers 32 --run-id search_budget_fixed_rerun
.venv/bin/python -B run.py run --preset budget --profile retuned --workers 32 --run-id search_budget_retuned_rerun
```

重新生成预算图需要 Matplotlib，可使用项目根目录 `environment` 中的离线 wheel。现有归档内已包含两种 profile 的结果图。旧逐行划分协议的入口和报表口径见 [历史 README](README_CN.md)。
