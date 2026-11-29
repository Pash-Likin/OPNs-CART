# OPNs-CART 配对预算与联合分裂实验

修订协议使用 [项目主运行器](../README.md)，运行参数为 `--preset budget`。本目录说明的是历史协议，便于回读已有归档。

包内包含论文所选的 24 个数据集、原始 v4 外层划分、每折选定的参数与种子、完整模型的归档预测和运行代码。采用 `fast_exact` 的缓存投影、向量化精确阈值扫描和原阈值并列处理。常规运行共 360 个外层折，每折 7 个设置，共 2,520 次拟合。

## Linux 运行

用 Python 3.11–3.13 创建环境。全部程序在 CPU 上运行，每个 worker 的数值计算使用单线程。

```bash
tar -xzf opns_cart_budget_split24_20261118.tar.gz
cd opns_cart_budget_split24_20261118
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B run_budget.py verify
.venv/bin/python -B run_budget.py run --profile smoke --run-id smoke --workers 1
.venv/bin/python -B run_budget.py run --run-id budget24 --workers 1
```

论文计时建议使用 1 个 worker。只看准确率和搜索计数时可提高并行度，使用新的 run ID 记录。中断后重复原命令，程序跳过已保存的折，失败折会重试。具体异常保存在 `outputs/<run-id>/folds/<数据集>/<外层折>.error.json`。

```bash
.venv/bin/python -B run_budget.py status --run-id budget24
tar -czf budget24_results.tar.gz -C outputs budget24
gzip -t budget24_results.tar.gz
```

## 实验设置

完整模型和对照使用同一个外层训练集、测试集、原选定的最大深度、最小叶支持和模型种子。所有设置在本轮重新拟合。完整 `fast_exact` 的类别预测和双通道概率逐折与 v4 归档核对。每轮先合并三个外层折的预测计算指标，再平均五轮和 24 个数据集。任务已按历史成绩筛选，比较作描述性解释。

| 设置 | 变化 |
|---|---|
| `fast_exact` | v4 配对池、节点候选预算 c=2、联合评分。 |
| `pool_half` | 在 v4 配对池内无放回抽子集。目标为一半，池过小时补足到足以维持原轴向与配对配额。 |
| `pool_all` | 全部无序特征对入池，节点仍用与 v4 相同的轴向和配对配额。 |
| `slots_low`、`slots_high` | 固定 v4 配对池与配额比例 rho=0.5，改变节点预算系数 c 为 1、3。 |
| `rank_p`、`rank_q` | 固定 v4 配对预算、配额与原采样规则，仅将候选排名分别改用 P 或 Q 通道的最优 Gini 下降。 |

配对池的候选范围依次为较小池、v4、全部特征对。改变池大小时，每个搜索节点的轴向和配对配额逐项核验。小特征数据集上池容量或配额可能重合，预算表会记录实际发生预算变化的任务数。

### 联合分裂规则

对 (j<k) 的一对标准化特征，P 路采用负和，Q 路采用差。每个候选在两路分别搜索最优阈值并计算各路根权重归一化后的 Gini 下降。两个通道都存在合法切点且平均增益为正时，该候选参与排序。完整方法以两路平均增益排序，共享一个胜出候选和一棵物理树，两路各用各自阈值路由并在叶端平均概率。

`rank_p` 和 `rank_q` 保留双阈值、合法性检查、共享拓扑和等权概率融合。它们检验候选排序使用联合增益的作用。排序变化后生成的树和后续节点可以不同。这个实验也适合说明与 Zhong 等基于 OPNs 全序分裂的区别。

[Zhong 等，OPNs-ID3 和 OPNs-C4.5](https://doi.org/10.1007/978-981-92-3394-6_8)

## 结果与论文解释

- `BUDGET_CURVES.pdf/png` 以实际扫描的阈值位置数为横轴，分别展示配对池和节点预算的 ACC、Macro-F1 曲线。
- `BUDGET_TIME.pdf/png` 以每折拟合的进程 CPU 时间为横轴，展示对应的性能曲线。
- `BUDGET_TRADEOFF.csv` 记录省下的节点候选、配对候选、阈值扫描和计时百分比，以及 ACC、Macro-F1、Weighted-F1 的差值和保留率。
- `SPLIT_RULE_COMPARISON.csv` 记录联合评分相对于 P 优先、Q 优先的平均百分点差及逐数据集胜平负。
- `RULE_AND_BUDGET_CN.md` 根据本次结果生成中文说明，包含分裂规则、预算相对更大设置的开销和性能。
- `FOLD_RESULTS.csv`、`REPEAT_OOF_RESULTS.csv`、`DATASET_RESULTS.csv` 和 `METHOD_SUMMARY.csv` 保存细粒度结果及汇总。

开销减少率为 100 × (1 − 当前开销 ÷ 对照开销)。性能保留率为 100 × 当前平均分 ÷ 对照平均分，同时报告百分点差。拟合计时包含折内预处理、候选池构建和训练，预测在计时之外。阈值位置数按 v4 扫描器记录相邻不同值的切点，包含之后因最小叶支持被过滤的位置。全部特征对入池时，节点依旧抽样，因此该组中的全池是候选覆盖范围。各组的实际搜索量随树结构改变。
