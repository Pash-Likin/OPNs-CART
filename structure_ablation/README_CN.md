# OPNs-CART 24 个数据集结构消融

修订协议使用 [项目主运行器](../README.md)，运行参数为 `--preset structure`。本目录说明的是历史协议，便于回读已有归档。

本包包含论文所选的 24 个数据集、v4 原外层划分、原最优参数与种子、完整模型的归档预测，以及运行消融的 Python 源码。对应结果归档为 `historical100_six_retuned_v4_odt_fixed_results.tar.gz`。发布包内已有本次需要的数据和结果切片。

## Linux 运行

使用 Python 3.11–3.13。若当前 Conda 环境生效，`python` 应指向用于创建虚拟环境的解释器。CPU 进程数通过 `--workers` 设置，每个进程使用单线程数值计算。

```bash
tar -xzf opns_cart_ablation24_fast_exact_20261118.tar.gz
cd opns_cart_ablation24_fast_exact_20261118
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B run.py verify
.venv/bin/python -B run.py run --profile smoke --run-id smoke24 --workers 2 --refit-reference
.venv/bin/python -B run.py run --run-id ablation24 --workers 8
```

在另一个终端查看状态。

```bash
.venv/bin/python -B run.py status --run-id ablation24
```

长时间运行可以从同一目录启动后台任务。中断后，用同一条 `run` 命令恢复，已完成折会自动跳过。失败折保留 `outputs/ablation24/folds/<dataset>/<outer>.error.json`，再次运行会重试。

```bash
nohup .venv/bin/python -B run.py run --run-id ablation24 --workers 8 > ablation24.log 2>&1 &
tail -f ablation24.log
```

全部完成后打包结果。

```bash
tar -czf ablation24_results.tar.gz -C outputs ablation24
gzip -t ablation24_results.tar.gz
```

## 消融设计

24 个数据集分别使用 v4 的五次重复三折外层划分。每个消融复用完整模型在该折已经选出的超参数与同一个模型种子。三项训练消融共拟合 1,080 次，没有新增内层选参。统计以每次重复合并的外层预测计算 ACC、Macro-F1 和 Weighted-F1，再平均重复和数据集。

| 行 | 训练与预测设置 |
|---|---|
| `fast_exact` | 完整 OPNs-CART，保留轴向候选、受限配对池、各通道阈值和等权融合。默认读回 360 份 v4 完整模型预测。 |
| `axis_only` | 从候选库去掉特征对。当前实现对相同的两个轴向通道只做一次精确 Gini 阈值扫描，两路路由等价于单条轴向路径。轴向候选数不足时实际节点预算受输入列数限制。归档计数和计时来自修复前的重复扫描。 |
| `shared_threshold` | 保留配对候选、节点抽样和双通道联合评分，每个节点在 P/Q 通道合并后的有序断点间搜索同一个合法阈值。两侧支持约束分别在两通道实施。 |
| `expanded_real_cart` | 将同一候选池中的每个配对展开为负和、差两个实值方向。在节点按同样规则抽取原始候选组，每组配对提供两个可独立获胜的方向。沿一条路径完成普通 Gini 划分和预测，阈值扫描复用 `fast_exact`。 |
| `decode_p` | 从完整树的归档预测中读取 P 通道概率，取概率最大类别。 |
| `decode_q` | 从完整树的归档预测中读取 Q 通道概率，取概率最大类别。 |

用 `--refit-reference` 可在新运行中额外重新拟合完整模型，程序会逐折校验类别预测和双通道概率。此时将额外做 360 次拟合。默认运行的完整模型耗时来自 v4，新训练控制项耗时来自本次机器，分别记录于 `fit_source`。若研究目标包含本轮同环境计时，在独立 run ID 下执行 `--refit-reference --workers 1`。共享阈值的候选断点和双阈值的通道断点是不同统计口径。

## 结果文件

- `MODEL_SUMMARY.csv` 给出六种设置的任务等权平均指标。分类度量用百分数。
- `DATASET_RESULTS.csv` 给出各数据集的三项指标、五次重复的标准差、树深、叶数和训练开销。
- `PAIRED_COMPARISONS.csv` 给出完整模型减各消融的平均差（百分点）以及任务级胜、平、负。
- `REPEAT_OOF_RESULTS.csv` 和 `FOLD_RESULTS.csv` 保存分重复、分折结果。
- `PAIR_COUNTS.csv` 统计每个特征对进入候选池、被节点抽中、实际作为分裂和出现在根节点的频次。`PAIR_OVERVIEW.csv` 汇总实际配对分裂占比。
- `pair_networks/*.svg` 按外层折上实际选中的频率绘制最多十条边。同一对出现于越多外层训练模型，边越粗。节点标签是原始数据的 1 基列号，以 `kept_feature_indices` 回溯。

特征扩展对照和配对网络分别参考 Tang 等论文第 4.4、4.5 节的实验思路。这里用分类树实际选择的节点候选构图。边表示模型使用关系。论文数据集曾依据外层历史结果筛选，配对统计和性能对照作描述性解释。

[Tang 等，Pattern Recognition](https://doi.org/10.1016/j.patcog.2026.114236)

## 来源与完整性

`inputs/bindings.json` 记录 v4 协议哈希、数据和划分哈希、各折参数和预测哈希。归档模型、预测与外层索引在打包前逐折核对。`vendor` 的核心树、分裂、预处理等模块逐文件对照 v4 清单。`v4_source.py` 在恢复归档 `variants.py` 并匹配其哈希后加入可替换的候选库和阈值搜索入口。默认 `fast_exact` 的候选、分裂和预测规则沿用 v4。安装依赖仅需 NumPy。
