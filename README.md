# 双通道 OPNs-CART 的分类性能、结构消融与搜索预算

本项目在 24 个按历史结果筛选的分类任务上评估双通道 OPNs-CART（`fast_exact`），包括分类对照、结构消融、搜索预算和容量敏感性实验。CART-ELC 在每个节点最多无放回抽取 2,048 个候选斜平面，每个候选用该节点的全部训练样本评分。

## 实验结果

| 实验 | 实验标识 | 外层任务完成数 | 结果入口 |
|---|---|---:|---|
| 主分类对照 | `classification` 汇总 | 2,160/2,160 | [六方法分类报表](results_summary/MODEL_SUMMARY.csv) |
| 结构消融 | `structure_w32` | 2,160/2,160 | [结构消融说明](structure_ablation/README.md) |
| 搜索预算与分裂评分，固定超参 | `search_budget_fixed_w32` | 2,520/2,520 | [固定超参报表](classification_benchmark/outputs/search_budget_fixed_w32/results/BUDGET_TRADEOFF.csv) |
| 搜索预算与分裂评分，分别选参 | `search_budget_retuned_w32` | 2,520/2,520 | [分别选参报表](classification_benchmark/outputs/search_budget_retuned_w32/results/BUDGET_TRADEOFF.csv) |
| 容量敏感性 | `capacity_w32` | 1,440/1,440 | [容量对照报表](classification_benchmark/outputs/capacity_w32/results/MODEL_SUMMARY.csv) |

论文所用实验共完成 **10,800/10,800** 项外层任务，归档运行均使用 32 个 worker。这个数字按当前主表和四项对照计数。主分类的 2,160 折汇总自两轮 Linux 运行。 [实验状态](results_summary/EXPERIMENT_STATUS.csv) · [数据来源](results_summary/PROVENANCE.json)

### CART-ELC 的两轮服务器运行

| 归档运行 | ELC 搜索方式 | ELC 完成覆盖 |
|---|---|---|
| `classification_w32` | `cart_elc`，穷举两变量候选斜平面 | 243/360 折，15/24 集完整 |
| `elc_budgeted_24_w32` | `cart_elc_budgeted`，每节点最多评估 2,048 个候选 | 360/360 折，24/24 集完整 |

穷举 ELC 有 108 折无有效内层配置、9 折在最终拟合阶段超时。内层共记录 694 次超时，同配置前一折失败后跳过了 663 次后续拟合。有限候选 ELC 的 360 折全部完成，内层无超时。在候选总数不超过 2,048 时评估全部候选。超过上限时，从样本对与特征对的组合中均匀无放回抽样，用节点内全部训练样本打分并检查最小叶支持。 [穷举逐折记录](classification_benchmark/outputs/classification_w32/results/FOLD_RESULTS.csv) · [有限候选逐折记录](classification_benchmark/outputs/elc_budgeted_24_w32/results/FOLD_RESULTS.csv)

当前六方法主表的 `cart_elc` 行取自第二轮的 `cart_elc_budgeted`，其余五种方法取自第一轮。两轮 `fast_exact` 的 360 折测试索引、真值和预测标签一致。与 ELC 的 CPU 时间比使用第二轮的同次运行配对。保留两个 ELC 入口的旧服务器包用 `--preset study_budgeted_elc` 运行有限候选六方法。当前本地代码将有限候选 ELC 统一为 `cart_elc`，运行六方法使用 `--preset study`。 [首轮协议](classification_benchmark/outputs/classification_w32/PROTOCOL.json) · [补跑协议](classification_benchmark/outputs/elc_budgeted_24_w32/PROTOCOL.json)

## 当前结果

- **主分类。** `fast_exact` 的任务等权均值为 **77.063% Accuracy、65.285% Macro-F1、75.847% Weighted-F1**。对五个基线的 Accuracy 与 Macro-F1 共 10 项双侧 Wilcoxon（Pratt）检验统一做 Holm 校正。Accuracy 对 Shape2CART（+3.170 个百分点，校正后 p=0.000105）和有限候选 CART-ELC（+2.000 个百分点，校正后 p=0.002503）达到 0.05 显著性水平。五项 Macro-F1 对比均未达到该水平。 [六方法主表](results_summary/MODEL_SUMMARY.csv) · [配对检验](results_summary/METRIC_CONTRASTS.csv)
- **结构与预算。** 独立单通道训练和联合树单路解码分别报告。预算实验分别改变特征对池覆盖范围和节点搜索槽位，`fixed` 与 `retuned` 各有独立结果。 [结构消融说明](structure_ablation/README.md) · [搜索预算说明](search_budget_and_split_rules/README.md)
- **容量。** 对照包括常规 CART-Gini、深度网格为 6/10/16 的单树、深度网格为 3/5/8 的两棵等权概率平均 CART。两棵树各自对同一训练折有放回抽样，共享训练折预处理。`fast_exact` 相对后两者的 Accuracy 差为 +1.532、+1.040 个百分点，容量实验内 Holm 校正后 p 分别为 0.00948、0.01752，两项 Macro-F1 差均未达显著。报告同时记录树深、节点、叶数和测试折观察到的叶节点组合数。 [容量配对检验](classification_benchmark/outputs/capacity_w32/results/METRIC_CONTRASTS.csv) · [逐数据集结果](classification_benchmark/outputs/capacity_w32/results/DATASET_RESULTS.csv)

## 归档协议与读表口径

- **划分与评价。** 使用 [`paper24_grouped`](classification_benchmark/cohorts/paper24_grouped/COHORT.json)。原始组 ID 在 24 个任务中均逐行唯一，13 个任务按完全相同的输入向量合并分组。采用五次重复三折外层评估，内层两折。内层按两折 Macro-F1 的均值选参。外层在每次重复合并三折 OOF 预测后计算 Accuracy、Macro-F1 和 Weighted-F1，再跨重复和任务取均值。主表和配对表的分数差为参考方法减对照方法，单位为百分点。
- **基线网格。** `fast_exact`、CART-Gini、Shape2CART、ODT 和 CART-ELC 的最大深度网格为 3/5/8，最小叶支持为 3/5。Shape2CART 使用浮点配对比例 1.0、内树深度 3、最多 8 叶、k=2，关闭 TAO。CART-ELC 使用两变量斜分割。内层折失败后停止该配置，后续折计为未尝试，其他配置各自评估。ODT 固定 PPR、`numProj=3` 和 `lambda="log"`，R 后端将深度按 1 基传入并按 0 基导出。ODRF 的严格子节点支持条件使 `MinLeaf=2/4` 对应有效支持 3/5。CART-CCP 用六档剪枝强度、无最大深度上限和最小叶支持 1。 [基线菜单](classification_benchmark/protocol/BASELINE_MENUS.json)
- **计时。** 归档在每个 worker 内将数值计算限制为单线程，内层与最终拟合的墙钟上限分别为 600 和 3,600 秒。当前合并主表使用最终拟合 CPU 秒数，范围涵盖训练折预处理与模型拟合。时间比是在提供该对照的同一次运行内，逐数据集计算「对照方法 CPU 秒数 ÷ `fast_exact` CPU 秒数」后取中位数。大于 1 表示对照耗时更多。逐数据集表保留标明 32 worker 的墙钟列。[逐数据集表](results_summary/DATASET_RESULTS.csv) · [逐数据集配对](results_summary/PAIRED_COMPARISONS.csv) · [各运行汇总](results_summary/ALL_MODEL_SUMMARIES.csv)
- **解释范围。** 24 个任务属于历史筛选的开发队列，配对结果为探索性证据。冻结输入是数值矩阵，整数列的类别语义需核对原始数据字典。独立确认队列、ODT 惩罚项重调及单 worker 计时留待评审意见后决定。

## 查看归档与复跑

### 从全新克隆复现实验

使用 Linux x86_64、Bash 和 Python 3.13（归档使用 3.13.5）。Git 仓库提供源码、24 个数据集、冻结划分、实验协议和主要报表。首次运行自动下载并校验三份固定依赖包，随后从仓库中的源码快照恢复穷举和有限候选两轮实际使用的代码。每个快照按对应服务器 `PROTOCOL.json` 的清单哈希验证。 [复现依赖 Release](https://github.com/Pash-Likin/OPNs-CART/releases/tag/reproducibility-2026-12-04)

```bash
git clone https://github.com/Pash-Likin/OPNs-CART.git
cd OPNs-CART

# 在 Appendicitis 上检查两版原生后端及端到端拟合
bash reproduction/run.sh smoke

# 运行主分类、有限候选补跑、结构、固定和重调预算、容量
bash reproduction/run.sh all
```

完整运行生成的原始逐折结果位于 `.reproduction/exhaustive/outputs/` 和 `.reproduction/budgeted/outputs/`，合并的六方法主表和十项联合 Holm 检验位于 `.reproduction/main_results/`。可传入一个归档运行 ID 单独执行对应实验，例如 `bash reproduction/run.sh structure_w32`。已建立的同一运行可用原命令续跑。默认 32 个 worker，可用 `OPNS_WORKERS=4` 调整，续跑时保持初次运行的 worker 数。若 Python 解释器路径不同，可用 `OPNS_PYTHON=/path/to/python3.13` 指定。

穷举 ELC 受每次内层拟合 600 秒、最终拟合 3,600 秒的墙钟限制，完成覆盖和耗时可能随主机负载变化。`all` 会保留穷举轮的失败记录并继续运行其他实验。分类主表使用同一批冻结划分上的有限候选 ELC；源码和划分有哈希校验，硬件上限引起的覆盖或耗时差异需按新运行报告。

已提前下载 Release 的三个依赖包时，可执行 `python3.13 -B reproduction/prepare.py --assets /path/to/assets` 离线准备。随后运行同样的 `bash reproduction/run.sh smoke` 或 `all`。GitHub 发布内容包含训练所需的输入，归档中数十万份历史模型、预测和逐次拟合文件由复跑生成。

### 已有本地完整项目

已有归档位于 `classification_benchmark/outputs/<run-id>/`，其 `results/` 目录保存模型汇总、逐折、逐数据集、配对及逐类 OOF 指标。模型、预测、划分与失败记录保存在各自的运行目录。 [归档来源与校验](results_summary/PROVENANCE.json) · [项目收据](PROJECT_RECEIPT.json)

本地还保存了服务器的两次试跑、最后一次 ELC 启动日志、原启动脚本、ELC 源码补丁及预算图的离线安装包。论文汇总使用正式运行结果。原 `run_all.sh` 保留当时的运行 ID，当前复跑命令见下文。服务器已安装的 Python、R 和 C++ 运行环境保留在服务器压缩包内。

若需在 Linux x86_64 部署，传输完整项目及两个 `environment` 目录，再从项目根目录运行以下命令。

```bash
cd classification_benchmark
python3.13 -m venv .venv
PY="$PWD/.venv/bin/python"
"$PY" -m pip install --no-index --find-links environment/wheels/linux-64 \
  --require-hashes -r environment/requirements-linux-hashed.txt
"$PY" -B run.py doctor
"$PY" -B setup_backends.py
"$PY" -B check_backends.py
"$PY" -B test_workflow.py
```

在已有兼容的 R 环境和运行库的服务器上，可用 `"$PY" -B setup_backends.py --reuse-root "$PWD"` 重新构建 ELC。六方法主表来源见数据来源记录。查看新运行状态时使用实际运行 ID。

```bash
"$PY" -B run.py status --run-id classification_rerun
```

需要复跑时，按实验选用相应命令，使用新的运行 ID。若从同一运行的中断点继续，使用原运行 ID、原参数和 `--resume`。

```bash
"$PY" -B run.py run --preset study --profile retuned --workers 32 --run-id classification_rerun
"$PY" -B run.py run --preset structure --profile retuned --workers 32 --run-id structure_rerun
"$PY" -B run.py run --preset budget --profile fixed --workers 32 --run-id search_budget_fixed_rerun
"$PY" -B run.py run --preset budget --profile retuned --workers 32 --run-id search_budget_retuned_rerun
"$PY" -B run.py run --preset capacity --profile retuned --workers 32 --run-id capacity_rerun
```

只做 Python 工作流检查时，可用 `--preset quick` 在 Appendicitis 上跑一次外层三折。独立确认队列的导入参数见 `run.py import-cohort --help`，导入前先锁定来源、纳入标准和数据集名单。

旧逐行划分的实验说明在两处子目录的 `README_CN.md` 中。修改前的历史模型、预测和图表收录于工作区的 `opns_cart_paper24_final_20261121_修改前备份.zip`。
