"""Summarize frozen-fold outcomes and render the search-budget curves."""
from collections import defaultdict
from itertools import combinations
import json
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from budget_models import POOL_SWEEP, RANK_SWEEP, REFERENCE, SLOT_SWEEP
from reporting import percentages, write_csv
from run import INPUTS, METRICS, atomic, fold_paths, read, write_json

FIELDS = tuple(f"{metric}_percent" for metric in METRICS)
COSTS = ("fit_wall_s", "fit_cpu_s", "node_candidates", "pair_candidates",
         "threshold_positions", "attempted_nodes", "tree_nodes")
BUDGETS = ("pool_pairs", "axis_slots", "pair_slots", "c_param")


def aggregate(directory, protocol):
    folds, repeats, datasets = [], [], []
    bindings = read(INPUTS / "bindings.json")
    count = protocol["folds_per_dataset"]
    for dataset in protocol["datasets"]:
        expected_count = bindings["datasets"][dataset]["samples"]
        expected_classes = bindings["datasets"][dataset]["class_axis"]
        by_repeat = defaultdict(list)
        by_method = defaultdict(list)
        for outer in range(count):
            out, _ = fold_paths(directory, dataset, outer)
            with np.load(out, allow_pickle=False) as saved:
                record = json.loads(saved["metadata"].item())
                if (record["dataset"], record["outer"]) != (dataset, outer):
                    raise ValueError(f"Mismatched checkpoint identity: {out}")
                indices, y, classes = saved["indices"], saved["y_true"], saved["classes"]
                np.testing.assert_array_equal(classes, expected_classes)
                for method in protocol["methods"]:
                    pred = saved[method]
                    by_repeat[method, record["repeat"]].append((indices, y, pred))
                    cost = record["results"][method]
                    by_method[method].append(cost)
                    folds.append({"dataset": dataset, "outer": outer, "method": method,
                                  "repeat": record["repeat"], **cost,
                                  **percentages(y, pred, classes)})
        for method in protocol["methods"]:
            scores = []
            for repeat in range(count // 3):
                parts = by_repeat[method, repeat]
                if len(parts) != 3:
                    raise ValueError(f"Missing repeated OOF parts: {dataset}/{method}/{repeat}")
                indices, y, pred = (np.concatenate(column) for column in zip(*parts))
                np.testing.assert_array_equal(np.sort(indices), np.arange(expected_count))
                row = {"dataset": dataset, "method": method, "repeat": repeat,
                       **percentages(y, pred, np.asarray(expected_classes))}
                repeats.append(row)
                scores.append(row)
            costs = by_method[method]
            if any(len({row[field] for row in costs}) != 1 for field in BUDGETS):
                raise ValueError(f"Variable effective budget across folds: {dataset}/{method}")
            datasets.append({"dataset": dataset, "method": method, "repeats": len(scores),
                             **{field: mean(row[field] for row in scores) for field in FIELDS},
                             **{field: costs[0][field] for field in BUDGETS},
                             **{f"mean_{field}": mean(row[field] for row in costs) for field in COSTS}})
    return folds, repeats, datasets


def summarize(datasets, names, methods):
    index = {(row["dataset"], row["method"]): row for row in datasets}
    fields = (*FIELDS, *BUDGETS, *(f"mean_{field}" for field in COSTS))
    return {method: {"method": method, "n_datasets": len(names),
                     **{field: mean(index[name, method][field] for name in names) for field in fields}}
            for method in methods}


def ratio(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def comparisons(summary, datasets, names):
    rows = []
    data = {(row["dataset"], row["method"]): row for row in datasets}
    for sweep, settings, variable in (("pair_pool", POOL_SWEEP, ("pool_pairs",)),
                                      ("node_slots", SLOT_SWEEP, ("axis_slots", "pair_slots"))):
        for method, baseline in combinations(settings, 2):
            used = summary[method]
            reference = summary[baseline]
            count = sum(any(data[name, method][key] != data[name, baseline][key] for key in variable)
                        for name in names)
            row = {"sweep": sweep, "setting": method, "compared_with": baseline,
                   "n_datasets": len(names), "n_with_budget_difference": count}
            for cost in ("node_candidates", "pair_candidates", "threshold_positions",
                         "fit_wall_s", "fit_cpu_s"):
                retained = ratio(used[f"mean_{cost}"], reference[f"mean_{cost}"])
                row[f"{cost}_reduction_percent"] = 100 - retained if retained is not None else None
            for metric, field in zip(METRICS, FIELDS):
                row[f"{metric}_delta_pp"] = used[field] - reference[field]
                row[f"{metric}_retained_percent"] = ratio(used[field], reference[field])
            rows.append(row)
    return rows


def split_deltas(datasets, names):
    data = {(row["dataset"], row["method"]): row for row in datasets}
    rows = []
    for method in RANK_SWEEP[1:]:
        for metric, field in zip(METRICS, FIELDS):
            delta = [data[name, REFERENCE][field] - data[name, method][field] for name in names]
            rows.append({"control": method, "metric": metric, "n_datasets": len(delta),
                         "joint_minus_control_pp": mean(delta),
                         "wins": sum(value > 1e-10 for value in delta),
                         "ties": sum(abs(value) <= 1e-10 for value in delta),
                         "losses": sum(value < -1e-10 for value in delta)})
    return rows


def plot_budget(path, summary, x_key, x_label, subtitle):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.5), layout="constrained")
    fig.suptitle(f"OPNs-CART search budgets\n{subtitle}", fontsize=14, fontweight="bold")
    sweeps = (
        (POOL_SWEEP, ("Half pool", "v4", "All pairs"), "Pair pool · fixed node slots", "#1e6080"),
        (SLOT_SWEEP, ("c = 1", "c = 2 (v4)", "c = 3"), "Node slots · fixed pair pool", "#267863"),
    )
    for row, (settings, labels, section, color) in enumerate(sweeps):
        x = np.array([summary[method][x_key] for method in settings])
        for col, (field, label) in enumerate(zip(FIELDS, ("Accuracy", "Macro-F1"))):
            ax = axes[row, col]
            y = np.array([summary[method][field] for method in settings])
            ax.plot(x, y, color=color, linewidth=1.5, marker="o", markersize=5)
            ax.scatter(x[1], y[1], color="#c05d32", s=44, zorder=3)
            for i, note in enumerate(labels):
                toward_right = x[i] <= (x.min() + x.max()) / 2
                dx, align = (7, "left") if toward_right else (-7, "right")
                dy = -16 if i == 1 else 9
                ax.annotate(note, (x[i], y[i]), xytext=(dx, dy), textcoords="offset points",
                            ha=align, fontsize=8,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.2})
            ax.set_title(section, fontsize=10.5, loc="left")
            ax.set_xlabel(x_label)
            ax.set_ylabel(f"{label} (%)")
            ax.grid(color="#d9e2e8", linewidth=0.6, alpha=0.8)
            ax.margins(0.13, 0.22)
            ax.spines[["right", "top"]].set_visible(False)
    try:
        for extension in ("pdf", "png"):
            with atomic(path.with_suffix(f".{extension}")) as stream:
                fig.savefig(stream, format=extension, dpi=240, facecolor="white")
    finally:
        plt.close(fig)


def paper_notes(path, protocol, tradeoffs, split):
    chosen = [row for row in tradeoffs if
              (row["setting"], row["compared_with"]) in ((REFERENCE, "pool_all"), (REFERENCE, "slots_high"))]
    titles = {"pool_all": "v4 对全部特征对入池（节点配额相同）",
              "slots_high": "v4 对节点高预算 c=3（配对池相同）"}
    cuts = [
        "# 配对预算与联合分裂",
        "",
        f"本报告使用 {len(protocol['datasets'])} 个数据集，每任务 {protocol['folds_per_dataset']} 个外层折。",
        "各设置共用冻结的训练/测试划分、树深和叶支持参数以及模型种子。",
        "完整 fast_exact 在本次任务重新拟合，类别预测与 v4 归档逐折核对。",
        "",
        "## 分裂规则",
        "",
        "对于同一候选，分别搜索 P、Q 的合法阈值。配对候选的两路投影为 "
        "P = −(z_j + z_k)、Q = z_j − z_k，轴向候选两路均取 z_j。"
        "每路 Gini 下降以该路根权重归一化。候选按两路最优下降的均值排序，"
        "胜出候选写入共同节点，两路仍各用自己的阈值路由。"
        "这与 Zhong 等 OPNs-ID3/C4.5 基于 OPNs 全序设计节点分裂的方式不同。",
        "",
        "在 rank_p、rank_q 中，两个阈值仍分别求解，候选仍须两路可分且平均增益为正，"
        "两路预测仍等权平均。两项对照只改变候选排序使用的增益。",
        "",
        "| 对照 | 指标 | 联合评分减对照（百分点） | 胜/平/负 |",
        "|---|---|---:|---:|",
    ]
    for r in split:
        cuts.append(f"| {r['control']} | {r['metric']} | {r['joint_minus_control_pp']:+.4f} | "
                    f"{r['wins']}/{r['ties']}/{r['losses']} |")
    cuts += ["", "## v4 预算下的开销与性能", "",
             "节省比例按 1 − v4 开销 ÷ 对照开销计算，负值表示 v4 开销更高。"
             "保留率按 v4 平均得分 ÷ 对照平均得分计算，同时报告百分点差。",
             "",
             "| 对照 | 实际发生预算差的任务 | 阈值位置节省 | 拟合 CPU 时间节省 | ACC 差 | ACC 保留率 | Macro-F1 差 | Macro-F1 保留率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def pct(value):
        return f"{value:.2f}%" if value is not None else "未定义"
    for r in chosen:
        cuts.append(f"| {titles[r['compared_with']]} | {r['n_with_budget_difference']} | "
                    f"{pct(r['threshold_positions_reduction_percent'])} | "
                    f"{pct(r['fit_cpu_s_reduction_percent'])} | "
                    f"{r['accuracy_delta_pp']:+.4f} | {pct(r['accuracy_retained_percent'])} | "
                    f"{r['macro_f1_delta_pp']:+.4f} | {pct(r['macro_f1_retained_percent'])} |")
    cuts += ["", f"计时包含折内预处理、候选池构建与树拟合。本次使用 {protocol['workers']} 个 worker。"
                   "计时覆盖本次进程环境。结果描述按历史成绩选择的任务。",
             "", "[Zhong 等，A Decision Tree Algorithm Based on Ordered Pair of Normalized Real Numbers]"
                 "(https://doi.org/10.1007/978-981-92-3394-6_8)", ""]
    with atomic(path, "w") as stream:
        stream.write("\n".join(cuts))


def report(directory, protocol):
    target = directory / "results"
    folds, repeats, datasets = aggregate(directory, protocol)
    summary = summarize(datasets, protocol["datasets"], protocol["methods"])
    tradeoffs = comparisons(summary, datasets, protocol["datasets"])
    split = split_deltas(datasets, protocol["datasets"])
    for name, rows in {
        "METHOD_SUMMARY": list(summary.values()), "BUDGET_TRADEOFF": tradeoffs,
        "SPLIT_RULE_COMPARISON": split, "DATASET_RESULTS": datasets,
        "REPEAT_OOF_RESULTS": repeats, "FOLD_RESULTS": folds,
    }.items():
        write_csv(target / f"{name}.csv", rows)
    subtitle = f"{len(protocol['datasets'])} datasets on matched outer splits"
    plot_budget(target / "BUDGET_CURVES", summary, "mean_threshold_positions",
                "Mean threshold positions scanned per fit", subtitle)
    plot_budget(target / "BUDGET_TIME", summary, "mean_fit_cpu_s",
                "Mean process CPU time per fit (s)", f"{subtitle}, {protocol['workers']} worker(s)")
    paper_notes(target / "RULE_AND_BUDGET_CN.md", protocol, tradeoffs, split)
    write_json(target / "REPORT.json", {
        "profile": protocol["profile"], "datasets": len(protocol["datasets"]),
        "fold_outputs": len(datasets) * protocol["folds_per_dataset"] // len(protocol["methods"]),
        "method_fold_rows": len(folds), "workers": protocol["workers"],
        "reference_structure_matches": sum(r.get("reference_structure_match") is True for r in folds),
        "reference_predictions_checked": sum(r["method"] == REFERENCE for r in folds),
        "timing_includes": "fold preprocessing, bank construction, training",
        "threshold_positions": "distinct adjacent values counted by the v4 scan, before leaf-support filtering",
        "dataset_selection": protocol["dataset_selection"],
    })
