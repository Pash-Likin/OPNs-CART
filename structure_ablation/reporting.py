"""Generate paper-ready descriptive summaries and feature-pair maps."""
from collections import Counter, defaultdict
import csv
from html import escape
import json
from math import cos, pi, sin
from statistics import mean, stdev

import numpy as np

from run import INPUTS, METRICS, atomic, fold_paths, metrics, read, write_json


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with atomic(path, "w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def percentages(y, prediction, classes):
    return {f"{name}_percent": 100 * value for name, value in metrics(y, prediction, classes).items()}


def feature_pair_table(dataset, fold_count):
    offered, sampled, selected, used_folds, roots = (Counter() for _ in range(5))
    with np.load(INPUTS / dataset / "data.npz", allow_pickle=False) as source:
        original_columns = source["kept_feature_indices"]
    total_splits = 0
    for outer in range(fold_count):
        model = read(INPUTS / dataset / "reference" / f"{outer:02}.json")
        pairs = {c["id"]: tuple(int(original_columns[i]) + 1 for i in c["indices"])
                 for c in model["bank"] if c["kind"] == "pair"}
        offered.update(pairs.values())
        for candidates in model["candidate_log"]:
            sampled.update(pairs[i] for i in candidates if i in pairs)
        nodes = [model["root"]]
        fold_used = set()
        while nodes:
            node = nodes.pop()
            if node["leaf"]:
                continue
            total_splits += 1
            pair = pairs.get(node["candidate"])
            if pair is not None:
                selected[pair] += 1
                fold_used.add(pair)
                if node["depth"] == 0:
                    roots[pair] += 1
            nodes.extend((node["left"], node["right"]))
        used_folds.update(fold_used)
    rows = [{"dataset": dataset, "feature_a_1based_original": pair[0], "feature_b_1based_original": pair[1],
             "available_folds": offered[pair], "sampled_nodes": sampled[pair], "split_nodes": selected[pair],
             "root_splits": roots[pair], "used_folds": used_folds[pair],
             "used_given_available": used_folds[pair] / offered[pair]}
            for pair in sorted(offered, key=lambda pair: (-used_folds[pair], -selected[pair], pair))]
    summary = {"dataset": dataset, "outer_folds": fold_count, "all_split_nodes": total_splits,
               "pair_split_nodes": sum(selected.values()), "distinct_used_pairs": len(selected),
               "pair_share_of_splits": sum(selected.values()) / total_splits if total_splits else None}
    return rows, summary


def draw_pair_network(path, dataset, rows, fold_count):
    edges = [row for row in rows if row["used_folds"]][:10]
    nodes = sorted({row[key] for row in edges for key in
                    ("feature_a_1based_original", "feature_b_1based_original")})
    points = {}
    for i, node in enumerate(nodes):
        angle = 2 * pi * i / len(nodes) - pi / 2
        points[node] = (340 + 230 * cos(angle), 297 + 175 * sin(angle))
    text = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="548" viewBox="0 0 680 548">',
        '<rect width="680" height="548" fill="white"/>',
        f'<text x="26" y="34" font-size="19" font-weight="bold">{escape(dataset)}</text>',
        f'<text x="26" y="60" font-size="14">Most recurrent feature pairs across {fold_count} outer splits</text>',
    ]
    for row in reversed(edges):
        a, b = (row["feature_a_1based_original"], row["feature_b_1based_original"])
        x, y = points[a]
        u, v = points[b]
        used = row["used_folds"]
        width = 1 + 6 * used / fold_count
        text.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" '
                    f'stroke="#167881" stroke-opacity="0.72" stroke-width="{width:.2f}">'
                    f'<title>X{a}–X{b}: {used}/{fold_count} folds; {row["split_nodes"]} nodes</title></line>')
    for node, (x, y) in points.items():
        text.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="22" fill="#f0f8fa" stroke="#245369" stroke-width="1.8"/>')
        text.append(f'<text x="{x:.2f}" y="{y+5:.2f}" text-anchor="middle" font-size="13" fill="#183649">X{node}</text>')
    if not nodes:
        text.append('<text x="340" y="275" text-anchor="middle" font-size="17">No paired split selected</text>')
    text.append('<text x="26" y="515" font-size="13">Edge width reflects the fraction of folds using the pair.</text>')
    text.append('<text x="26" y="536" font-size="13">X labels are 1-based original feature columns.</text></svg>')
    with atomic(path, "w") as stream:
        stream.write("\n".join(text) + "\n")


def report(directory, protocol):
    results = directory / "results"
    fields = tuple(f"{metric}_percent" for metric in METRICS)
    fold_count = protocol["folds_per_dataset"]
    methods = protocol["methods"]
    fold_rows, repeats, datasets = [], [], []
    pair_rows, pair_overviews = [], []
    for dataset in protocol["datasets"]:
        merged = defaultdict(list)
        costs = defaultdict(list)
        with np.load(INPUTS / dataset / "data.npz", allow_pickle=False) as source:
            expected_size = len(source["y"])
        for outer in range(fold_count):
            output, _ = fold_paths(directory, dataset, outer)
            with np.load(output, allow_pickle=False) as saved:
                metadata = json.loads(saved["metadata"].item())
                if metadata["dataset"] != dataset or metadata["outer"] != outer:
                    raise ValueError(f"Fold output identity is invalid: {output}")
                y, classes, indices = saved["y_true"], saved["classes"], saved["indices"]
                repeat = metadata["repeat"]
                for method in methods:
                    pred = saved[method]
                    merged[method, repeat].append((indices, y, pred))
                    cost = metadata["methods"][method]
                    costs[method].append(cost)
                    fold_rows.append({"dataset": dataset, "method": method, "outer": outer,
                                      "repeat": repeat, "seed": metadata["seed"],
                                      "configuration": metadata["configuration"],
                                      **percentages(y, pred, classes), **cost})
        for method in methods:
            rows = []
            for repeat in range(fold_count // 3):
                chunks = merged[method, repeat]
                indices, y, pred = (np.concatenate(group) for group in zip(*chunks))
                if len(chunks) != 3 or not np.array_equal(np.sort(indices), np.arange(expected_size)):
                    raise ValueError(f"Incomplete repeated OOF coverage for {dataset}/{method}/{repeat}")
                row = {"dataset": dataset, "method": method, "repeat": repeat,
                       **percentages(y, pred, classes)}
                rows.append(row)
                repeats.append(row)
            primary_cost = costs[method][0]
            datasets.append({"dataset": dataset, "method": method, "repeats": len(rows),
                             **{field: mean(row[field] for row in rows) for field in fields},
                             **{field.replace("_percent", "_repeat_sd_pp"):
                                stdev(row[field] for row in rows) if len(rows) > 1 else None
                                for field in fields},
                             "fit_source": primary_cost["fit_source"],
                             **{f"mean_{key}": mean(item[key] for item in costs[method])
                                for key in ("fit_seconds", "nodes", "leaves", "depth",
                                            "node_candidates", "threshold_positions") if key in primary_cost}})
        rows, overview = feature_pair_table(dataset, fold_count)
        pair_rows.extend(rows)
        pair_overviews.append(overview)
        draw_pair_network(results / "pair_networks" / f"{dataset}.svg", dataset, rows, fold_count)

    summary, contrasts = [], []
    indexed = {(row["dataset"], row["method"]): row for row in datasets}
    for method in methods:
        selected = [indexed[dataset, method] for dataset in protocol["datasets"]]
        cost_keys = [key for key in selected[0] if key.startswith("mean_")]
        summary.append({"method": method, "n_datasets": len(selected),
                        "fit_source": selected[0]["fit_source"],
                        **{field: mean(row[field] for row in selected) for field in (*fields, *cost_keys)}})
        if method != "fast_exact":
            for metric, field in zip(METRICS, fields):
                deltas = [indexed[name, "fast_exact"][field] - indexed[name, method][field]
                          for name in protocol["datasets"]]
                contrasts.append({"control": method, "metric": metric, "n_datasets": len(deltas),
                                  "fast_exact_minus_control_mean_pp": mean(deltas),
                                  "wins": sum(value > 1e-10 for value in deltas),
                                  "ties": sum(abs(value) <= 1e-10 for value in deltas),
                                  "losses": sum(value < -1e-10 for value in deltas)})
    for name, rows in {
        "MODEL_SUMMARY": summary, "PAIRED_COMPARISONS": contrasts,
        "DATASET_RESULTS": datasets, "REPEAT_OOF_RESULTS": repeats,
        "FOLD_RESULTS": fold_rows, "PAIR_COUNTS": pair_rows, "PAIR_OVERVIEW": pair_overviews,
    }.items():
        write_csv(results / f"{name}.csv", rows)
    write_json(results / "REPORT.json", {
        "profile": protocol["profile"], "datasets": len(protocol["datasets"]),
        "fold_outputs": len(protocol["datasets"]) * fold_count, "method_fold_rows": len(fold_rows),
        "dataset_selection": "historically outcome-selected; contrasts are descriptive",
        "fit_timing": ("concurrent current run; original v4 fits are refitted with archived prediction checks"
                       if protocol["refit_reference"] else
                       "mixed timing sources; archived and current fit times are not paired speed measurements"),
        "pair_network_source": "v4 fast_exact training-fold trees; no external test labels used",
    })
