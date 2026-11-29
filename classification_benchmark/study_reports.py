"""Fold-based interpretation of structure and search-budget controls."""
from collections import Counter
from pathlib import Path
import csv
import json

import numpy as np

from reporting import DIFFERENCE_DIRECTION, paired_statistics, write_csv

REFERENCE = "fast_exact"
POOL_SETTINGS = ("pool_half", REFERENCE, "pool_all")
SLOT_SETTINGS = ("slots_low", REFERENCE, "slots_high")
METRICS = ("accuracy_percent", "macro_f1_percent", "weighted_f1_percent")
COSTS = ("mean_bank_pairs", "mean_node_candidates", "mean_pair_candidates_evaluated",
         "mean_threshold_evaluations", "mean_attempted_search_nodes", "mean_final_fit_cpu_seconds",
         "mean_configured_axis_slots", "mean_configured_pair_slots")


def pair_opportunities(run, protocol, records):
    for dataset in protocol["datasets"]:
        compared = {}
        with np.load(run.parent.parent / protocol["data_files"][dataset], allow_pickle=False) as data:
            columns = data["kept_feature_indices"] + 1 if "kept_feature_indices" in data.files else np.arange(data["X"].shape[1]) + 1
        for outer in range(protocol["repeats"] * 3):
            record = records.get((dataset, REFERENCE, outer))
            if record is None or record["job"]["status"] != "COMPLETED":
                continue
            path = run / "runs" / dataset / REFERENCE / f"outer_{outer}/final/model.json"
            model = json.loads(path.read_text(encoding="utf-8"))
            pairs = {candidate["id"]: tuple(int(columns[i]) for i in candidate["indices"])
                     for candidate in model["bank"] if candidate["kind"] == "pair"}
            sampled = Counter(candidate for node in model["candidate_log"]
                              for candidate in node if candidate in pairs)
            chosen = Counter()
            remaining = [model["root"]]
            while remaining:
                node = remaining.pop()
                if node["leaf"]:
                    continue
                candidate = node["candidate"]
                if candidate in pairs:
                    chosen[candidate] += 1
                remaining.extend((node["left"], node["right"]))
            for candidate, pair in pairs.items():
                counts = compared.setdefault(pair, Counter())
                counts.update(available_folds=1, sampled_folds=int(candidate in sampled),
                              sampled_nodes=sampled[candidate], used_folds=int(candidate in chosen),
                              split_nodes=chosen[candidate])
        for (feature_a, feature_b), counts in sorted(compared.items()):
            yield {"dataset": dataset, "feature_a_1based_original": feature_a,
                   "feature_b_1based_original": feature_b, **counts,
                   "used_given_available": counts["used_folds"] / counts["available_folds"],
                   "used_given_sampled": (counts["used_folds"] / counts["sampled_folds"]
                                          if counts["sampled_folds"] else None)}


def read_dataset_results(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {
            (row["dataset"], row["variant"]): {key: float(row[key]) for key in (*METRICS, *COSTS) if row.get(key)}
            for row in csv.DictReader(stream)
            if row["status"] == "COMPLETE"
        }


def paired_budget_rows(summary, protocol):
    for name, settings in (("pair_pool_coverage", POOL_SETTINGS), ("node_slots", SLOT_SETTINGS)):
        for method in settings:
            if method == REFERENCE:
                continue
            pairs = [(summary[dataset, REFERENCE], summary[dataset, method]) for dataset in protocol["datasets"]
                     if (dataset, REFERENCE) in summary and (dataset, method) in summary]
            # Pool size is independent of selected depth and leaf support.
            affected = ([(ref, other) for ref, other in pairs if ref["mean_bank_pairs"] != other["mean_bank_pairs"]]
                        if name == "pair_pool_coverage" else None)
            for scope, subset in (("all_paired", pairs), ("changed_pool_only", affected)):
                if subset is None:
                    continue
                row = {"sweep": name, "method": method, "reference": REFERENCE, "scope": scope,
                       "profile": protocol.get("profile"),
                       "difference_direction": DIFFERENCE_DIRECTION, "cost_percent_denominator": "method",
                       "n_datasets": len(subset)}
                if subset:
                    for key in COSTS:
                        if all(key in ref and key in other for ref, other in subset):
                            reference = float(np.mean([ref[key] for ref, _ in subset]))
                            treatment = float(np.mean([other[key] for _, other in subset]))
                            row[key + "_reference"] = reference
                            row[key + "_method"] = treatment
                            row[key + "_reference_minus_method_percent"] = (
                                100 * (reference / treatment - 1) if treatment else None
                            )
                    for metric in METRICS:
                        delta = np.array([ref[metric] - other[metric] for ref, other in subset])
                        row[metric + "_reference_minus_method_pp"] = float(np.mean(delta))
                        row[metric + "_wins"] = int((delta > 1e-10).sum())
                        row[metric + "_ties"] = int((abs(delta) <= 1e-10).sum())
                        row[metric + "_losses"] = int((delta < -1e-10).sum())
                        row[metric + "_wilcoxon_raw_p"] = paired_statistics(delta)["p_wilcoxon"]
                yield row


def plot_budget(output, summary, protocol):
    try:
        import matplotlib
    except ImportError:
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    title = "Fixed depth and leaf support" if protocol["profile"] == "fixed" else "Independent nested tuning"
    fig.suptitle(title)
    sweeps = (
        (POOL_SETTINGS, ("Half", "Capped", "All"), "mean_bank_pairs",
         "Pair-pool coverage at fixed node slots", "Pairs in the training candidate pool"),
        (SLOT_SETTINGS, ("c=1", "c=2", "c=3"), "mean_threshold_evaluations",
         "Node-slot sweep at fixed pool policy", "Threshold positions per fitted tree"),
    )
    for row, (settings, labels, cost, title, xlabel) in enumerate(sweeps):
        common = [dataset for dataset in protocol["datasets"]
                  if all((dataset, method) in summary and cost in summary[dataset, method] for method in settings)]
        if row == 0:
            common = [dataset for dataset in common if
                      summary[dataset, REFERENCE][cost] != summary[dataset, "pool_all"][cost]]
        for column, (metric, ylabel) in enumerate(zip(METRICS, ("Accuracy (%)", "Macro-F1 (%)"))):
            axis = axes[row, column]
            axis.set(title=f"{title} (n={len(common)})", xlabel=xlabel, ylabel=ylabel)
            axis.grid(alpha=0.2)
            if not common:
                axis.text(0.5, 0.5, "No complete paired tasks", transform=axis.transAxes, ha="center")
                continue
            x = [np.mean([summary[dataset, method][cost] for dataset in common]) for method in settings]
            y = [np.mean([summary[dataset, method][metric] for dataset in common]) for method in settings]
            order = np.argsort(x)
            axis.plot(np.asarray(x)[order], np.asarray(y)[order], marker="o", color="#19647e")
            for i, label in enumerate(labels):
                axis.annotate(label, (x[i], y[i]), xytext=(6, 8 - 16 * (i == 1)),
                              textcoords="offset points", fontsize=9)
            axis.margins(0.17, 0.2)
    fig.savefig(output / "POOL_COVERAGE_AND_NODE_COST.png", dpi=180)
    plt.close(fig)


def build_study_reports(run, protocol, records):
    output = Path(run) / "results"
    if protocol["preset"] == "structure":
        write_csv(output / "PAIR_OPPORTUNITIES.csv", list(pair_opportunities(run, protocol, records)))
    elif protocol["preset"] == "budget":
        summary = read_dataset_results(output / "DATASET_RESULTS.csv")
        write_csv(output / "BUDGET_TRADEOFF.csv", list(paired_budget_rows(summary, protocol)))
        plot_budget(output, summary, protocol)

