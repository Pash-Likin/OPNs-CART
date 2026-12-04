"""Build the six-method paper24 table from the two reproduced Linux runs."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".reproduction"
sys.path.insert(0, str(ROOT / "classification_benchmark"))
from reporting import DIFFERENCE_DIRECTION, adjust_holm, paired_statistics, write_csv, write_json
from metrics import METRICS


REFERENCE = "fast_exact"
METHODS = (REFERENCE, "cart_gini", "cart_ccp", "cart_elc", "shape2cart", "odt")
TIE_TOLERANCE = 1e-10


def read_run(path):
    protocol = json.loads((path / "PROTOCOL.json").read_text(encoding="utf-8"))
    with (path / "results" / "DATASET_RESULTS.csv").open(encoding="utf-8-sig", newline="") as stream:
        results = {(row["dataset"], row["variant"]): row for row in csv.DictReader(stream)}
    return protocol, results


def complete_row(results, dataset, variant):
    row = results[dataset, variant]
    if row["status"] != "COMPLETE" or row["complete_folds"] != "15":
        raise ValueError(f"Main comparison requires 15 completed folds for {dataset}/{variant}")
    return row


def merge(exhaustive, budgeted, output):
    first, first_rows = read_run(exhaustive)
    second, second_rows = read_run(budgeted)
    for key in ("datasets", "dataset_metadata", "cohort", "model_seed_bases", "repeats", "selection_metric"):
        if first[key] != second[key]:
            raise ValueError(f"Source protocols differ on {key}")
    datasets = first["datasets"]
    if len(datasets) != 24 or first["repeats"] != 5 or first["selection_metric"] != "macro_f1":
        raise ValueError("Main report requires the frozen 24-task, five-repeat Macro-F1 protocol")
    for dataset in datasets:
        original = complete_row(first_rows, dataset, REFERENCE)
        repeated = complete_row(second_rows, dataset, REFERENCE)
        for metric in METRICS:
            key = f"{metric}_percent"
            if not math.isclose(float(original[key]), float(repeated[key]), rel_tol=0, abs_tol=TIE_TOLERANCE):
                raise ValueError(f"Reference {metric} differs between runs on {dataset}")

    model_rows, dataset_rows, paired_rows, contrasts = [], [], [], []
    source_runs = {}
    for method in METHODS:
        if method == "cart_elc":
            run, protocol, source, archived_method = budgeted.name, second, second_rows, "cart_elc_budgeted"
        else:
            run, protocol, source, archived_method = exhaustive.name, first, first_rows, method
        source_runs[method] = run
        selected = [complete_row(source, dataset, archived_method) for dataset in datasets]
        dataset_rows.extend({"source_run": run, **row, "variant": method} for row in selected)
        paired = []
        for row in selected if method != REFERENCE else []:
            reference = complete_row(source, row["dataset"], REFERENCE)
            reference_time = float(reference["mean_final_fit_cpu_seconds"])
            method_time = float(row["mean_final_fit_cpu_seconds"])
            pair = {"dataset": row["dataset"], "reference_variant": REFERENCE, "variant": method,
                    "source_run": run, "difference_direction": DIFFERENCE_DIRECTION}
            for metric in METRICS:
                key = f"{metric}_percent"
                pair[f"{metric}_reference_minus_method_pp"] = float(reference[key]) - float(row[key])
            pair.update(timing_workers=protocol["workers_initial"], method_final_fit_cpu_seconds=method_time,
                        reference_final_fit_cpu_seconds=reference_time,
                        final_fit_cpu_ratio_method_over_reference=method_time / reference_time)
            paired.append(pair)
        paired_rows.extend(paired)
        model = {"variant": method, "source_run": run, "complete_datasets": len(selected),
                 "paired_datasets": len(paired), "timing_workers": protocol["workers_initial"],
                 "timing_paired_datasets": len(paired),
                 "mean_final_fit_cpu_seconds": mean(float(row["mean_final_fit_cpu_seconds"]) for row in selected),
                 "mean_paired_reference_final_fit_cpu_seconds":
                     mean(row["reference_final_fit_cpu_seconds"] for row in paired) if paired else None,
                 "paired_median_final_fit_cpu_ratio_method_over_reference":
                     median(row["final_fit_cpu_ratio_method_over_reference"] for row in paired) if paired else None}
        for metric in METRICS:
            key = f"{metric}_percent"
            differences = [row[f"{metric}_reference_minus_method_pp"] for row in paired]
            model[f"mean_{key}"] = mean(float(row[key]) for row in selected)
            model[f"paired_mean_{metric}_reference_minus_method_pp"] = mean(differences) if differences else None
            model[f"{metric}_reference_wins"] = sum(value > TIE_TOLERANCE for value in differences) if paired else None
            model[f"{metric}_reference_ties"] = sum(abs(value) <= TIE_TOLERANCE for value in differences) if paired else None
            model[f"{metric}_reference_losses"] = sum(value < -TIE_TOLERANCE for value in differences) if paired else None
            if differences and metric in ("accuracy", "macro_f1"):
                contrasts.append({"reference_variant": REFERENCE, "variant": method, "source_run": run,
                                  "metric": metric, "difference_direction": DIFFERENCE_DIRECTION,
                                  "paired_datasets": len(differences), **paired_statistics(differences),
                                  "exploratory": True})
        model_rows.append(model)

    adjust_holm(contrasts)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("DATASET_RESULTS.csv", dataset_rows), ("MODEL_SUMMARY.csv", model_rows),
                       ("PAIRED_COMPARISONS.csv", paired_rows), ("METRIC_CONTRASTS.csv", contrasts)):
        write_csv(output / name, rows)
    write_json(output / "PROVENANCE.json", {
        "source_runs": source_runs, "source_variant_ids": {"cart_elc": "cart_elc_budgeted"},
        "combined_holm_tests": len(contrasts), "reference_metrics_matched_datasets": len(datasets),
        "independent_confirmation_established": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exhaustive", type=Path, default=WORK / "exhaustive/outputs/classification_w32")
    parser.add_argument("--budgeted", type=Path, default=WORK / "budgeted/outputs/elc_budgeted_24_w32")
    parser.add_argument("--output", type=Path, default=WORK / "main_results")
    args = parser.parse_args()
    merge(args.exhaustive, args.budgeted, args.output)
    print(f"Rebuilt the six-method report in {args.output}")


if __name__ == "__main__":
    main()
