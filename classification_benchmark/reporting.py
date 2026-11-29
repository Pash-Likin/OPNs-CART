"""OOF-first ACC and F1 reports for completed and partially completed runs."""
from pathlib import Path
import csv
from collections import Counter, defaultdict
import hashlib
import json
import numpy as np
from scipy.stats import wilcoxon
from metrics import METRICS, classification_metrics

DIFFERENCE_DIRECTION = "reference_minus_method"


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_statistics(values):
    values = np.round(np.asarray(values, dtype=float), 12)
    if not len(values):
        return {"mean_difference_pp": None, "ci95_low_pp": None, "ci95_high_pp": None,
                "p_wilcoxon": None}
    random = np.random.default_rng(20261113)
    bootstrap = np.mean(values[random.integers(0, len(values), size=(10000, len(values)))], axis=1)
    pvalue = None
    if len(values) > 1:
        pvalue = 1.0 if np.all(values == 0) else float(wilcoxon(values, zero_method="pratt", alternative="two-sided", method="auto").pvalue)
    return {"mean_difference_pp": float(np.mean(values)),
            "ci95_low_pp": float(np.quantile(bootstrap, 0.025)),
            "ci95_high_pp": float(np.quantile(bootstrap, 0.975)), "p_wilcoxon": pvalue}


def adjust_holm(contrasts):
    valid = [row for row in contrasts if row["p_wilcoxon"] is not None]
    for row in contrasts:
        row["p_holm_acc_macro_f1_family"] = None
    running = 0.0
    for rank, row in enumerate(sorted(valid, key=lambda item: item["p_wilcoxon"])):
        running = max(running, (len(contrasts) - rank) * row["p_wilcoxon"])
        row["p_holm_acc_macro_f1_family"] = min(1.0, running)


def write_decode_reports(output, rows, planned_repeats):
    fields = tuple(metric + "_percent" for metric in METRICS)
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"], row["method"]].append(row)
    datasets = []
    by_method = defaultdict(list)
    for (dataset, method), repeats in sorted(by_dataset.items()):
        complete = len(repeats) == planned_repeats
        record = {"dataset": dataset, "method": method,
                  "complete_repeats": len(repeats), "planned_repeats": planned_repeats}
        record.update({field: float(np.mean([row[field] for row in repeats])) if complete else None
                       for field in fields})
        datasets.append(record)
        if complete:
            by_method[method].append(record)
    summary = []
    for method in sorted({row["method"] for row in datasets}):
        selected = by_method[method]
        record = {"method": method, "complete_datasets": len(selected)}
        record.update({field: float(np.mean([row[field] for row in selected])) if selected else None
                       for field in fields})
        summary.append(record)
    write_csv(output / "DECODE_CONTROLS.csv", rows)
    write_csv(output / "DECODE_DATASET_RESULTS.csv", datasets)
    write_csv(output / "DECODE_MODEL_SUMMARY.csv", summary)


def build_reports(protocol, records, sample_counts, classes, output, metric_stage):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reference = protocol.get("reference_variant", "original" if "original" in protocol["variants"] else "fast_exact")
    fold_rows, repeat_rows, class_rows, dataset_rows = [], [], [], []
    decode_rows = []
    summary_fields = ("nodes", "leaves", "depth", "component_trees", "evaluation_leaf_pairs", "bank_pairs",
                      "attempted_search_nodes", "pair_candidates_evaluated", "configured_axis_slots",
                      "configured_pair_slots", "one_channel_below_split_support",
                      "split_with_one_zero_gain_channel", "plane_budget_per_node",
                      "plane_candidates_evaluated", "elc_search_nodes", "elc_budget_limited_nodes")
    for dataset in protocol["datasets"]:
        for variant in protocol["variants"]:
            repeats, final_times = [], []
            cpu_times, rss_values, total_times = [], [], []
            candidates, thresholds = [], []
            complete_folds = 0
            method_folds = []
            status_counts = Counter()
            for repeat in range(protocol["repeats"]):
                evaluated, truths, predictions = [], [], []
                decoded = ([], [])
                for outer in range(repeat * 3, repeat * 3 + 3):
                    item = records.get((dataset, variant, outer))
                    row = {"dataset": dataset, "variant": variant, "outer": outer,
                           "repeat": repeat, "status": "PENDING" if item is None else item["job"]["status"]}
                    if item is not None:
                        row.update({key: item["job"].get(key) for key in
                                    ("valid_configurations", "planned_configurations", "failed_inner_fits",
                                     "inner_fit_attempts", "planned_inner_fits", "skipped_inner_fits",
                                     "inner_attempt_elapsed_seconds",
                                     "inner_unsuccessful_elapsed_seconds", "selected_configuration")})
                        job = item["job"]
                        statuses = job.get("inner_status_counts", {})
                        status_counts.update(statuses)
                        row["inner_timeouts"] = statuses.get("TIMEOUT", 0) if statuses else None
                        final = job.get("final", {})
                        row["final_attempt_elapsed_seconds"] = final.get("elapsed_seconds")
                        if job.get("inner_attempt_elapsed_seconds") is not None:
                            row["total_attempt_elapsed_seconds"] = (
                                job["inner_attempt_elapsed_seconds"] + final.get("elapsed_seconds", 0)
                            )
                    if item is not None and row["status"] == "COMPLETED":
                        final = item["job"]["final"]
                        arrays = item["predictions"]
                        scores, _ = classification_metrics(arrays["y_true"], arrays["prediction"], classes[dataset])
                        if abs(scores["accuracy"] - final["accuracy"]) > 1e-12:
                            raise ValueError("Stored ACC differs from prediction readback")
                        row.update(scores)
                        row.update(fit_seconds=final["fit_seconds"], fit_cpu_seconds=final["fit_cpu_seconds"],
                                   fit_timing_scope=final.get("fit_timing_scope", "stored run timing"),
                                   peak_process_RSS_bytes=final["resources"]["peak_process_RSS_bytes"],
                                   successful_fit_seconds=final["fit_seconds"] + item["job"].get("total_inner_fit_seconds", 0),
                                   total_fit_seconds=final["fit_seconds"] + item["job"].get("total_inner_fit_seconds", 0)
                                   + item["job"].get("inner_unsuccessful_elapsed_seconds", 0))
                        row.update(final["complexity"])
                        evaluated.extend(arrays["evaluation_indices"].tolist())
                        truths.extend(arrays["y_true"].tolist())
                        predictions.extend(arrays["prediction"].tolist())
                        if "spectral_channels" in arrays:
                            for ch, labels in enumerate(decoded):
                                labels.extend(np.asarray(classes[dataset])[arrays["spectral_channels"][:, :, ch].argmax(axis=1)])

                        final_times.append(row["fit_seconds"])
                        if row["fit_cpu_seconds"] is not None:
                            cpu_times.append(row["fit_cpu_seconds"])
                        rss_values.append(row["peak_process_RSS_bytes"])
                        total_times.append(row["total_fit_seconds"])
                        if row["node_candidates_evaluated"] is not None:
                            candidates.append(row["node_candidates_evaluated"])
                        if row["threshold_evaluations"] is not None:
                            thresholds.append(row["threshold_evaluations"])
                        complete_folds += 1
                    fold_rows.append(row)
                    method_folds.append(row)
                if evaluated and len(evaluated) == sample_counts[dataset] and np.array_equal(np.sort(evaluated), np.arange(sample_counts[dataset])):
                    scores, details = classification_metrics(truths, predictions, classes[dataset])
                    repeats.append(scores)
                    repeat_rows.append({"dataset": dataset, "variant": variant, "repeat": repeat, **scores})
                    class_rows.extend({"dataset": dataset, "variant": variant, "repeat": repeat, **detail} for detail in details)
                    for name, labels in zip(("decode_p", "decode_q"), decoded):
                        if len(labels) == len(truths):
                            decode_scores, _ = classification_metrics(truths, labels, classes[dataset])
                            decode_rows.append({"dataset": dataset, "repeat": repeat, "method": name,
                                                **{f"{metric}_percent": 100 * value
                                                   for metric, value in decode_scores.items()}})
            complete = len(repeats) == protocol["repeats"]
            row = {"dataset": dataset, "variant": variant, "status": "COMPLETE" if complete else "INCOMPLETE",
                   "complete_folds": complete_folds, "planned_folds": protocol["repeats"] * 3,
                   "complete_repeats": len(repeats)}
            for metric in METRICS:
                values = [scores[metric] for scores in repeats]
                row[metric + "_percent"] = 100 * float(np.mean(values)) if complete else None
                row[metric + "_repeat_std_pp"] = 100 * float(np.std(values, ddof=1)) if complete and len(values) > 1 else None
            row.update(mean_final_fit_seconds=float(np.mean(final_times)) if complete else None,
                       total_fit_seconds=float(np.sum(total_times)) if complete else None,
                       mean_final_fit_cpu_seconds=float(np.mean(cpu_times)) if complete and cpu_times else None,
                       mean_peak_process_RSS_bytes=float(np.mean(rss_values)) if complete else None,
                       mean_node_candidates=float(np.mean(candidates)) if complete and candidates else None,
                       mean_threshold_evaluations=float(np.mean(thresholds)) if complete and thresholds else None)
            for field in summary_fields:
                values = [fold[field] for fold in method_folds if fold.get(field) is not None]
                row["mean_" + field] = float(np.mean(values)) if complete and values else None
            units = {fold["threshold_count_unit"] for fold in method_folds if fold.get("threshold_count_unit")}
            row["threshold_count_unit"] = next(iter(units)) if len(units) == 1 else None
            recorded = [fold["total_attempt_elapsed_seconds"] for fold in method_folds
                        if fold.get("total_attempt_elapsed_seconds") is not None]
            row["observed_attempt_elapsed_seconds"] = float(sum(recorded)) if recorded else None
            row["observed_inner_timeouts"] = status_counts["TIMEOUT"] if status_counts else None
            depths = [fold["depth"] for fold in method_folds if fold.get("depth") is not None]
            row["tree_depth_observed_folds"] = len(depths)
            row["constant_trees"] = sum(depth == 0 for depth in depths) if depths else None
            skipped = [fold["skipped_inner_fits"] for fold in method_folds
                       if fold.get("skipped_inner_fits") is not None]
            row["observed_skipped_inner_fits"] = sum(skipped) if skipped else None
            dataset_rows.append(row)
    lookup = {(row["dataset"], row["variant"]): row for row in dataset_rows}
    paired_rows, contrasts, model_rows = [], [], []
    for variant in protocol["variants"]:
        pairs = []
        for dataset in protocol["datasets"]:
            trial = lookup[dataset, variant]
            base = lookup.get((dataset, reference))
            if variant == reference or base is None or base["status"] != "COMPLETE" or trial["status"] != "COMPLETE":
                continue
            row = {"dataset": dataset, "reference_variant": reference, "variant": variant,
                   "difference_direction": DIFFERENCE_DIRECTION,
                   "final_fit_speedup": base["mean_final_fit_seconds"] / max(trial["mean_final_fit_seconds"], 1e-12)}
            for metric in METRICS:
                row[metric + "_reference_minus_method_pp"] = base[metric + "_percent"] - trial[metric + "_percent"]
            pairs.append(row)
            paired_rows.append(row)
        complete = [row for row in dataset_rows if row["variant"] == variant and row["status"] == "COMPLETE"]
        model = {"variant": variant, "reference_variant": reference, "complete_datasets": len(complete),
                 "planned_datasets": len(protocol["datasets"]), "paired_datasets": len(pairs),
                 "mean_final_fit_seconds": float(np.mean([row["mean_final_fit_seconds"] for row in complete])) if complete else None,
                 "paired_median_final_fit_speedup": float(np.median([row["final_fit_speedup"] for row in pairs])) if pairs else None}
        for metric in METRICS:
            delta = np.array([row[metric + "_reference_minus_method_pp"] for row in pairs])
            model["mean_" + metric + "_percent"] = float(np.mean([row[metric + "_percent"] for row in complete])) if complete else None
            model["paired_mean_" + metric + "_reference_minus_method_pp"] = float(np.mean(delta)) if pairs else None
            model[metric + "_reference_wins"] = int(np.count_nonzero(delta > 1e-10))
            model[metric + "_reference_ties"] = int(np.count_nonzero(np.abs(delta) <= 1e-10))
            model[metric + "_reference_losses"] = int(np.count_nonzero(delta < -1e-10))
            if variant != reference and metric in ("accuracy", "macro_f1"):
                contrasts.append({"reference_variant": reference, "variant": variant, "metric": metric,
                                  "difference_direction": DIFFERENCE_DIRECTION,
                                  "paired_datasets": len(pairs), **paired_statistics(delta),
                                  "exploratory": True})
        model_rows.append(model)
    adjust_holm(contrasts)
    for filename, rows in (("FOLD_RESULTS.csv", fold_rows), ("REPEAT_OOF_RESULTS.csv", repeat_rows),
                           ("PER_CLASS_OOF.csv", class_rows), ("DATASET_RESULTS.csv", dataset_rows),
                           ("PAIRED_COMPARISONS.csv", paired_rows), ("MODEL_SUMMARY.csv", model_rows),
                           ("METRIC_CONTRASTS.csv", contrasts)):
        write_csv(output / filename, rows)
    if decode_rows:
        write_decode_reports(output, decode_rows, protocol["repeats"])
    report = {"schema": "evaluation_metrics_v2", "profile": protocol["profile"],
              "preset": protocol.get("preset"), "split_view": protocol.get("split_view"),
              "workers": protocol.get("workers_initial"),
              "timing_policy": ("total_fit_seconds adds unsuccessful inner attempt elapsed time to successful fit time; "
                                "total_attempt_elapsed_seconds sums observed elapsed time for all attempts. "
                                "Historical records may lack unsuccessful elapsed breakdowns."),
              "cohort": protocol.get("cohort", "selected30"), "cohort_role": protocol.get("cohort_role", "historically_selected_development"),
              "independent_confirmation_established": False, "metric_addition_stage": metric_stage,
              "selection_metric": protocol.get("selection_metric", "accuracy"),
              "metric_policy": "Macro-F1 uses a fixed full-task class axis and zero_division=0. Compute each repeat from pooled OOF predictions, then average repeats and datasets.",
              "planned_jobs": protocol["planned_jobs"], "observed_jobs": sum(row["status"] != "PENDING" for row in fold_rows),
              "status_counts": {status: sum(row["status"] == status for row in fold_rows)
                                for status in sorted({row["status"] for row in fold_rows})},
              "prediction_rows_scored": sum(len(item["predictions"]["y_true"]) for item in records.values() if "predictions" in item),
              "models": model_rows}
    write_json(output / "REPORT.json", report)
    return report


def summarize_directory(run):
    run = Path(run)
    protocol = json.loads((run / "PROTOCOL.json").read_text(encoding="utf-8"))
    protocol_hash = hashlib.sha256((run / "PROTOCOL.json").read_bytes()).hexdigest()
    records, classes, samples = {}, {}, {}
    for dataset in protocol["datasets"]:
        for variant in protocol["variants"]:
            for outer in range(protocol["repeats"] * 3):
                folder = run / "runs" / dataset / variant / f"outer_{outer}"
                if not (folder / "JOB.json").exists():
                    continue
                job = json.loads((folder / "JOB.json").read_text(encoding="utf-8"))
                if job["protocol_sha256"] != protocol_hash:
                    raise ValueError(f"Job protocol hash differs: {folder / 'JOB.json'}")
                item = {"job": job}
                if job["status"] == "COMPLETED":
                    for name, expected in job["final"]["file_hashes"].items():
                        if hashlib.sha256((folder / "final" / name).read_bytes()).hexdigest() != expected:
                            raise ValueError(f"Artifact changed: {folder / 'final' / name}")
                    model = json.loads((folder / "final/model.json").read_text(encoding="utf-8"))
                    classes[dataset] = model["classes"]
                    with np.load(folder / "final/predictions.npz", allow_pickle=False) as data:
                        keys = ["y_true", "prediction", "evaluation_indices"]
                        if variant == "fast_exact" and protocol.get("preset") == "structure":
                            keys.append("spectral_channels")
                        item["predictions"] = {key: data[key] for key in keys}
                    indices = item["predictions"]["evaluation_indices"]
                    samples[dataset] = max(samples.get(dataset, 0), int(np.max(indices)) + 1)
                records[dataset, variant, outer] = item
        if dataset in protocol.get("dataset_metadata", {}):
            samples[dataset] = protocol["dataset_metadata"][dataset]["samples"]
        samples.setdefault(dataset, 0)
        classes.setdefault(dataset, [])
    report = build_reports(protocol, records, samples, classes, run / "results", "declared_before_new_fitting")
    checks = []
    if "original" in protocol["variants"]:
        for dataset in protocol["datasets"]:
            for variant in ("cached_exact", "fast_exact"):
                if variant not in protocol["variants"]:
                    continue
                for outer in range(protocol["repeats"] * 3):
                    keys = (dataset, "original", outer), (dataset, variant, outer)
                    if any(key not in records or records[key]["job"]["status"] != "COMPLETED" for key in keys):
                        continue
                    folders = [run / "runs" / dataset / name / f"outer_{outer}/final"
                               for name in ("original", variant)]
                    models = [json.loads((folder / "model.json").read_text(encoding="utf-8")) for folder in folders]
                    same_model = all(models[0][key] == models[1][key]
                                     for key in ("root", "bank", "candidate_log", "search_counters", "medians", "means", "stds"))
                    arrays = []
                    for folder in folders:
                        with np.load(folder / "predictions.npz", allow_pickle=False) as data:
                            arrays.append({key: data[key] for key in ("prediction", "spectral_channels", "evaluation_indices")})
                    same_predictions = all(np.array_equal(arrays[0][key], arrays[1][key]) for key in arrays[0])
                    checks.append({"dataset": dataset, "variant": variant, "outer": outer,
                                   "same_model": same_model, "same_prediction_and_channels": same_predictions,
                                   "all_equal": same_model and same_predictions})
    if protocol.get("preset") in ("structure", "budget"):
        from study_reports import build_study_reports
        build_study_reports(run, protocol, records)
    write_csv(run / "results/EQUIVALENCE.csv", checks)
    report["equivalence_checks"] = len(checks)
    report["equivalence_mismatches"] = sum(not check["all_equal"] for check in checks)
    write_json(run / "results/REPORT.json", report)
    return report
