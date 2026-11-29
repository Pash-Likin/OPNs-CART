"""Supplement historical ablation/baseline OOF tables with fixed-axis F1."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
from metrics import METRICS, classification_metrics
from reporting import write_csv, write_json, paired_statistics


def backfill_legacy(results, data_directory, output):
    results, data_directory, output = Path(results), Path(data_directory), Path(output)
    if output.exists():
        raise ValueError("Choose a new supplementary output directory")
    with (results / "DATASET_RESULTS.csv").open(encoding="utf-8-sig", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    repeat_rows, dataset_rows, class_rows, hashes = [], [], [], {}
    skipped_decoders = []
    prediction_count = 0
    stored_oof_files = 0
    decoder_source_files = set()
    for row in source_rows:
        dataset, model = row["dataset"], row["model"]
        derived = row.get("derived_decoder", "False") == "True"
        if derived and model not in ("Primary-DecodeP", "Primary-DecodeQ"):
            skipped_decoders.append({"dataset": dataset, "model": model,
                                      "reason": "Derived decoder has no separate OOF file in this source"})
            continue
        with np.load(data_directory / f"{dataset}.npz", allow_pickle=False) as archive:
            labels = archive["y"]
        axis = np.unique(labels)
        scores = []
        planned = int(row["planned_repeats"])
        for repeat in range(planned):
            path = results / f"OOF_{dataset}_{model}_repeat_{repeat}.npz"
            if derived:
                channel = 0 if model == "Primary-DecodeP" else 1
                prediction = np.empty_like(labels)
                seen = np.zeros(len(labels), dtype=int)
                for fold in range(3):
                    raw = results.parent / "runs" / dataset / "OPNs-CappedPool-NodeSample" / f"outer_{repeat * 3 + fold}/final/predictions.npz"
                    if not raw.exists():
                        break
                    relative = raw.relative_to(results.parent).as_posix()
                    hashes[relative] = hashlib.sha256(raw.read_bytes()).hexdigest()
                    decoder_source_files.add(relative)
                    with np.load(raw, allow_pickle=False) as archive:
                        indices = archive["evaluation_indices"]
                        np.testing.assert_array_equal(archive["y_true"], labels[indices])
                        prediction[indices] = archive["classes"][archive["spectral_channels"][:, :, channel].argmax(axis=1)]
                        seen[indices] += 1
                if not np.all(seen == 1):
                    continue
                truth = labels
            else:
                if not path.exists():
                    continue
                content = path.read_bytes()
                hashes[path.name] = hashlib.sha256(content).hexdigest()
                stored_oof_files += 1
                with np.load(path, allow_pickle=False) as archive:
                    truth, prediction = archive["y_true"], archive["prediction"]
            np.testing.assert_array_equal(truth, labels)
            metrics, details = classification_metrics(truth, prediction, axis)
            scores.append(metrics)
            prediction_count += len(truth)
            repeat_rows.append({"dataset": dataset, "model": model, "repeat": repeat, **metrics})
            class_rows.extend({"dataset": dataset, "model": model, "repeat": repeat, **detail} for detail in details)
        complete = len(scores) == planned
        result = {"dataset": dataset, "model": model, "status": "COMPLETE" if complete else "INCOMPLETE",
                  "complete_repeats": len(scores), "planned_repeats": planned}
        for metric in METRICS:
            result[metric + "_percent"] = 100 * float(np.mean([item[metric] for item in scores])) if complete else None
        if complete and abs(result["accuracy_percent"] - float(row["accuracy"]) * 100) > 1e-10:
            raise ValueError(f"Historical ACC differs from OOF readback: {dataset} {model}")
        dataset_rows.append(result)
    models = list(dict.fromkeys(row["model"] for row in dataset_rows))
    summary = []
    for model in models:
        complete = [row for row in dataset_rows if row["model"] == model and row["status"] == "COMPLETE"]
        summary.append({"model": model, "complete_datasets": len(complete),
                        **{"mean_" + metric + "_percent": float(np.mean([row[metric + "_percent"] for row in complete])) if complete else None
                           for metric in METRICS}})
    contrasts = []
    contrast_file = results / "PRESPECIFIED_CONTRASTS_SELECTED30.csv"
    if contrast_file.exists():
        lookup = {(row["dataset"], row["model"]): row for row in dataset_rows}
        with contrast_file.open(encoding="utf-8-sig", newline="") as stream:
            for comparison in csv.DictReader(stream):
                differences = []
                for dataset in dict.fromkeys(row["dataset"] for row in dataset_rows):
                    left = lookup.get((dataset, comparison["left"]))
                    right = lookup.get((dataset, comparison["right"]))
                    if left and right and left["status"] == right["status"] == "COMPLETE":
                        differences.append(left["macro_f1_percent"] - right["macro_f1_percent"])
                statistics = paired_statistics(differences)
                statistics.pop("p_wilcoxon")
                contrasts.append({"id": comparison["id"], "left": comparison["left"],
                                  "right": comparison["right"], "paired_datasets": len(differences),
                                  **statistics, "metric_addition_stage": "posthoc_descriptive_supplement"})
    output.mkdir(parents=True)
    for filename, rows in (("MODEL_SUMMARY.csv", summary), ("DATASET_RESULTS.csv", dataset_rows),
                           ("REPEAT_OOF_RESULTS.csv", repeat_rows), ("PER_CLASS_OOF.csv", class_rows),
                           ("MACRO_F1_CONTRASTS.csv", contrasts),
                           ("SKIPPED_DERIVED_DECODERS.csv", skipped_decoders)):
        write_csv(output / filename, rows)
    report = {"schema": "legacy_oof_f1_supplement_v1", "source_results": str(results.resolve()),
              "source_table_sha256": hashlib.sha256((results / "DATASET_RESULTS.csv").read_bytes()).hexdigest(),
              "metric_addition_stage": "posthoc_supplement_from_saved_oof_predictions",
              "new_model_fits": 0, "stored_oof_files_scored": stored_oof_files,
              "decoder_source_prediction_files": len(decoder_source_files),
              "repeat_oof_results_scored": len(repeat_rows), "prediction_rows_scored": prediction_count,
              "derived_decoder_rows_skipped": len(skipped_decoders),
              "metric_policy": "Fixed full-task class axis, zero_division=0, complete repeat OOF then task means",
              "models": summary, "oof_sha256": hashes}
    write_json(output / "REPORT.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = backfill_legacy(args.results, args.data, args.output)
    print(json.dumps({key: value for key, value in report.items() if key != "oof_sha256"}, ensure_ascii=False, indent=2))
