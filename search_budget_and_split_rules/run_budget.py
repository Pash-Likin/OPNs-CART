"""Run the paired search-budget and split-ranking experiments on the frozen v4 folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import platform
import re
import time
import traceback

# Import the inherited driver before NumPy so every worker sets numeric threads to one.
from run import INPUTS, ROOT, atomic, fold_paths, prediction, read, run_lock, statuses
from run import structure_digest, verify_package, write_json

import numpy as np

from budget_models import METHODS, POOL_SWEEP, REFERENCE, fit_settings


def run_fold(directory, dataset, outer, binding, cache_mb):
    output, error = fold_paths(directory, dataset, outer)
    try:
        inputs = INPUTS / dataset
        with np.load(inputs / "data.npz", allow_pickle=False) as data:
            X, y = data["X"], data["y"]
        fold = json.loads(gzip.decompress((inputs / "splits.json.gz").read_bytes()))[outer]
        train_idx, test_idx = np.asarray(fold["train"]), np.asarray(fold["test"])
        X_train, y_train, X_test, y_test = X[train_idx], y[train_idx], X[test_idx], y[test_idx]
        with np.load(inputs / "reference" / f"{outer:02}.npz", allow_pickle=False) as reference:
            classes = reference["classes"]
            saved_prediction = reference["prediction"]
            saved_channels = reference["spectral_channels"]
            np.testing.assert_array_equal(reference["evaluation_indices"], test_idx)
            np.testing.assert_array_equal(reference["y_true"], y_test)

        results, predictions, banks = {}, {}, {}
        rng = np.random.default_rng(np.random.SeedSequence([binding["seed"], 31415]))
        order = [METHODS[i] for i in rng.permutation(len(METHODS))]
        for method in order:
            model, settings = fit_settings(method, X.shape[1], binding, cache_mb)
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            model.fit(X_train, y_train)
            fit_cpu = time.process_time() - start_cpu
            fit_wall = time.perf_counter() - start_wall
            learned = model.json()
            values = model.predict_channels(X_test)
            np.testing.assert_array_equal(model.classes_, classes)
            labels = prediction(values, classes)
            if method == REFERENCE:
                np.testing.assert_array_equal(labels, saved_prediction)
                np.testing.assert_allclose(values, saved_channels, rtol=0, atol=1e-12)
            pair_ids = {entry["id"] for entry in learned["bank"] if entry["kind"] == "pair"}
            pairs = {tuple(entry["indices"]) for entry in learned["bank"] if entry["kind"] == "pair"}
            if len(pairs) != settings["pool_pairs"] or len(pair_ids) != len(pairs):
                raise ValueError(f"Unexpected candidate pool for {method}")
            pair_nodes = []
            for candidates in learned["candidate_log"]:
                n_pairs = sum(candidate in pair_ids for candidate in candidates)
                if n_pairs != settings["pair_slots"] or len(candidates) - n_pairs != settings["axis_slots"]:
                    raise ValueError(f"Unexpected axis/pair allocation for {method}")
                pair_nodes.append(n_pairs)
            record = {
                **settings, "fit_wall_s": fit_wall, "fit_cpu_s": fit_cpu,
                "attempted_nodes": len(pair_nodes),
                "node_candidates": sum(map(len, learned["candidate_log"])),
                "pair_candidates": sum(pair_nodes),
                "threshold_positions": learned["search_counters"]["threshold_evaluations"],
                "tree_nodes": model.tree.node_counter_,
            }
            if method == REFERENCE:
                record["reference_structure_match"] = structure_digest(learned) == binding["archive_structure_sha256"]
            results[method] = record
            predictions[method] = labels
            banks[method] = pairs
        base_bank = banks[REFERENCE]
        if not banks[POOL_SWEEP[0]] <= base_bank <= banks[POOL_SWEEP[-1]]:
            raise ValueError("The three pair pools must be nested")
        if any(banks[method] != base_bank for method in set(METHODS) - set(POOL_SWEEP)):
            raise ValueError("A slot or ranking treatment changed the pool")
        record = {"dataset": dataset, "outer": outer, "repeat": fold["repeat"],
                  "seed": binding["seed"], "configuration": binding["configuration"],
                  "timing_order": order, "results": results}
        with atomic(output) as stream:
            np.savez_compressed(stream, metadata=json.dumps(record), indices=test_idx, y_true=y_test,
                                classes=classes, **predictions)
        error.unlink(missing_ok=True)
        return True
    except Exception:
        write_json(error, {"dataset": dataset, "outer": outer, "traceback": traceback.format_exc()})
        return False


def new_protocol(args):
    import matplotlib
    bindings = read(INPUTS / "bindings.json")
    names = (ROOT / "cohort.txt").read_text(encoding="utf-8").splitlines()
    if len(names) != 24 or set(names) != set(bindings["datasets"]):
        raise ValueError("The package must contain exactly the frozen 24 datasets")
    datasets = names if args.profile == "full" else ["pmlb_backache", "pmlb_banana"]
    protocol = {
        "profile": args.profile,
        "datasets": datasets,
        "folds_per_dataset": 15 if args.profile == "full" else 3,
        "methods": list(METHODS),
        "workers": args.workers,
        "numeric_threads_per_worker": 1,
        "dataset_selection": "historically outcome-selected",
        "package_manifest_sha256": verify_package(),
        "v4_protocol_sha256": bindings["source_protocol_sha256"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
    }
    return protocol, bindings


def run(args, directory):
    protocol, bindings = new_protocol(args)
    with run_lock(directory):
        path = directory / "PROTOCOL.json"
        if path.is_file() and read(path) != protocol:
            raise ValueError("Run protocol changed. Use the same command or a new run ID.")
        if not path.is_file():
            write_json(path, protocol)
        pending = []
        for dataset in protocol["datasets"]:
            for outer in range(protocol["folds_per_dataset"]):
                output, _ = fold_paths(directory, dataset, outer)
                if not output.is_file():
                    pending.append((dataset, outer, bindings["datasets"][dataset]["folds"][outer]))
        counts = statuses(directory, protocol)
        print(f"{counts['completed_folds']}/{counts['planned_folds']} folds already complete", flush=True)
        if pending:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                jobs = {executor.submit(run_fold, directory, dataset, outer, binding,
                                        bindings["archive_cache_mb"]): (dataset, outer)
                        for dataset, outer, binding in pending}
                for completed in as_completed(jobs):
                    dataset, outer = jobs[completed]
                    label = "COMPLETED" if completed.result() else "FAILED"
                    print(f"{dataset} outer={outer} {label}", flush=True)
        counts = statuses(directory, protocol)
        write_json(directory / "STATUS.json", counts)
        if counts["completed_folds"] < counts["planned_folds"]:
            print(json.dumps(counts), flush=True)
            return 1
        from budget_report import report
        report(directory, protocol)
        print(directory / "results", flush=True)
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("run")
    launch.add_argument("--run-id", required=True)
    launch.add_argument("--profile", choices=("full", "smoke"), default="full")
    launch.add_argument("--workers", type=int, default=1)
    status = sub.add_parser("status")
    status.add_argument("--run-id", required=True)
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.command == "verify":
        import matplotlib
        print("Manifest SHA-256:", verify_package())
        print("NumPy:", np.__version__, "Matplotlib:", matplotlib.__version__)
        return 0
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", args.run_id):
        parser.error("run-id must contain only letters, numbers, underscores and hyphens")
    directory = Path(ROOT) / "outputs" / args.run_id
    if args.command == "status":
        print(json.dumps(statuses(directory, read(directory / "PROTOCOL.json")), indent=2))
        return 0
    if args.workers < 1:
        parser.error("workers must be at least 1")
    return run(args, directory)


if __name__ == "__main__":
    raise SystemExit(main())
