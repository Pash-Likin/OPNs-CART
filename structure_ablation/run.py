"""Run fixed-parameter OPNs-CART ablations on the frozen v4 outer splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from ablation import DECODE_CONTROLS, MODEL_TYPES
from v4_source import replay

METHODS = (*MODEL_TYPES, *DECODE_CONTROLS)
METRICS = ("accuracy", "macro_f1", "weighted_f1")
INPUTS = ROOT / "inputs"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def atomic(path, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if "b" in mode else {"encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, **options) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic(path, "w") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def metrics(y, prediction, axis):
    target = np.searchsorted(axis, y)
    predicted = np.searchsorted(axis, prediction)
    counts = np.bincount(target * len(axis) + predicted, minlength=len(axis) ** 2)
    matrix = counts.reshape(len(axis), len(axis))
    diagonal = matrix.diagonal()
    supports = matrix.sum(axis=1)
    denominator = matrix.sum(axis=0) + supports
    per_class = np.divide(2 * diagonal, denominator,
                          out=np.zeros(len(axis), dtype=float), where=denominator > 0)
    return dict(zip(METRICS, (float(diagonal.sum() / len(y)),
                              float(per_class.mean()), float(per_class @ supports / len(y)))))


def prediction(channels, classes, channel=None):
    probability = channels.mean(axis=2) if channel is None else channels[:, :, channel]
    return classes[probability.argmax(axis=1)]


def count_nodes(node):
    if node["leaf"]:
        return 1, 1, node["depth"]
    left, right = count_nodes(node["left"]), count_nodes(node["right"])
    return left[0] + right[0] + 1, left[1] + right[1], max(left[2], right[2])


def structure_digest(model):
    structure = {key: model[key] for key in ("root", "bank", "candidate_log")}
    data = json.dumps(structure, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def check_structure(method, model):
    nodes = [model["root"]]
    while nodes:
        node = nodes.pop()
        if node["leaf"]:
            continue
        kind = model["bank"][node["candidate"]]["kind"]
        if method == "axis_only" and kind != "axis":
            raise RuntimeError("axis_only selected a pair")
        if method in ("shared_threshold", "expanded_real_cart") and node["theta_p"] != node["theta_q"]:
            raise RuntimeError(f"{method} stored two distinct thresholds")
        if method == "expanded_real_cart" and kind not in ("axis", "projected_p", "projected_q"):
            raise RuntimeError("expanded_real_cart selected a jointly evaluated pair")
        nodes.extend((node["left"], node["right"]))


def train(method, X_train, y_train, X_test, binding, cache_mb):
    constructor = MODEL_TYPES[method]
    model = constructor("fast_exact", seed=binding["seed"], cache_mb=cache_mb, **binding["parameters"])
    start = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    channels = model.predict_channels(X_test)
    serialized = model.json()
    check_structure(method, serialized)
    if method in ("axis_only", "expanded_real_cart") and not np.array_equal(channels[:, :, 0], channels[:, :, 1]):
        raise RuntimeError(f"{method} produced inconsistent identical-channel predictions")
    nodes, leaves, depth = count_nodes(serialized["root"])
    cost = {
        "fit_seconds": elapsed,
        "fit_source": "current_run",
        "nodes": nodes,
        "leaves": leaves,
        "depth": depth,
        "node_candidates": sum(map(len, serialized["candidate_log"])),
        "threshold_positions": serialized["search_counters"]["threshold_evaluations"],
    }
    return model.classes_, channels, cost, serialized


def fold_paths(directory, dataset, outer):
    stem = directory / "folds" / dataset / f"{outer:02}"
    return stem.with_suffix(".npz"), stem.with_suffix(".error.json")


def execute_fold(directory, dataset, outer, binding, cache_mb, refit, verify_replay):
    output, error = fold_paths(directory, dataset, outer)
    try:
        inputs = INPUTS / dataset
        with np.load(inputs / "data.npz", allow_pickle=False) as data:
            X, y = data["X"], data["y"]
        splits = json.loads(gzip.decompress((inputs / "splits.json.gz").read_bytes()))
        fold = splits[outer]
        train_idx, test_idx = np.array(fold["train"], dtype=int), np.array(fold["test"], dtype=int)
        X_test = X[test_idx]
        y_test = y[test_idx]
        reference = inputs / "reference" / f"{outer:02}"
        archived_model = read(reference.with_suffix(".json"))
        with np.load(reference.with_suffix(".npz"), allow_pickle=False) as file:
            classes, channels, saved = file["classes"], file["spectral_channels"], file["prediction"]
            np.testing.assert_array_equal(file["evaluation_indices"], test_idx)
            np.testing.assert_array_equal(file["y_true"], y_test)
        np.testing.assert_array_equal(saved, prediction(channels, classes))
        if structure_digest(archived_model) != binding["archive_structure_sha256"]:
            raise ValueError("archived model structure does not match its v4 binding")
        if verify_replay:
            np.testing.assert_array_equal(replay(archived_model, X_test), channels)
        nodes, leaves, depth = count_nodes(archived_model["root"])
        records = {"fast_exact": {
            "fit_seconds": binding["fit_seconds_archive"],
            "fit_source": "v4_archive",
            "nodes": nodes,
            "leaves": leaves,
            "depth": depth,
            "node_candidates": sum(map(len, archived_model["candidate_log"])),
            "threshold_positions": archived_model["search_counters"]["threshold_evaluations"],
        }}
        if refit:
            model_classes, new_channels, cost, new_model = train(
                "fast_exact", X[train_idx], y[train_idx], X_test, binding, cache_mb)
            np.testing.assert_array_equal(model_classes, classes)
            np.testing.assert_array_equal(prediction(new_channels, classes), saved)
            np.testing.assert_allclose(new_channels, channels, rtol=0, atol=1e-12)
            cost["archive_structure_equal"] = structure_digest(new_model) == binding["archive_structure_sha256"]
            records["fast_exact"] = cost
        predictions = {"fast_exact": saved}
        for method in ("axis_only", "shared_threshold", "expanded_real_cart"):
            model_classes, values, records[method], model_data = train(
                method, X[train_idx], y[train_idx], X_test, binding, cache_mb)
            np.testing.assert_array_equal(model_classes, classes)
            if verify_replay:
                np.testing.assert_array_equal(replay(model_data, X_test), values)
            predictions[method] = prediction(values, classes)
        for channel, method in enumerate(DECODE_CONTROLS):
            predictions[method] = prediction(channels, classes, channel)
            records[method] = {"fit_source": "v4_same_tree_decode"}
        metadata = {"dataset": dataset, "outer": outer, "repeat": fold["repeat"],
                    "configuration": binding["configuration"], "seed": binding["seed"], "methods": records}
        with atomic(output) as stream:
            np.savez_compressed(stream, metadata=json.dumps(metadata), indices=test_idx, y_true=y_test,
                                classes=classes, **predictions)
        error.unlink(missing_ok=True)
        return True
    except Exception:
        write_json(error, {"dataset": dataset, "outer": outer, "traceback": traceback.format_exc()})
        return False


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def verify_package():
    manifest = read(ROOT / "MANIFEST.json")
    for relative, expected in manifest["files"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Package integrity check failed: {relative}")
    return sha256(ROOT / "MANIFEST.json")


def plan(profile, refit, package_hash):
    bindings = read(INPUTS / "bindings.json")
    names = (ROOT / "cohort.txt").read_text(encoding="utf-8").splitlines()
    if len(names) != 24 or len(set(names)) != 24 or set(names) != set(bindings["datasets"]):
        raise ValueError("The frozen 24-dataset cohort does not match the bindings")
    n_folds = 15 if profile == "full" else 3
    if profile == "smoke":
        if not refit:
            chosen = names[:2]
        else:
            chosen = ["pmlb_analcatdata_cyyoung8092", "pmlb_page_blocks"]
    else:
        chosen = names
    protocol = {"profile": profile, "datasets": chosen, "folds_per_dataset": n_folds, "methods": list(METHODS),
                "refit_reference": refit, "package_manifest_sha256": package_hash,
                "v4_protocol_sha256": bindings["source_protocol_sha256"],
                "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()}
    return protocol, bindings


def statuses(directory, protocol):
    complete = failed = 0
    for dataset in protocol["datasets"]:
        for outer in range(protocol["folds_per_dataset"]):
            output, error = fold_paths(directory, dataset, outer)
            complete += output.is_file()
            failed += not output.is_file() and error.is_file()
    planned = len(protocol["datasets"]) * protocol["folds_per_dataset"]
    return {"planned_folds": planned, "completed_folds": complete,
            "failed_folds": failed, "pending_folds": planned - complete - failed}


def run(args, directory):
    package_hash = verify_package()
    protocol, bindings = plan(args.profile, args.refit_reference, package_hash)
    with run_lock(directory):
        saved = directory / "PROTOCOL.json"
        if saved.exists():
            if read(saved) != protocol:
                raise ValueError("Run protocol changed. Use the same command or a new run ID.")
        else:
            write_json(saved, protocol)
        work = []
        for dataset in protocol["datasets"]:
            for outer in range(protocol["folds_per_dataset"]):
                output, _ = fold_paths(directory, dataset, outer)
                if not output.is_file():
                    work.append((dataset, outer, bindings["datasets"][dataset]["folds"][outer]))
        status = statuses(directory, protocol)
        print(f"{status['completed_folds']}/{status['planned_folds']} folds already complete", flush=True)
        if work:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = {executor.submit(execute_fold, directory, name, i, binding,
                                           bindings["archive_cache_mb"], args.refit_reference,
                                           args.profile == "smoke"): (name, i)
                           for name, i, binding in work}
                for future in as_completed(futures):
                    name, outer = futures[future]
                    ok = future.result()
                    state = "COMPLETED" if ok else "FAILED"
                    print(f"{name} outer={outer} {state}", flush=True)
        status = statuses(directory, protocol)
        write_json(directory / "STATUS.json", status)
        if status["completed_folds"] == status["planned_folds"]:
            from reporting import report
            report(directory, protocol)
            print(directory / "results", flush=True)
            return 0
        print(json.dumps(status), flush=True)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("run")
    launch.add_argument("--run-id", required=True)
    launch.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    launch.add_argument("--profile", choices=("full", "smoke"), default="full")
    launch.add_argument("--refit-reference", action="store_true")
    status = sub.add_parser("status")
    status.add_argument("--run-id", required=True)
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.command == "verify":
        print("Manifest SHA-256:", verify_package())
        return 0
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", args.run_id):
        parser.error("run-id must contain only letters, numbers, underscores and hyphens")
    directory = ROOT / "outputs" / args.run_id
    if args.command == "status":
        print(json.dumps(statuses(directory, read(directory / "PROTOCOL.json")), indent=2))
        return 0
    if args.workers < 1:
        parser.error("workers must be at least 1")
    return run(args, directory)


if __name__ == "__main__":
    raise SystemExit(main())
