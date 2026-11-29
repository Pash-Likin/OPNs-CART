"""Paired OPNs/CART evaluation with frozen cohorts and ACC/F1 reporting."""
from pathlib import Path
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from variants import VARIANTS, TrialModel, replay
from baselines import BASELINES, ELC_PLANE_BUDGET, EXTERNAL_BASELINES, PYTHON_BASELINES, BaselineModel
from external_models import fit_predict_external
from backend_runtime import identity as backend_identity
from cohorts import load_cohort, import_cohort
from metrics import classification_metrics
from treatments import BUDGET, SLOT_COEFFICIENT, STRUCTURE, TREATMENTS, node_quotas, treatment_model

QUICK_DATASETS = ["pmlb_appendicitis"]
CORE_VARIANTS = ["original", "cached_exact", "fast_exact", "light", "matching2", "matching2_light"]
STUDY_VARIANTS = ["fast_exact", "cart_gini", "cart_ccp", "cart_elc", "shape2cart", "odt"]
PRESET_VARIANTS = {
    "study": STUDY_VARIANTS,
    "structure": ["fast_exact", *STRUCTURE],
    "budget": ["fast_exact", *BUDGET],
    "capacity": ["fast_exact", "cart_gini", "cart_gini_capacity", "cart_gini_pair"],
    "core": CORE_VARIANTS,
    "quick": ["fast_exact", "cart_gini", "cart_ccp", "shape2cart"],
    "all": [*VARIANTS, *BASELINES, *TREATMENTS],
}
FIXED = {"max_depth": 5, "min_samples_leaf": 5, "c_param": 2, "rho_param": 0.5}
BASELINE_FIXED = {
    "cart_gini": {"max_depth": 5, "min_samples_leaf": 5, "ccp_alpha": 0},
    "cart_ccp": {"max_depth": 5, "min_samples_leaf": 5, "ccp_alpha": 0.01},
    "cart_elc": {"max_depth": 5, "combinations": 2, "min_samples_leaf": 5,
                 "plane_budget_per_node": ELC_PLANE_BUDGET},
    "cart_gini_capacity": {"max_depth": 10, "min_samples_leaf": 5, "ccp_alpha": 0},
    "cart_gini_pair": {"max_depth": 5, "min_samples_leaf": 5, "ccp_alpha": 0},
    "shape2cart": {"max_depth": 5, "min_samples_leaf": 5, "pairwise_candidates": 1.0,
                   "inner_max_depth": 3, "inner_max_leaf_nodes": 8},
    "odt": {"max_depth": 5, "min_samples_leaf": 5, "lambda": "log", "projection_model": "PPR", "numProj": 3},
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_package():
    manifest = read(ROOT / "MANIFEST.json")
    for relative, expected in manifest["files"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Package file changed: {relative}")
    return sha(ROOT / "MANIFEST.json")


def runtime_code_hashes(manifest):
    return {relative: expected for relative, expected in manifest["files"].items()
            if relative.endswith((".py", ".R", ".cpp", ".h"))
            and not relative.startswith("vendor/cart_elc/lib/")}


def verify_run_code(protocol):
    manifest_path = ROOT / "MANIFEST.json"
    current_manifest = read(manifest_path)
    expected_code = protocol["runtime_code_sha256"]
    if sha(manifest_path) != protocol["package_manifest_sha256"]:
        compatible_manifests = {
            "b8177036a7409c1afe4bcae0c20e8329cbaa309d808707f84f1f48bb2454524b": "V4_ORIGINAL_MANIFEST.json",
            "791717909b4e337794bd3fd95c2ac896104ed734f11c1c7549f12ec76d5f63c8": "V3_ORIGINAL_MANIFEST.json",
            "612e5a01c670176af5571146b8bd291ee10d139871a9d5331e91288d0a513747": "V3_PATCHED_MANIFEST.json",
        }
        original_hash = protocol["package_manifest_sha256"]
        if original_hash not in compatible_manifests:
            raise RuntimeError("Frozen package manifest has no compatible code correction")
        original_path = ROOT / "compatibility" / compatible_manifests[original_hash]
        if sha(original_path) != original_hash:
            raise RuntimeError("Compatibility manifest identity differs")
        original_manifest = read(original_path)
        if expected_code != runtime_code_hashes(original_manifest):
            raise RuntimeError("Original runtime code binding differs")
        for relative, expected in original_manifest["files"].items():
            if relative.startswith(("data/", "cohorts/", "protocol/", "vendor/", "environment/")):
                if current_manifest["files"].get(relative) != expected:
                    raise RuntimeError(f"Compatibility update changed an experiment input: {relative}")
        expected_code = runtime_code_hashes(current_manifest)
    for relative, expected in expected_code.items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"Frozen runtime code changed: {relative}")
    if protocol.get("backend_identity") is not None and backend_identity() != protocol["backend_identity"]:
        raise RuntimeError("Native baseline runtime binding changed")


def load_splits():
    with gzip.open(ROOT / "protocol/SPLITS.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)



def environment():
    return {"python": sys.version, "platform": sys.platform,
            "machine": platform.machine(), "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(), "physical_cpu_count": psutil.cpu_count(logical=False),
            "cpu_affinity": psutil.Process().cpu_affinity() if hasattr(psutil.Process(), "cpu_affinity") else None,
            "numeric_thread_limit": 1,
            "packages": {name: importlib.metadata.version(name)
                         for name in ("numpy", "psutil", "threadpoolctl", "scipy", "scikit-learn", "pandas", "joblib")}}


def archive_job_files(folder, names, history_name):
    folder = Path(folder)
    sources = [folder / name for name in names if (folder / name).exists()]
    if not sources:
        return
    destination = folder / history_name / str(time.time_ns())
    output_root = (ROOT / "outputs").resolve()
    for source in sources:
        target = destination / source.name
        if not source.resolve().is_relative_to(output_root) or not target.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Checkpoint archive is outside the intended output directory")
    destination.mkdir(parents=True)
    for source in sources:
        source.rename(destination / source.name)


def clean_backend_work(fit_folder):
    fit_root = fit_folder.resolve()
    work_roots = [(ROOT / name).resolve() for name in ("outputs", "runtime/tmp")]
    if fit_folder.is_symlink() or not any(
            fit_root != root and fit_root.is_relative_to(root) for root in work_roots):
        return
    for scratch in fit_folder.glob("backend_*"):
        if scratch.is_dir() and not scratch.is_symlink() and scratch.resolve().parent == fit_root:
            shutil.rmtree(scratch, ignore_errors=True)


def fit_one(folder, protocol, binding, X, y, train, evaluation, retry_failed, retry_token=None):
    folder.mkdir(parents=True, exist_ok=True)
    clean_backend_work(folder)
    checkpoint = folder / "fit.json"
    if checkpoint.exists():
        previous = read(checkpoint)
        if previous["binding"] != binding:
            raise ValueError("Checkpoint binding changed")
        if previous["status"] == "COMPLETED":
            for name, expected in previous["file_hashes"].items():
                if sha(folder / name) != expected:
                    raise ValueError(f"Checkpoint artifact changed: {folder / name}")
            return previous
        if not retry_failed:
            return previous
        if retry_token is not None and previous.get("retry_execution_token") == retry_token:
            return previous
        archive_job_files(folder, [path.name for path in folder.iterdir() if path.is_file()], "attempt_history")
    finished = threading.Event()
    process = psutil.Process()
    started = time.perf_counter()
    limit = protocol["final_seconds"] if binding["stage"] == "final" else protocol["inner_seconds"]
    resources = {"peak_process_RSS_bytes": process.memory_info().rss,
                 "rss_scope": "worker plus recursive child processes", "sampling_interval_seconds": 0.25}
    write(folder / "STARTED.json", {"binding": binding, "started_unix": time.time()})

    def monitor():
        while not finished.wait(0.25):
            rss = 0
            for member in [process, *process.children(recursive=True)]:
                try:
                    rss += member.memory_info().rss
                except psutil.Error:
                    continue
            resources["peak_process_RSS_bytes"] = max(resources["peak_process_RSS_bytes"], rss)
            reason = None
            if time.perf_counter() - started > limit:
                reason = "TIMEOUT"
            if rss > protocol["rss_gb"] * 1024 ** 3:
                reason = "MEMORY_LIMIT"
            if reason:
                children = process.children(recursive=True)
                for child in children:
                    try:
                        child.kill()
                    except psutil.Error:
                        continue
                psutil.wait_procs(children, timeout=2)
                clean_backend_work(folder)
                write(checkpoint, {"status": reason, "binding": binding,
                                   "retry_execution_token": retry_token,
                                   "elapsed_seconds": time.perf_counter() - started,
                                   "resources": resources, "file_hashes": {}})
                os._exit(124)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        with threadpool_limits(limits=1):
            fit_started = time.perf_counter()
            cpu_started = time.process_time()
            if binding["variant"] in EXTERNAL_BASELINES:
                predictions, probabilities, metadata, timing, native_artifacts = fit_predict_external(
                    binding["variant"], binding["parameters"], binding["seed"],
                    X[train], y[train], X[evaluation], folder, limit)
                channels = None
                result = {"status": "COMPLETED", "binding": binding, **timing,
                          "replay_seconds": None, "complexity": metadata}
                prediction_classes = np.unique(y[train])
            else:
                if binding["variant"] in PYTHON_BASELINES:
                    model = BaselineModel(binding["variant"], binding["seed"], **binding["parameters"])
                elif binding["variant"] in TREATMENTS:
                    model = treatment_model(binding["variant"], binding["seed"], protocol["cache_mb"],
                                            binding["parameters"])
                else:
                    model = TrialModel(binding["variant"], binding["seed"], protocol["cache_mb"], **binding["parameters"])
                model.fit(X[train], y[train])
                fit_seconds = time.perf_counter() - fit_started
                fit_cpu = time.process_time() - cpu_started
                channels = model.predict_channels(X[evaluation])
                probabilities = channels.mean(axis=-1)
                predictions = model.classes_[probabilities.argmax(axis=1)]
                data = model.json()
                replay_started = time.perf_counter()
                restored, realized_regions = replay(data, X[evaluation], measure_regions=True)
                np.testing.assert_array_equal(restored, channels)
                replay_seconds = time.perf_counter() - replay_started
                write(folder / "model.json", data)
                def complexity(node):
                    if node.is_leaf:
                        return 1, 1, node.depth
                    left = complexity(node.left_child)
                    right = complexity(node.right_child)
                    return 1 + left[0] + right[0], left[1] + right[1], max(left[2], right[2])
                roots = getattr(model.tree, "roots", [model.tree.root])
                component_stats = [complexity(root) for root in roots]
                nodes, leaves, depths = zip(*component_stats)
                depth = max(depths)
                result = {"status": "COMPLETED", "binding": binding,
                          "fit_seconds": fit_seconds, "fit_cpu_seconds": fit_cpu,
                          "fit_timing_scope": "training-fold preprocessing plus model construction and fit",
                          "replay_seconds": replay_seconds,
                          "complexity": {"nodes": sum(nodes), "leaves": sum(leaves), "depth": depth,
                                         "component_trees": len(roots),
                                         "bank_pairs": sum(c.kind == "pair" for c in model.bank.candidates),
                                         "evaluation_leaf_pairs": realized_regions,
                                         "threshold_count_unit": ("shared_breakpoints" if binding["variant"] == "shared_threshold"
                                                                  else "scan_breakpoints") if binding["variant"] not in BASELINES else None,
                                         "attempted_search_nodes": len(data["candidate_log"]) if binding["variant"] not in BASELINES else None,
                                         **getattr(model.tree, "boundary_counts_", {}),
                                         "pair_candidates_evaluated": sum(
                                             data["bank"][candidate]["kind"] != "axis"
                                             for node in data["candidate_log"] for candidate in node
                                         ) if binding["variant"] not in BASELINES else None,
                                         "node_candidates_evaluated": None if binding["variant"] in BASELINES else sum(map(len, model.tree.candidate_log_)),
                                         "threshold_evaluations": data["search_counters"]["threshold_evaluations"],
                                         "cache_hits": data["cache_hits"], "cache_misses": data["cache_misses"],
                                         "peak_cache_bytes": data["peak_cache_bytes"]}}
                if binding["variant"] == "fast_exact" or binding["variant"] in BUDGET:
                    parameters = binding["parameters"]
                    axis_slots, pair_slots = node_quotas(
                        X.shape[1], result["complexity"]["bank_pairs"], parameters["c_param"], parameters["rho_param"]
                    )
                    result["complexity"].update(configured_axis_slots=axis_slots, configured_pair_slots=pair_slots)
                prediction_classes = model.classes_
            scores, _ = classification_metrics(y[evaluation], predictions, prediction_classes)
            result.update(scores)
            arrays = {"evaluation_indices": evaluation, "y_true": y[evaluation],
                      "prediction": predictions, "classes": prediction_classes}
            if probabilities is not None:
                arrays["probability"] = probabilities
            if channels is not None:
                arrays["spectral_channels"] = channels
            temporary = folder / "predictions.tmp.npz"
            np.savez_compressed(temporary, **arrays)
            temporary.replace(folder / "predictions.npz")
    except subprocess.TimeoutExpired:
        result = {"status": "TIMEOUT", "binding": binding, "traceback": traceback.format_exc()}
    except Exception:
        result = {"status": "FAILED", "binding": binding, "traceback": traceback.format_exc()}
    finally:
        finished.set()
        watcher.join()
    resources["peak_process_RSS_bytes"] = max(resources["peak_process_RSS_bytes"], process.memory_info().rss)
    result.update(elapsed_seconds=time.perf_counter() - started, resources=resources,
                  retry_execution_token=retry_token)
    artifact_names = ["predictions.npz", "model.json"]
    if result["status"] == "COMPLETED" and binding["variant"] in EXTERNAL_BASELINES:
        artifact_names += native_artifacts
    result["file_hashes"] = {name: sha(folder / name) for name in artifact_names
                             if result["status"] == "COMPLETED" and (folder / name).exists()}
    write(checkpoint, result)
    return result


def execute_job(run, dataset, variant, outer, retry_failed, retry_token=None):
    protocol = read(run / "PROTOCOL.json")
    if environment() != read(run / "ENVIRONMENT.json"):
        raise ValueError("Execution environment differs from the prepared run")
    verify_run_code(protocol)
    split_path = run / "splits" / f"{dataset}.json.gz"
    if sha(split_path) != protocol["splits_sha256"][dataset]:
        raise ValueError("Frozen split file changed")
    with gzip.open(split_path, "rt", encoding="utf-8") as stream:
        fold = json.load(stream)[outer]
    data_path = ROOT / protocol["data_files"][dataset]
    if sha(data_path) != protocol["dataset_metadata"][dataset]["sha256"]:
        raise ValueError("Frozen dataset changed")
    with np.load(data_path, allow_pickle=False) as archive:
        X, y = archive["X"], archive["y"]
    folder = run / "runs" / dataset / variant / f"outer_{outer}"
    configurations = protocol["variant_configurations"][variant]
    seed_base = protocol["model_seed_bases"][fold["repeat"]] + fold["outer_fold"] * 100
    records = []
    skipped_inner_fits = 0
    candidates = []
    for configuration, parameters in enumerate(configurations):
        inner_scores = []
        if protocol["profile"] == "retuned":
            for inner, split in enumerate(fold["inner"]):
                binding = {"protocol_sha256": sha(run / "PROTOCOL.json"), "dataset": dataset,
                           "variant": variant, "outer": outer, "configuration": configuration,
                           "stage": "inner", "inner": inner, "seed": seed_base + inner,
                           "parameters": parameters}
                result = fit_one(folder / f"inner_c{configuration}_f{inner}", protocol, binding, X, y,
                                 np.array(split["train"]), np.array(split["validation"]), retry_failed, retry_token)
                records.append(result)
                if result["status"] != "COMPLETED":
                    skipped_inner_fits += len(fold["inner"]) - inner - 1
                    break
                inner_scores.append(result[protocol["selection_metric"]])
            if len(inner_scores) != len(fold["inner"]):
                continue
        candidates.append((configuration, float(np.mean(inner_scores)) if inner_scores else None))
    selection = None
    if candidates:
        selection = candidates[0]
        for candidate in candidates[1:]:
            if candidate[1] > selection[1] + 1e-12:
                selection = candidate
    if selection is None:
        result = {"status": "NO_VALID_CONFIGURATION"}
    else:
        configuration = selection[0]
        binding = {"protocol_sha256": sha(run / "PROTOCOL.json"), "dataset": dataset,
                   "variant": variant, "outer": outer, "configuration": configuration,
                   "stage": "final", "inner": None, "seed": seed_base + 99,
                   "parameters": configurations[configuration]}
        final = fit_one(folder / "final", protocol, binding, X, y,
                        np.array(fold["train"]), np.array(fold["test"]), retry_failed, retry_token)
        result = {"status": final["status"], "selected_configuration": configuration,
                  "inner_selection_score": selection[1], "selection_metric": protocol["selection_metric"], "final": final}
    result.update(dataset=dataset, variant=variant, outer=outer, repeat=fold["repeat"],
                  outer_fold=fold["outer_fold"], protocol_sha256=sha(run / "PROTOCOL.json"),
                  total_inner_fit_seconds=sum(record.get("fit_seconds", 0) for record in records),
                  inner_fit_attempts=len(records),
                  skipped_inner_fits=skipped_inner_fits,
                  planned_inner_fits=len(records) + skipped_inner_fits,
                  failed_inner_fits=sum(record["status"] != "COMPLETED" for record in records),
                  inner_status_counts=dict(Counter(record["status"] for record in records)),
                  inner_unsuccessful_elapsed_seconds=sum(record.get("elapsed_seconds", 0)
                                                         for record in records if record["status"] != "COMPLETED"),
                  eligible_configurations=[configuration for configuration, _ in candidates],
                  valid_configurations=len(candidates),
                  planned_configurations=len(configurations),
                  inner_attempt_elapsed_seconds=sum(record.get("elapsed_seconds", 0) for record in records))
    write(folder / "JOB.json", result)
    return result


def launch_job(run, dataset, variant, outer, retry_failed, stop_event=None):
    folder = run / "runs" / dataset / variant / f"outer_{outer}"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "JOB.json"
    protocol = read(run / "PROTOCOL.json")
    if checkpoint.exists():
        result = read(checkpoint)
        if result["protocol_sha256"] != sha(run / "PROTOCOL.json"):
            raise ValueError("Job protocol binding changed")
        if result["status"] == "COMPLETED":
            final = result["final"]
            for name, expected in final["file_hashes"].items():
                if sha(folder / "final" / name) != expected:
                    raise ValueError(f"Completed checkpoint artifact changed: {folder / 'final' / name}")
            incomplete_inner = False
            if retry_failed and protocol["profile"] == "retuned":
                inner_paths = [folder / f"inner_c{configuration}_f{inner}" / "fit.json"
                               for configuration in range(len(protocol["variant_configurations"][variant]))
                               for inner in range(2)]
                incomplete_inner = any(not path.exists() or read(path)["status"] != "COMPLETED"
                                       for path in inner_paths)
            if not incomplete_inner:
                return result
        if not retry_failed:
            return result
        archive_job_files(folder, ["JOB.json", "final"], "selection_history")
    maximum_attempts = len(protocol["variant_configurations"][variant]) * 2 + 3
    retry_token = str(time.time_ns()) if retry_failed else None
    for attempt in range(maximum_attempts):
        if stop_event is not None and stop_event.is_set():
            return {"status": "INTERRUPTED", "dataset": dataset, "variant": variant, "outer": outer}
        command = [sys.executable, "-B", str(ROOT / "run.py"), "_job", "--run-id", run.name,
                   "--dataset", dataset, "--variant", variant, "--outer", str(outer)]
        if retry_failed:
            command.extend(["--retry-failed", "--retry-token", retry_token])
        with (folder / f"process_{time.time_ns()}.log").open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=stream, cwd=ROOT)
            if stop_event is not None and stop_event.is_set():
                process.terminate()
            process.wait()
        if process.returncode != 0:
            for fit_folder in [folder / "final", *folder.glob("inner_c*_f*")]:
                clean_backend_work(fit_folder)
        if stop_event is not None and stop_event.is_set():
            return {"status": "INTERRUPTED", "dataset": dataset, "variant": variant, "outer": outer}
        if process.returncode == 0 and checkpoint.exists():
            return read(checkpoint)
        if process.returncode != 124:
            break
    result = {"status": "PROCESS_FAILED", "dataset": dataset, "variant": variant, "outer": outer,
              "protocol_sha256": sha(run / "PROTOCOL.json"), "returncode": process.returncode}
    write(checkpoint, result)
    return result


def summarize(run):
    from reporting import summarize_directory
    return summarize_directory(run)


def run_experiment(args):
    if not args.run_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.run_id):
        raise ValueError("run-id accepts letters, digits, underscores and hyphens")
    package_hash = verify_package()
    run = ROOT / "outputs" / args.run_id
    if args.resume:
        protocol = read(run / "PROTOCOL.json")
        if read(run / "ENVIRONMENT.json") != environment():
            raise ValueError("Resume package or environment binding changed")
        verify_run_code(protocol)
        if args.workers != protocol["workers_initial"]:
            raise ValueError("Resume with the same worker count to preserve the timing protocol")
    else:
        if run.exists():
            raise ValueError("Run exists. Use --resume or choose another run-id")
        cohort = load_cohort(args.cohort)
        metadata = cohort["dataset_metadata"]
        datasets = args.datasets.split(",") if args.datasets else QUICK_DATASETS if args.preset == "quick" else list(metadata)
        variants = args.variants.split(",") if args.variants else PRESET_VARIANTS[args.preset]
        if len(set(datasets)) != len(datasets) or len(set(variants)) != len(variants):
            raise ValueError("Duplicate dataset or variant")
        if not set(datasets) <= set(metadata) or not set(variants) <= set(VARIANTS) | set(BASELINES) | set(TREATMENTS):
            raise ValueError("Unknown dataset or variant")
        original_protocol = read(ROOT / "protocol/SOURCE_PROTOCOL.json")
        baseline_menus = read(ROOT / "protocol/BASELINE_MENUS.json")
        configurations = {}
        for variant in variants:
            if variant in BASELINES:
                configurations[variant] = baseline_menus[variant] if args.profile == "retuned" else [BASELINE_FIXED[variant]]
            else:
                menu = original_protocol["parameter_menu"] if args.profile == "retuned" else [FIXED]
                configurations[variant] = [
                    {**params,
                     "min_samples_leaf": max(3, params["min_samples_leaf"]),
                     "c_param": SLOT_COEFFICIENT.get(variant, params["c_param"])}
                    for params in menu
                ]
        repeats = args.repeats if args.repeats is not None else 1 if args.preset == "quick" else 5
        if repeats not in range(1, 6):
            raise ValueError("repeats must be between 1 and 5")
        reference = args.reference or ("original" if "original" in variants else "fast_exact" if "fast_exact" in variants else variants[0])
        if reference not in variants:
            raise ValueError("Reference variant must be included")
        needs_elc = "cart_elc" in variants
        native_identity = backend_identity() if needs_elc or "odt" in variants else None
        if needs_elc and native_identity["elc_mode"] != "timed_cli":
            raise RuntimeError("CART-ELC requires the rebuilt Linux backend. Run setup_backends.py first.")
        runtime_code = runtime_code_hashes(read(ROOT / "MANIFEST.json"))
        protocol = {"schema": "pairing_trials_audited", "profile": args.profile, "preset": args.preset, "datasets": datasets,
                    "split_view": cohort.get("view", "audited"),
                    "variants": variants, "repeats": repeats, "variant_configurations": configurations,
                    "selection_metric": args.selection_metric,
                    "reported_metrics": ["accuracy", "macro_f1", "weighted_f1"],
                    "reference_variant": reference, "cohort": args.cohort,
                    "cohort_role": cohort["role"], "cohort_binding": cohort["binding"],
                    "data_files": {name: cohort["data_files"][name] for name in datasets},
                    "dataset_metadata": {name: metadata[name] for name in datasets},
                    "model_seed_bases": original_protocol["model_seed_bases"],
                    "package_manifest_sha256": package_hash, "cache_mb": args.cache_mb,
                    "runtime_code_sha256": runtime_code, "backend_identity": native_identity,
                    "inner_seconds": args.inner_seconds, "final_seconds": args.final_seconds,
                    "rss_gb": args.rss_gb, "workers_initial": args.workers,
                    "numeric_threads_per_worker": 1,
                    "independent_confirmation_established": False,
                    "maximum_fit_operations": len(datasets) * repeats * 3 * sum(2 * len(menu) + 1 if args.profile == "retuned" else 1 for menu in configurations.values()),
                    "planned_jobs": len(datasets) * len(variants) * repeats * 3}
        run.mkdir(parents=True)
        (run / "splits").mkdir()
        protocol["splits_sha256"] = {}
        for dataset in datasets:
            if "splits" in cohort:
                task_splits = cohort["splits"][dataset]
            else:
                with gzip.open(ROOT / cohort["split_files"][dataset], "rt", encoding="utf-8") as stream:
                    task_splits = json.load(stream)
            path = run / "splits" / f"{dataset}.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                json.dump(task_splits[:repeats * 3], stream, separators=(",", ":"))
            protocol["splits_sha256"][dataset] = sha(path)
        write(run / "PROTOCOL.json", protocol)
        write(run / "ENVIRONMENT.json", environment())
        del cohort
    lock = run / "RUNNING.lock"
    if lock.exists():
        owner = read(lock)
        try:
            active = abs(psutil.Process(owner["pid"]).create_time() - owner["created_unix"]) < 1
        except psutil.Error:
            active = False
        if active:
            raise RuntimeError(f"Run is active in process {owner['pid']}")
        lock.unlink()
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, json.dumps({"pid": os.getpid(), "created_unix": psutil.Process().create_time()}).encode())
    os.close(descriptor)
    started = time.time()
    with (run / "EXECUTIONS.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"started_unix": started, "workers": args.workers,
                                 "resume": args.resume, "numeric_threads_per_worker": 1,
                                 "package_manifest_sha256_at_execution": package_hash,
                                 "frozen_package_manifest_sha256": protocol["package_manifest_sha256"]}) + "\n")
    try:
        jobs = [(dataset, variant, outer) for dataset in protocol["datasets"]
                for outer in range(protocol["repeats"] * 3) for variant in protocol["variants"]]
        print(f"Run {run.name}: {len(jobs)} outer jobs; {args.workers} workers", flush=True)
        observed = []
        stop_event = threading.Event()
        executor = ThreadPoolExecutor(max_workers=args.workers)
        futures = []
        try:
            futures = [executor.submit(launch_job, run, *job, args.retry_failed, stop_event) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                observed.append(result)
                counts = {status: sum(record["status"] == status for record in observed)
                          for status in sorted({record["status"] for record in observed})}
                write(run / "STATUS.json", {"status": "RUNNING", "processed": len(observed),
                                             "planned": len(jobs), "counts": counts,
                                             "elapsed_seconds": time.time() - started})
                print(f"{len(observed)}/{len(jobs)} {result['dataset']} {result['variant']} outer={result['outer']} {result['status']}", flush=True)
        except BaseException as error:
            stop_event.set()
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            children = psutil.Process().children(recursive=True)
            for child in children:
                try:
                    child.terminate()
                except psutil.Error:
                    continue
            _, remaining = psutil.wait_procs(children, timeout=3)
            for child in remaining:
                try:
                    child.kill()
                except psutil.Error:
                    continue
            psutil.wait_procs(remaining, timeout=3)
            status = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "ERROR"
            write(run / "STATUS.json", {"status": status, "processed": len(observed),
                                       "planned": len(jobs), "elapsed_seconds": time.time() - started,
                                       "traceback": traceback.format_exc()})
            if isinstance(error, KeyboardInterrupt):
                print("INTERRUPTED. Resume this run using --resume.", flush=True)
                return 130
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        report = summarize(run)
        complete = report["status_counts"].get("COMPLETED", 0) == len(jobs)
        mismatch = report["equivalence_mismatches"] > 0
        status = "EQUIVALENCE_MISMATCH" if mismatch else "COMPLETE" if complete else "INCOMPLETE"
        write(run / "STATUS.json", {"status": status, "processed": len(observed), "workers": args.workers,
                                     "planned": len(jobs), "elapsed_seconds": time.time() - started})
        print(f"{status}. Results: {run / 'results'}", flush=True)
        return 0 if complete and not mismatch else 2
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    run = sub.add_parser("run")
    run.add_argument("--run-id", required=True)
    run.add_argument("--preset", choices=tuple(PRESET_VARIANTS), default="study")
    run.add_argument("--cohort", default="paper24_grouped")
    run.add_argument("--selection-metric", choices=("accuracy", "macro_f1"), default="macro_f1")
    run.add_argument("--reference")
    run.add_argument("--profile", choices=("fixed", "retuned"), default="retuned")
    run.add_argument("--datasets")
    run.add_argument("--variants", help="Comma-separated names")
    run.add_argument("--repeats", type=int)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--cache-mb", type=float, default=64)
    run.add_argument("--inner-seconds", type=float, default=600)
    run.add_argument("--final-seconds", type=float, default=3600)
    run.add_argument("--rss-gb", type=float, default=2)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    cohort_parser = sub.add_parser("import-cohort")
    cohort_parser.add_argument("--manifest", required=True)
    cohort_parser.add_argument("--cohort", required=True)
    cohort_parser.add_argument("--view", choices=("audited", "strictgroups"), default="strictgroups")
    for command in ("status", "summarize"):
        child = sub.add_parser(command)
        child.add_argument("--run-id", required=True)
    worker = sub.add_parser("_job")
    worker.add_argument("--run-id", required=True)
    worker.add_argument("--dataset", required=True)
    worker.add_argument("--variant", required=True)
    worker.add_argument("--outer", required=True, type=int)
    worker.add_argument("--retry-failed", action="store_true")
    worker.add_argument("--retry-token")
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps({"manifest_sha256": verify_package(), "environment": environment(),
                          "datasets": len(load_cohort("paper24_grouped")["dataset_metadata"]),
                          "variants": PRESET_VARIANTS["all"],
                          "cohorts": [path.name for path in sorted((ROOT / "cohorts").glob("*"))
                                      if (path / "COHORT.json").exists()]}, ensure_ascii=False, indent=2))
        return 0
    if args.command == "import-cohort":
        print(json.dumps(import_cohort(args.manifest, args.cohort, args.view), ensure_ascii=False, indent=2))
        return 0
    if args.command == "run":
        if args.workers < 1 or min(args.inner_seconds, args.final_seconds, args.rss_gb) <= 0 or args.cache_mb < 0:
            parser.error("workers and resource limits must be positive; cache-mb must be nonnegative")
        return run_experiment(args)
    if args.command == "_job":
        execute_job(ROOT / "outputs" / args.run_id, args.dataset, args.variant, args.outer, args.retry_failed, args.retry_token)
        return 0
    run_path = ROOT / "outputs" / args.run_id
    report = read(run_path / "STATUS.json") if args.command == "status" else summarize(run_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
