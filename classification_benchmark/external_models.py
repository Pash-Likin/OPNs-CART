"""CART-ELC, Shape2CART and ODT backends with common fold-local metrics."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import joblib
import numpy as np
from backend_runtime import ROOT, configuration, backend_environment
from opns_native_ensemble.preprocessing import NativeOPNsPreprocessor

from baselines import ELC_PLANE_BUDGET


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def native_process(command, environment, log, timeout):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with Path(log).open("w", encoding="utf-8") as stream:
        subprocess.run(list(map(str, command)), env=environment, stdout=stream, stderr=stream,
                       check=True, timeout=timeout, creationflags=flags)


def tree_complexity(native, max_depth):
    fields = (native.get("nodes"), native.get("leaves"), native.get("depth"))
    if any(type(value) not in (int, float) or not np.isfinite(value) or int(value) != value for value in fields):
        raise RuntimeError("Missing native node, leaf or zero-based depth counts; rebuild the backend")
    nodes, leaves, depth = map(int, fields)
    if leaves < 1 or nodes != 2 * leaves - 1 or not 0 <= depth <= max_depth or (depth == 0) != (nodes == 1):
        raise RuntimeError(f"Inconsistent native tree complexity: {fields}")
    return {"nodes": nodes, "leaves": leaves, "depth": depth, "component_trees": 1}


def fit_predict_external(variant, parameters, seed, X, y, Q, folder, timeout):
    folder = Path(folder)
    classes, encoded = np.unique(y, return_inverse=True)
    preprocessor = NativeOPNsPreprocessor()
    start = time.perf_counter()
    cpu_start = time.process_time()
    values, _ = preprocessor.fit_transform(X)
    preprocessing_seconds = time.perf_counter() - start
    preprocessing_cpu = time.process_time() - cpu_start
    queries, _ = preprocessor.transform(Q)
    preprocessing = {"medians": preprocessor.medians_.tolist(),
                     "means": preprocessor.means_.tolist(), "stds": preprocessor.stds_.tolist()}
    metadata = {"nodes": None, "leaves": None, "depth": None, "bank_pairs": None,
                "node_candidates_evaluated": None, "threshold_evaluations": None,
                "cache_hits": 0, "cache_misses": 0, "peak_cache_bytes": 0,
                "native_predict_proba": False}
    probability = None
    if variant == "shape2cart":
        proportion = parameters["pairwise_candidates"]
        if type(proportion) is not float or not 0.0 < proportion <= 1.0:
            raise ValueError("Shape2CART pairwise_candidates must be a float proportion such as 1.0")
        sys.path.insert(0, str(ROOT / "vendor/shape_cart"))
        from src.ShapeCARTClassifier import ShapeCARTClassifier
        start = time.perf_counter()
        cpu_start = time.process_time()
        model = ShapeCARTClassifier(criterion="gini", k=2, use_tao=False,
                                    random_state=seed, **parameters)
        model.fit(values, encoded)
        native_fit_seconds = time.perf_counter() - start
        native_fit_cpu = time.process_time() - cpu_start
        prediction = np.asarray(model.predict(queries), dtype=int)
        joblib.dump(model, folder / "model.joblib", compress=3)
        restored = joblib.load(folder / "model.joblib")
        np.testing.assert_array_equal(prediction, restored.predict(queries))
        metadata.update(nodes=len(model.nodes), leaves=int(model.n_leaves), depth=int(max(model.depths)),
                        actual_pairwise_candidates=model.pairwise_candidates,
                        native_model_reload_verified=True, backend="archived ShapeCARTClassifier",
                        fit_timing_scope="training-fold preprocessing plus native model construction and fit")
        artifacts = ["model.joblib"]
    else:
        runtime = configuration()
        environment = backend_environment(runtime)
        with tempfile.TemporaryDirectory(prefix="backend_", dir=folder) as temporary:
            work = Path(temporary)
            if variant == "cart_elc":
                plane_budget = parameters.get("plane_budget_per_node")
                if type(plane_budget) is not int or plane_budget != ELC_PLANE_BUDGET:
                    raise ValueError(f"CART-ELC requires a per-node plane budget of {ELC_PLANE_BUDGET}")
                if runtime["elc_mode"] != "timed_cli":
                    raise RuntimeError("CART-ELC requires the rebuilt timed CLI")
                min_leaf = parameters["min_samples_leaf"]
                input_path = work / "input.bin"
                with input_path.open("wb") as stream:
                    np.asarray([len(values), values.shape[1], len(queries)], dtype="<i4").tofile(stream)
                    np.ascontiguousarray(values, dtype="<f4").tofile(stream)
                    np.ascontiguousarray(encoded, dtype="<i4").tofile(stream)
                    np.ascontiguousarray(queries, dtype="<f4").tofile(stream)
                command = [runtime["elc"], input_path, work / "prediction.bin", work / "model.dot",
                           parameters["max_depth"], parameters["combinations"], 1, work / "native_timing.json",
                           min_leaf, plane_budget, seed]
                operation_start = time.perf_counter()
                native_process(command, environment, folder / "backend.log", timeout)
                native_operation = time.perf_counter() - operation_start
                prediction = np.fromfile(work / "prediction.bin", dtype="<i4")
                timing = json.loads((work / "native_timing.json").read_text(encoding="utf-8"))
                if timing.get("min_samples_leaf") != min_leaf:
                    raise RuntimeError("CART-ELC backend did not confirm min_samples_leaf; rebuild with setup_backends.py")
                if timing.get("plane_budget_per_node") != plane_budget:
                    raise RuntimeError("CART-ELC backend did not confirm the plane budget; rebuild with setup_backends.py")
                candidates = timing["plane_candidates_evaluated"]
                search_nodes = timing["elc_search_nodes"]
                limited_nodes = timing["elc_budget_limited_nodes"]
                if not 0 <= limited_nodes <= search_nodes or not 0 <= candidates <= search_nodes * plane_budget:
                    raise RuntimeError("CART-ELC backend reported inconsistent search counts")
                metadata.update(tree_complexity(timing, parameters["max_depth"]),
                                plane_budget_per_node=plane_budget, plane_candidates_evaluated=candidates,
                                elc_search_nodes=search_nodes, elc_budget_limited_nodes=limited_nodes)
                native_fit_seconds = timing["fit_seconds"]
                native_fit_cpu = timing["fit_cpu_seconds"]
                timing_scope = "training-fold preprocessing plus native model construction and fit"
                shutil.copyfile(work / "model.dot", folder / "model.dot")
                metadata.update(backend="ELCClassifier", source_threads_setting=1,
                                selected_combinations=parameters["combinations"],
                                source_thread_note="Sequential candidate evaluation in the revised timed CLI",
                                native_model_reload_verified=False,
                                model_export_format="native DOT",
                                fit_timing_scope=timing_scope, native_operation_seconds=native_operation,
                                native_timing=timing)
                artifacts = ["model.dot", "backend.log"]
            elif variant == "odt":
                np.savetxt(work / "train_X.csv", values, delimiter=",", fmt="%.17g")
                np.savetxt(work / "train_y.csv", encoded, fmt="%d")
                np.savetxt(work / "test_X.csv", queries, delimiter=",", fmt="%.17g")
                min_leaf = parameters["min_samples_leaf"]
                if min_leaf < 3:
                    raise ValueError("The unchanged ODRF implementation requires effective min_samples_leaf >= 3")
                # ODRF's MinLeaf is an exclusive child-support bound.
                write_json(work / "r_parameters.json", {**parameters, "odrf_min_leaf": min_leaf - 1,
                                                        "seed": seed, "n_classes": len(classes)})
                operation_start = time.perf_counter()
                native_process([runtime["rscript"], "--vanilla", ROOT / "backend/odt_worker.R", work],
                               environment, folder / "backend.log", timeout)
                native_operation = time.perf_counter() - operation_start
                prediction = np.loadtxt(work / "r_prediction.csv", dtype=int, ndmin=1)
                native_probability = np.genfromtxt(work / "r_probability.csv", delimiter=",", ndmin=2,
                                                   missing_values="NA", filling_values=np.nan)
                native = json.loads((work / "native_metadata.json").read_text(encoding="utf-8"))
                if native.get("minimum_child_support") != min_leaf:
                    raise RuntimeError("The native ODT child-support threshold differs from the protocol")
                if native["package"] != runtime["r_probe"]["ODRF"]:
                    raise RuntimeError("ODRF package changed after runtime setup")
                if (native_probability.shape == (len(queries), len(classes))
                        and np.isfinite(native_probability).all()
                        and (native_probability >= 0).all()
                        and np.allclose(native_probability.sum(axis=1), 1, atol=1e-8)):
                    probability = native_probability
                    probability_status = "valid_native_output"
                else:
                    probability_status = "invalid_native_output_retained; prediction metrics use native labels"
                native_fit_seconds = native["fit_seconds"]
                native_fit_cpu = native["fit_cpu_seconds"]
                for name in ("model.rds", "prediction_rng.rds", "r_probability.csv", "native_metadata.json"):
                    shutil.copyfile(work / name, folder / name)
                metadata.update(tree_complexity(native, parameters["max_depth"]))
                metadata.update(backend="ODRF::ODT",
                                native_predict_proba=True, probability_status=probability_status,
                                native_model_reload_verified=native.get("native_model_reload_verified", False),
                                native_operation_seconds=native_operation,
                                fit_timing_scope="training-fold preprocessing plus native R ODT fit",
                                native_prediction_rng_saved=native["native_prediction_rng_saved"], native_r=native)
                artifacts = ["model.rds", "prediction_rng.rds", "r_probability.csv", "native_metadata.json", "backend.log"]
            else:
                raise ValueError(variant)
    prediction = np.asarray(prediction)
    if prediction.shape != (len(Q),) or not np.isin(prediction, np.arange(len(classes))).all():
        raise ValueError("Native backend produced invalid class indices")
    descriptor = {"schema": "external_baseline_v3", "variant": variant, "classes": classes.tolist(),
                  "seed": seed, "parameters": parameters, **preprocessing,
                  "artifacts": artifacts, "metadata": metadata}
    write_json(folder / "model.json", descriptor)
    write_json(folder / "preprocessing.json", preprocessing)
    artifacts.extend(["model.json", "preprocessing.json"])
    timing = {"fit_seconds": preprocessing_seconds + native_fit_seconds,
              "fit_cpu_seconds": preprocessing_cpu + native_fit_cpu if native_fit_cpu is not None else None,
              "preprocessing_seconds": preprocessing_seconds,
              "native_fit_seconds": native_fit_seconds,
              "fit_timing_scope": metadata["fit_timing_scope"]}
    return classes[prediction], probability, metadata, timing, artifacts
