"""Regression checks for CART precision, selection retries, limits and ODT RNG replay."""
from pathlib import Path
import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import run
from variants import replay
from baselines import BaselineModel
from cohorts import load_cohort
import external_models
from external_models import fit_predict_external


def make_fixture(root):
    X = np.tile([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], (40, 1))
    y = np.tile([0, 1, 1, 0], 40)
    np.savez_compressed(root / "toy.npz", X=X, y=y)
    experiment = root / "outputs/fixture"
    split = {"repeat": 0, "outer_fold": 0, "train": list(range(120)), "test": list(range(120, 160)),
             "inner": [{"train": list(range(60)), "validation": list(range(60, 120))},
                       {"train": list(range(60, 120)), "validation": list(range(60))}]}
    split_path = experiment / "splits/toy.json.gz"
    split_path.parent.mkdir(parents=True)
    with gzip.open(split_path, "wt", encoding="utf-8") as stream:
        json.dump([split], stream)
    protocol = {"profile": "retuned", "model_seed_bases": [912601], "selection_metric": "accuracy",
                "variant_configurations": {"cart_gini": [{"max_depth": 1, "min_samples_leaf": 1},
                                                          {"max_depth": 2, "min_samples_leaf": 1}]},
                "data_files": {"toy": "toy.npz"},
                "dataset_metadata": {"toy": {"sha256": run.sha(root / "toy.npz")}},
                "splits_sha256": {"toy": run.sha(split_path)},
                "cache_mb": 0, "inner_seconds": 60, "final_seconds": 60, "rss_gb": 2}
    run.write(experiment / "PROTOCOL.json", protocol)
    run.write(experiment / "ENVIRONMENT.json", run.environment())
    return experiment


def check_precision():
    lower = np.nextafter(np.float32(1), np.float32(np.inf))
    upper = np.nextafter(lower, np.float32(np.inf))
    threshold = (float(lower) + float(upper)) / 2
    model = {"schema": "pairing_trials_v2_cart", "medians": [0], "means": [0], "stds": [1],
             "classes": [0, 1], "bank": [{"kind": "axis", "indices": [0]}],
             "root": {"leaf": False, "candidate": 0, "theta_p": threshold, "theta_q": threshold,
                      "left": {"leaf": True, "p": [[1, 1], [0, 0]]},
                      "right": {"leaf": True, "p": [[0, 0], [1, 1]]}}}
    np.testing.assert_array_equal(replay(model, np.array([[upper]])), [[[0, 0], [1, 1]]])
    return 1


def check_cart_replay():
    cohort = load_cohort("paper24_grouped")
    dataset = "pmlb_confidence"
    with np.load(run.ROOT / cohort["data_files"][dataset], allow_pickle=False) as data:
        X, y = data["X"], data["y"]
    with gzip.open(run.ROOT / cohort["split_files"][dataset], "rt", encoding="utf-8") as stream:
        splits = json.load(stream)
    menu = run.read(run.ROOT / "protocol/BASELINE_MENUS.json")
    seeds = run.read(run.ROOT / "protocol/SOURCE_PROTOCOL.json")["model_seed_bases"]
    checks = 0
    for fold in splits:
        seed = seeds[fold["repeat"]] + 100 * fold["outer_fold"]
        for name in ("cart_gini", "cart_ccp", "cart_gini_pair"):
            for parameters in menu[name]:
                for inner, split in enumerate(fold["inner"]):
                    train, validation = np.array(split["train"]), np.array(split["validation"])
                    model = BaselineModel(name, seed + inner, **parameters).fit(X[train], y[train])
                    np.testing.assert_array_equal(replay(model.json(), X[validation]),
                                                  model.predict_channels(X[validation]))
                    checks += 1
    return checks


def check_retry():
    with tempfile.TemporaryDirectory(prefix="workflow_retry_") as temporary:
        root = Path(temporary)
        experiment = make_fixture(root)
        original_fit = run.fit_one

        def fail_one(folder, protocol, binding, *arguments):
            if binding["stage"] == "inner" and binding["configuration"] == 1 and binding["inner"] == 0:
                record = {"status": "FAILED", "binding": binding, "file_hashes": {},
                          "traceback": "injected validation failure"}
                run.write(folder / "fit.json", record)
                return record
            return original_fit(folder, protocol, binding, *arguments)

        with patch.object(run, "ROOT", root), patch.object(run, "verify_run_code"), patch.object(run, "fit_one", fail_one):
            first = run.execute_job(experiment, "toy", "cart_gini", 0, False)
        assert first["status"] == "COMPLETED" and first["selected_configuration"] == 0
        assert first["failed_inner_fits"] == 1 and first["valid_configurations"] == 1
        assert first["inner_fit_attempts"] == 3 and first["skipped_inner_fits"] == 1
        assert first["planned_inner_fits"] == 4
        outer = experiment / "runs/toy/cart_gini/outer_0"
        assert not (outer / "inner_c1_f1").exists()
        cached = outer / "inner_c0_f0/fit.json"
        cached_bytes = cached.read_bytes()
        cached_mtime = cached.stat().st_mtime_ns

        class InlineWorker:
            def __init__(self, command, **kwargs):
                self.retry = "--retry-failed" in command
                self.returncode = None

            def wait(self):
                run.execute_job(experiment, "toy", "cart_gini", 0, self.retry)
                self.returncode = 0
                return 0

        with patch.object(run, "ROOT", root), patch.object(run, "verify_run_code"), patch.object(run.subprocess, "Popen", InlineWorker):
            second = run.launch_job(experiment, "toy", "cart_gini", 0, True)
        assert second["status"] == "COMPLETED" and second["selected_configuration"] == 1
        assert second["failed_inner_fits"] == 0 and second["valid_configurations"] == 2
        assert second["inner_fit_attempts"] == 4 and second["skipped_inner_fits"] == 0
        assert cached.read_bytes() == cached_bytes and cached.stat().st_mtime_ns == cached_mtime
        assert len(list((outer / "selection_history").glob("*/final/model.json"))) == 1
        assert len(list((outer / "inner_c1_f0/attempt_history").glob("*/fit.json"))) == 1
        with patch.object(run.subprocess, "Popen", side_effect=AssertionError("Completed job was relaunched")):
            assert run.launch_job(experiment, "toy", "cart_gini", 0, False) == second
        saved = (outer / "final/model.json").read_bytes()
        (outer / "final/model.json").write_bytes(saved + b" ")
        try:
            run.launch_job(experiment, "toy", "cart_gini", 0, False)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed completed artifact was accepted")
    return 5


def check_no_configuration():
    with tempfile.TemporaryDirectory(prefix="workflow_failed_") as temporary:
        root = Path(temporary)
        experiment = make_fixture(root)

        def failed(folder, protocol, binding, *arguments):
            return {"status": "FAILED", "binding": binding}

        with patch.object(run, "ROOT", root), patch.object(run, "verify_run_code"), patch.object(run, "fit_one", failed):
            result = run.execute_job(experiment, "toy", "cart_gini", 0, False)
        assert result["status"] == "NO_VALID_CONFIGURATION"
        assert result["valid_configurations"] == 0 and result["failed_inner_fits"] == 2
        assert result["inner_fit_attempts"] == 2 and result["skipped_inner_fits"] == 2
        assert result["planned_inner_fits"] == 4
        assert not (experiment / "runs/toy/cart_gini/outer_0/final").exists()
    return 1


def check_retry_token():
    with tempfile.TemporaryDirectory(prefix="workflow_token_") as temporary:
        root = Path(temporary)
        experiment = make_fixture(root)
        protocol = run.read(experiment / "PROTOCOL.json")
        folder = experiment / "runs/toy/cart_gini/outer_0/inner_c0_f0"
        binding = {"stage": "inner", "variant": "cart_gini", "parameters": {"max_depth": 1}, "seed": 42}
        run.write(folder / "fit.json", {"status": "TIMEOUT", "binding": binding, "file_hashes": {}})
        X = np.tile([[0., 0.], [1., 1.]], (5, 1))
        y = np.arange(10) % 2
        with patch.object(run, "ROOT", root), patch.object(run.BaselineModel, "fit", side_effect=RuntimeError("injected fit failure")) as fitting:
            first = run.fit_one(folder, protocol, binding, X, y, np.arange(6), np.arange(6, 10), True, "execution_A")
            second = run.fit_one(folder, protocol, binding, X, y, np.arange(6), np.arange(6, 10), True, "execution_A")
            assert first == second and fitting.call_count == 1
            run.fit_one(folder, protocol, binding, X, y, np.arange(6), np.arange(6, 10), True, "execution_B")
            assert fitting.call_count == 2
        assert len(list((folder / "attempt_history").glob("*/fit.json"))) == 2
    return 1


def resource_worker(root):
    run.ROOT = root
    run.verify_run_code = lambda protocol: None

    def slow_fit(self, X, y):
        work = root / "outputs/fixture/runs/toy/cart_gini/outer_0/inner_c0_f0/backend_fake"
        work.mkdir()
        (work / "input.bin").write_bytes(b"temporary input")
        time.sleep(5)
        raise AssertionError("The monitor failed to stop the worker")

    run.BaselineModel.fit = slow_fit
    run.execute_job(root / "outputs/fixture", "toy", "cart_gini", 0, False)


def check_resource_limits():
    for expected in ("TIMEOUT", "MEMORY_LIMIT"):
        with tempfile.TemporaryDirectory(prefix="workflow_resource_") as temporary:
            root = Path(temporary)
            experiment = make_fixture(root)
            protocol = run.read(experiment / "PROTOCOL.json")
            protocol["inner_seconds"] = 0.1 if expected == "TIMEOUT" else 60
            protocol["rss_gb"] = 2 if expected == "TIMEOUT" else 0.000001
            run.write(experiment / "PROTOCOL.json", protocol)
            result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--resource-worker", str(root)],
                                    capture_output=True, text=True, timeout=30)
            checkpoint = run.read(experiment / "runs/toy/cart_gini/outer_0/inner_c0_f0/fit.json")
            assert result.returncode == 124, result.stderr
            assert checkpoint["status"] == expected
            fit_folder = experiment / "runs/toy/cart_gini/outer_0/inner_c0_f0"
            assert not list(fit_folder.glob("backend_*"))
    return 2


def check_interrupt():
    run_id = "test_interrupt_" + str(time.time_ns())
    args = SimpleNamespace(run_id=run_id, preset="study", cohort="paper24_grouped", profile="fixed",
                           datasets="pmlb_appendicitis", variants="cart_gini", repeats=1, workers=1,
                           reference=None, cache_mb=0, inner_seconds=60, final_seconds=60,
                           rss_gb=2, selection_metric="accuracy", resume=False, retry_failed=False)
    experiment = run.ROOT / "outputs" / run_id
    try:
        with patch.object(run, "launch_job", side_effect=KeyboardInterrupt):
            result = run.run_experiment(args)
        assert result == 130
        assert run.read(experiment / "STATUS.json")["status"] == "INTERRUPTED"
        assert not (experiment / "RUNNING.lock").exists()
    finally:
        if experiment.exists():
            if not experiment.resolve().is_relative_to((run.ROOT / "outputs").resolve()):
                raise ValueError("Interrupt fixture cleanup is outside the output directory")
            shutil.rmtree(experiment)
    return 1


def check_odt():
    random = np.random.default_rng(42)
    X = random.normal(size=(100, 4))
    y = np.tile(np.arange(10), 10)
    queries = random.normal(size=(20, 4))
    parameters = {"max_depth": 1, "min_samples_leaf": 5, "lambda": "log", "projection_model": "PPR", "numProj": 3}
    for seed in (912700, 912701, 912702):
        with tempfile.TemporaryDirectory(prefix="workflow_odt_") as temporary:
            _, _, metadata, _, artifacts = fit_predict_external("odt", parameters, seed, X, y, queries, temporary, 60)
            assert metadata["native_model_reload_verified"] and metadata["native_prediction_rng_saved"]
            assert "prediction_rng.rds" in artifacts and (Path(temporary) / "prediction_rng.rds").is_file()
            assert 0 <= metadata["depth"] <= 1
    return 3


def check_native_depth():
    rng = np.random.default_rng(2718)
    labels = np.repeat([0, 1], 16)
    signal = np.linspace(-1, 1, 16)
    X = np.zeros((32, 8))
    X[:, 6] = np.tile(signal, 2)
    X[:, 7] = X[:, 6] + 4 * labels
    elc = {**run.BASELINE_FIXED["cart_elc"], "max_depth": 1, "min_samples_leaf": 3}
    odt = {"max_depth": 1, "min_samples_leaf": 3, "lambda": 0, "projection_model": "PPR", "numProj": 1}
    odt_X = np.column_stack((X[:, 7], rng.normal(size=len(X))))
    for method, inputs, parameters in (("cart_elc", X, elc), ("odt", odt_X, odt)):
        with tempfile.TemporaryDirectory(prefix="workflow_native_depth_") as temporary:
            folder = Path(temporary)
            _, _, split, _, _ = fit_predict_external(method, parameters, 2718, inputs, labels, inputs, folder, 60)
            assert (split["nodes"], split["leaves"], split["depth"]) == (3, 2, 1), split
            if method == "cart_elc":
                dot = (folder / "model.dot").read_text(encoding="utf-8")
                assert re.search(r"INDICES:\n6 7 \nCOEFFICIENTS:\n-?\d+\.\d+ -?\d+\.\d+ ", dot), dot
            _, _, stump, _, _ = fit_predict_external(method, {**parameters, "min_samples_leaf": 17},
                                                     2718, inputs, labels, inputs, folder, 60)
            assert (stump["nodes"], stump["leaves"], stump["depth"]) == (1, 1, 0), stump
    return 4


def check_elc_protocol():
    budget = run.ELC_PLANE_BUDGET
    assert run.PRESET_VARIANTS["study"].count("cart_elc") == 1
    params = {**run.BASELINE_FIXED["cart_elc"], "max_depth": 1, "min_samples_leaf": 3}
    x = np.arange(240, dtype=float).reshape(80, 3)
    y = np.arange(len(x)) % 2
    seed = 481
    reported = {"fit_seconds": 0.1, "fit_cpu_seconds": 0.1,
                "min_samples_leaf": 3, "nodes": 3, "leaves": 2, "depth": 1,
                "plane_budget_per_node": budget, "plane_candidates_evaluated": budget,
                "elc_search_nodes": 1, "elc_budget_limited_nodes": 1}

    def simulated_cli(command, environment, log, timeout):
        assert command[4:7] == [1, 2, 1] and command[8:] == [3, budget, seed]
        np.asarray(y[:4], dtype="<i4").tofile(command[2])
        Path(command[3]).write_text("digraph decisionTree {}", encoding="utf-8")
        run.write(command[7], reported)
        Path(log).write_text("", encoding="utf-8")

    runtime = {"elc": "simulated_elc", "elc_mode": "timed_cli"}
    with tempfile.TemporaryDirectory(prefix="workflow_elc_protocol_") as directory:
        folder = Path(directory)
        with patch.object(external_models, "configuration", return_value=runtime), \
                patch.object(external_models, "backend_environment", return_value={}), \
                patch.object(external_models, "native_process", side_effect=simulated_cli):
            predictions, _, metadata, _, _ = fit_predict_external(
                "cart_elc", params, seed, x, y, x[:4], folder, 60)
            np.testing.assert_array_equal(predictions, y[:4])
            assert metadata["plane_budget_per_node"] == budget
            assert metadata["plane_candidates_evaluated"] == budget
            try:
                fit_predict_external("cart_elc", {**params, "plane_budget_per_node": 0},
                                     seed, x, y, x[:4], folder, 60)
            except ValueError as error:
                assert "requires a per-node plane budget" in str(error)
            else:
                raise AssertionError("CART-ELC accepted an invalid plane budget")
            reported["plane_candidates_evaluated"] = budget + 1
            try:
                fit_predict_external("cart_elc", params, seed, x, y, x[:4], folder, 60)
            except RuntimeError as error:
                assert "inconsistent search counts" in str(error)
            else:
                raise AssertionError("The wrapper accepted native counts above the plane budget")
    return 3


def check_native_elc():
    rng = np.random.default_rng(844)
    x = rng.normal(size=(24, 3))
    y = (x[:, 0] - x[:, 1] > 0).astype(int)
    assert len(np.unique(y)) == 2
    seed = 300
    params = {**run.BASELINE_FIXED["cart_elc"], "max_depth": 1, "min_samples_leaf": 3}
    with tempfile.TemporaryDirectory(prefix="workflow_native_elc_budget_") as directory:
        folder = Path(directory)
        _, _, full_meta, _, _ = fit_predict_external("cart_elc", params, seed, x, y, x, folder, 60)
        assert full_meta["plane_candidates_evaluated"] == 828 and full_meta["elc_budget_limited_nodes"] == 0
        x = rng.normal(size=(64, 4))
        y = (x[:, 0] - x[:, 1] > 0).astype(int)
        first, _, first_meta, _, _ = fit_predict_external("cart_elc", params, seed, x, y, x, folder, 60)
        second, _, second_meta, _, _ = fit_predict_external("cart_elc", params, seed, x, y, x, folder, 60)
        np.testing.assert_array_equal(first, second)
        for result in (first_meta, second_meta):
            assert result["elc_search_nodes"] == 1 and result["elc_budget_limited_nodes"] == 1
            assert result["plane_candidates_evaluated"] == run.ELC_PLANE_BUDGET
    return 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-worker", type=Path)
    parser.add_argument("--skip-native", action="store_true")
    args = parser.parse_args()
    if args.resource_worker:
        resource_worker(args.resource_worker)
    else:
        report = {"float32_threshold_boundary": check_precision(), "cart_inner_replays": check_cart_replay(),
                  "retry_and_integrity_checks": check_retry(), "no_valid_configuration_checks": check_no_configuration(),
                  "retry_once_per_execution_checks": check_retry_token(),
                  "resource_limit_checks": check_resource_limits(),
                  "interrupt_cleanup_checks": check_interrupt(),
                  "odt_tie_replays": 0 if args.skip_native else check_odt(),
                  "native_depth_checks": 0 if args.skip_native else check_native_depth(),
                  "elc_protocol_checks": check_elc_protocol(),
                  "native_elc_checks": 0 if args.skip_native else check_native_elc(),
                  "status": "PASSED"}
        run.write(run.ROOT / "outputs/WORKFLOW_CHECK.json", report)
        print(json.dumps(report, indent=2))
