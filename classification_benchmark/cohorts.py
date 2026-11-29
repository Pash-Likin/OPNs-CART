"""Frozen evaluation cohorts and data-derived split preparation."""
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_fingerprint(X, y):
    encoded_groups = []
    for label in np.unique(y):
        rows = sorted(hashlib.sha256(np.asarray(row, dtype="<f8").tobytes()).hexdigest()
                      for row in X[y == label])
        encoded_groups.append(hashlib.sha256("".join(rows).encode()).hexdigest())
    payload = json.dumps([list(X.shape), sorted(encoded_groups)], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def load_cohort(name):
    if name == "selected30":
        metadata = read(ROOT / "protocol/DATASETS.json")
        with gzip.open(ROOT / "protocol/SPLITS.json.gz", "rt", encoding="utf-8") as stream:
            splits = json.load(stream)
        files = {dataset: f"data/{dataset}.npz" for dataset in metadata}
        return {"id": name, "role": "historically_selected_development",
                "independent_confirmation_established": False,
                "dataset_metadata": metadata, "data_files": files, "splits": splits,
                "binding": sha(ROOT / "protocol/SPLITS.json.gz")}
    base = ROOT / "cohorts" / name
    description = read(base / "COHORT.json")
    payload = {key: value for key, value in description.items() if key != "binding"}
    if hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest() != description["binding"]:
        raise ValueError("Cohort description binding changed")
    for relative, expected in description["files"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Cohort input changed: {relative}")
    return description


def prepare_splits(X, y, groups, repeats, view):
    if view == "strictgroups":
        groups = combine_groups(X, groups)
    if groups is not None and len(np.unique(groups)) == len(groups):
        groups = None
    all_classes = set(y)
    folds = []
    for repeat in range(repeats):
        accepted = None
        for attempt in range(10):
            seed = 20261113 + repeat * 1009 + attempt * 17
            current = []
            iterator = (StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y)
                        if groups is None else StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, y, groups))
            try:
                for outer, (train, test) in enumerate(iterator):
                    if set(y[train]) != all_classes:
                        break
                    inner_iterator = (StratifiedKFold(2, shuffle=True, random_state=seed + outer + 1).split(X[train], y[train])
                                      if groups is None else StratifiedGroupKFold(2, shuffle=True, random_state=seed + outer + 1).split(X[train], y[train], groups[train]))
                    inner_folds = []
                    for inner_train, validation in inner_iterator:
                        if set(y[train[inner_train]]) != all_classes:
                            break
                        inner_folds.append({"train": train[inner_train].tolist(),
                                            "validation": train[validation].tolist()})
                    if len(inner_folds) != 2:
                        break
                    if groups is not None:
                        if len(np.intersect1d(groups[train], groups[test])):
                            raise ValueError("Outer group overlap")
                        if any(len(np.intersect1d(groups[f["train"]], groups[f["validation"]])) for f in inner_folds):
                            raise ValueError("Inner group overlap")
                    current.append({"train": train.tolist(), "test": test.tolist(), "inner": inner_folds,
                                    "repeat": repeat, "outer_fold": outer, "split_seed": seed,
                                    "split_feasibility_attempt": attempt})
            except ValueError:
                continue
            if len(current) == 3:
                accepted = current
                break
        if accepted is None:
            raise ValueError(f"Class-complete three-fold outer/two-fold inner splits infeasible in repeat {repeat}")
        folds.extend(accepted)
    return folds


def combine_groups(X, semantic):
    parent = np.arange(len(X))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    seen_rows, seen_entities = {}, {}
    for index, row in enumerate(X):
        values = np.asarray(row, dtype="<f8").copy()
        values[values == 0] = 0.0
        values[np.isnan(values)] = np.nan
        fingerprint = hashlib.sha256(values.tobytes()).hexdigest()
        if fingerprint in seen_rows:
            parent[find(index)] = find(seen_rows[fingerprint])
        seen_rows[fingerprint] = index
        if semantic is not None:
            entity = semantic[index].item()
            if entity in seen_entities:
                parent[find(index)] = find(seen_entities[entity])
            seen_entities[entity] = index
    _, encoded = np.unique([find(index) for index in range(len(X))], return_inverse=True)
    return encoded


def import_cohort(manifest_path, name, view="audited"):
    if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
        raise ValueError("Invalid cohort ID")
    if name in ("selected30", "historical100"):
        raise ValueError("Choose a distinct cohort ID")
    manifest_path = Path(manifest_path).resolve()
    request = read(manifest_path)
    requested = request.get("datasets", [])
    if not requested:
        raise ValueError("The manifest must contain datasets")
    history = ROOT / "protocol/HISTORY100.json"
    if history.is_file():
        known = read(history)
    else:
        historical_protocol = read(ROOT / "config/original_v4/PROTOCOL.json")
        known = historical_protocol["dataset_metadata"].values()
    known_fingerprints = {row[key] for row in known
                          for key in ("canonical_partition_sha256", "audited_canonical_partition_sha256")
                          if key in row}
    seen_fingerprints = set()
    loaded = []
    excluded = []
    seen_names = set()
    for row in requested:
        dataset = row["name"]
        if not dataset or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in dataset) or dataset in seen_names:
            raise ValueError("Dataset names must be distinct valid identifiers")
        seen_names.add(dataset)
        path = Path(row["npz"]).expanduser()
        if not path.is_absolute():
            path = manifest_path.parent / path
        with np.load(path, allow_pickle=False) as data:
            X = np.asarray(data["X"], dtype=float)
            labels = np.asarray(data["y"])
            groups = np.asarray(data["groups"]) if "groups" in data else None
        if X.ndim != 2 or labels.ndim != 1 or len(X) != len(labels) or X.shape[1] < 1 or np.isinf(X).any():
            raise ValueError(f"Invalid X/y in {dataset}")
        classes, y = np.unique(labels, return_inverse=True)
        if len(classes) < 2 or (groups is not None and (groups.ndim != 1 or len(groups) != len(y))):
            raise ValueError(f"Invalid classes or groups in {dataset}")
        fingerprint = canonical_fingerprint(X, y)
        if fingerprint in seen_fingerprints:
            raise ValueError(f"Repeated task data in cohort: {dataset}")
        seen_fingerprints.add(fingerprint)
        overlap = fingerprint in known_fingerprints
        exposure = row.get("prior_exposure", "unknown")
        role = request.get("role", "development")
        if role == "confirmation_candidate" and (overlap or exposure != "declared_unseen"):
            raise ValueError(f"Confirmation candidate has historical overlap or unresolved prior exposure: {dataset}")
        try:
            splits = prepare_splits(X, y, groups, 5, view)
        except ValueError as error:
            excluded.append({"dataset": dataset, "reason": str(error), "stage": "split_feasibility_before_fitting"})
            continue
        loaded.append((dataset, X, y, groups, classes, splits, row, fingerprint, overlap, sha(path)))
    if not loaded:
        raise ValueError("No feasible tasks")
    base = ROOT / "cohorts" / name
    if base.exists():
        raise ValueError("Cohort exists. Choose a new ID")
    base.mkdir(parents=True)
    metadata, data_files, split_files = {}, {}, {}
    for dataset, X, y, groups, classes, task_splits, row, fingerprint, overlap, source_hash in loaded:
        path = base / "data" / f"{dataset}.npz"
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, X=X, y=y, groups=np.arange(len(y)) if groups is None else groups)
        relative = path.relative_to(ROOT).as_posix()
        data_files[dataset] = relative
        split_path = base / "splits" / f"{dataset}.json.gz"
        split_path.parent.mkdir(exist_ok=True)
        with gzip.open(split_path, "wt", encoding="utf-8") as stream:
            json.dump(task_splits, stream, separators=(",", ":"))
        split_files[dataset] = split_path.relative_to(ROOT).as_posix()
        metadata[dataset] = {"samples": len(y), "features": X.shape[1], "classes": len(classes),
                             "class_axis": list(range(len(classes))), "source_class_axis": classes.tolist(),
                             "sha256": sha(path), "source_sha256": source_hash,
                             "source_url": row.get("source_url"), "source_family_id": row.get("source_family_id"),
                             "prior_exposure": row.get("prior_exposure", "unknown"),
                             "matches_historical100": overlap, "canonical_partition_sha256": fingerprint}
    description = {"id": name, "role": request.get("role", "development"), "view": view,
                   "independent_confirmation_established": False,
                   "independence_status": "Requires scientific review of provenance, family overlap and prior exposure",
                   "inclusion_rule": request.get("inclusion_rule", "user-provided manifest before fitting"),
                   "source_manifest_sha256": sha(manifest_path), "excluded_before_fit": excluded,
                   "dataset_metadata": metadata, "data_files": data_files, "split_files": split_files,
                   "files": {relative: sha(ROOT / relative)
                             for relative in [*data_files.values(), *split_files.values()]}}
    payload = json.dumps(description, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    description["binding"] = hashlib.sha256(payload).hexdigest()
    (base / "COHORT.json").write_text(json.dumps(description, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return {"cohort": name, "included": len(loaded), "excluded_before_fit": excluded,
            "role": description["role"], "independent_confirmation_established": False}
