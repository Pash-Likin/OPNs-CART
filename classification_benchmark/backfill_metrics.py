"""Add F1 reports from saved predictions without refitting stored models."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import io
import json
import tarfile
import numpy as np
from reporting import build_reports, write_json


def archive_files(path):
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or member.issym() or member.islnk():
                raise ValueError("Unsupported archive member")
            if member.isfile():
                yield member.name, archive.extractfile(member).read()


def directory_files(path):
    for file in Path(path).rglob("*"):
        if file.is_symlink():
            raise ValueError("Symlinks are unsupported in a result source")
        if file.is_file():
            yield "run/" + file.relative_to(path).as_posix(), file.read_bytes()


def backfill(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new output directory")
    if source.is_dir() and (source == output or source in output.parents):
        raise ValueError("The report destination must be outside the original result directory")
    iterator = directory_files(source) if source.is_dir() else archive_files(source)
    hashes, jobs, predictions, axes = {}, {}, {}, {}
    protocol = None
    protocol_bytes = None
    seen = set()
    for name, content in iterator:
        if name in seen:
            raise ValueError("Duplicate archive member")
        seen.add(name)
        hashes[name] = hashlib.sha256(content).hexdigest()
        if name.count("/") == 1 and name.endswith("/PROTOCOL.json"):
            protocol = json.loads(content)
            protocol_bytes = content
        if "/runs/" not in name:
            continue
        parts = name.split("/runs/", 1)[1].split("/")
        if len(parts) < 4:
            continue
        dataset, variant, outer_name = parts[:3]
        if not outer_name.startswith("outer_"):
            continue
        key = dataset, variant, int(outer_name[6:])
        if parts[3:] == ["JOB.json"]:
            jobs[key] = json.loads(content)
        elif parts[3:] == ["final", "model.json"]:
            axes[dataset] = json.loads(content)["classes"]
        elif parts[3:] == ["final", "predictions.npz"]:
            with np.load(io.BytesIO(content), allow_pickle=False) as data:
                predictions[key] = {field: data[field] for field in ("y_true", "prediction", "evaluation_indices")}
    if protocol is None or "variants" not in protocol:
        raise ValueError("This reader expects a pairing-trials run with PROTOCOL.json")
    prefix = next(name.removesuffix("PROTOCOL.json") for name in hashes if name.count("/") == 1 and name.endswith("/PROTOCOL.json"))
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    records, samples = {}, {}
    verified_artifacts = 0
    for dataset in protocol["datasets"]:
        for variant in protocol["variants"]:
            for outer in range(protocol["repeats"] * 3):
                key = dataset, variant, outer
                if key not in jobs:
                    continue
                job = jobs[key]
                if job["protocol_sha256"] != protocol_hash:
                    raise ValueError("Job protocol hash differs")
                item = {"job": job}
                if job["status"] == "COMPLETED":
                    folder = f"{prefix}runs/{dataset}/{variant}/outer_{outer}/final/"
                    for name, expected in job["final"]["file_hashes"].items():
                        if hashes.get(folder + name) != expected:
                            raise ValueError(f"Prediction/model hash differs: {folder + name}")
                        verified_artifacts += 1
                    item["predictions"] = predictions[key]
                    indices = predictions[key]["evaluation_indices"]
                    samples[dataset] = max(samples.get(dataset, 0), int(np.max(indices)) + 1)
                records[key] = item
        metadata = protocol.get("dataset_metadata", {}).get(dataset, {})
        if "samples" in metadata:
            samples[dataset] = metadata["samples"]
        samples.setdefault(dataset, 0)
        axes.setdefault(dataset, [])
    output.mkdir(parents=True)
    stage = ("readback_of_predeclared_metrics" if "macro_f1" in protocol.get("reported_metrics", [])
             else "posthoc_supplement_from_saved_predictions")
    report = build_reports(protocol, records, samples, axes, output, stage)
    report.update(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None,
                  source_protocol_sha256=protocol_hash, verified_artifact_hashes=verified_artifacts,
                  new_model_fits=0)
    write_json(output / "REPORT.json", report)
    (output / "SOURCE_PROTOCOL.json").write_bytes(protocol_bytes)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Existing run directory or tar.gz archive")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = backfill(args.source, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
