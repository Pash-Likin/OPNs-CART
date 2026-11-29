"""Upgrade an existing v3 package in place while retaining its runtime and checkpoints."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import shutil
import sys
import time
import psutil
from diagnose_run import matching_processes

SOURCE_ROOT = Path(__file__).resolve().parent
SUPPORTED = {
    "791717909b4e337794bd3fd95c2ac896104ed734f11c1c7549f12ec76d5f63c8": "V3_ORIGINAL_MANIFEST.json",
    "612e5a01c670176af5571146b8bd291ee10d139871a9d5331e91288d0a513747": "V3_PATCHED_MANIFEST.json",
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_affected_selections(root):
    archived = []
    stamp = str(time.time_ns())
    for run in (root / "outputs").glob("*"):
        if not (run / "PROTOCOL.json").exists():
            continue
        for method in ("cart_gini", "cart_ccp", "odt"):
            for outer in (run / "runs").glob(f"*/{method}/outer_*"):
                affected = False
                for checkpoint in outer.glob("*/fit.json"):
                    record = json.loads(checkpoint.read_text(encoding="utf-8"))
                    traceback = record.get("traceback", "")
                    if (record.get("status") == "FAILED" and "assert_array_equal" in traceback
                            and "replay(data" in traceback):
                        affected = True
                        break
                    log = checkpoint.parent / "backend.log"
                    if (method == "odt" and record.get("status") == "FAILED" and log.exists()
                            and "Saved ODT predictions differ after reload" in log.read_text(encoding="utf-8", errors="replace")):
                        affected = True
                        break
                if not affected:
                    continue
                destination = run / "repair_backups" / ("cart_replay_" + stamp) / outer.relative_to(run / "runs")
                sources = [path for path in (outer / "JOB.json", outer / "final") if path.exists()]
                for source in sources:
                    target = destination / source.name
                    if not source.resolve().is_relative_to(run.resolve()) or not target.resolve().is_relative_to(run.resolve()):
                        raise ValueError("Repair archive path is outside the intended run directory")
                    if target.exists():
                        raise ValueError(f"Repair archive already exists: {target}")
                if sources:
                    destination.mkdir(parents=True)
                    for source in sources:
                        source.rename(destination / source.name)
                    archived.append({"run_id": run.name, "outer_job": outer.relative_to(run).as_posix(),
                                     "backup": destination.relative_to(run).as_posix()})
    return archived


def apply(root, stop_running):
    new_manifest = json.loads((SOURCE_ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    source_hash = sha(SOURCE_ROOT / "MANIFEST.json")
    for relative, expected in new_manifest["files"].items():
        if sha(SOURCE_ROOT / relative) != expected:
            raise ValueError(f"Upgrade source checksum differs: {relative}")
    old_hash = sha(root / "MANIFEST.json")
    if old_hash == source_hash:
        previous_manifest = new_manifest
    elif old_hash in SUPPORTED:
        snapshot = SOURCE_ROOT / "compatibility" / SUPPORTED[old_hash]
        if sha(snapshot) != old_hash:
            raise ValueError("Compatibility manifest identity differs")
        previous_manifest = json.loads(snapshot.read_text(encoding="utf-8"))
    else:
        raise ValueError("Target manifest is outside the supported v3 and current v4 versions")
    for relative, expected in previous_manifest["files"].items():
        if relative.startswith(("data/", "cohorts/", "protocol/", "vendor/", "environment/")):
            if sha(root / relative) != expected or new_manifest["files"].get(relative) != expected:
                raise ValueError(f"Experiment input changed: {relative}")
    changed = [relative for relative, expected in new_manifest["files"].items()
               if not (root / relative).is_file() or sha(root / relative) != expected]
    for relative in changed:
        if relative.endswith(".py") and not relative.startswith("vendor/cart_elc/lib/"):
            ast.parse((SOURCE_ROOT / relative).read_text(encoding="utf-8-sig"), filename=relative)
    processes = matching_processes(root)
    if processes and not stop_running:
        raise RuntimeError("Run processes are active. Re-run this command with --stop-running to stop this package's workers and apply the correction")
    stopped = []
    if processes:
        for process in processes:
            try:
                stopped.append({"pid": process.pid, "command": process.cmdline()})
                process.terminate()
            except psutil.Error:
                continue
        _, remaining = psutil.wait_procs(processes, timeout=5)
        for process in remaining:
            try:
                process.kill()
            except psutil.Error:
                continue
        _, remaining = psutil.wait_procs(remaining, timeout=5)
        if remaining:
            raise RuntimeError("Some run processes could not be stopped")
        if matching_processes(root):
            raise RuntimeError("Run processes are still active. Re-run with --stop-running")
    backup = root / "runtime/code_fix_backups" / ("evaluation_v4_" + str(time.time_ns()))
    backup.mkdir(parents=True)
    for relative in [*changed, "MANIFEST.json"]:
        destination = backup / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if (root / relative).is_file():
            shutil.copyfile(root / relative, destination)
    archived = archive_affected_selections(root)
    for relative in [*changed, "MANIFEST.json"]:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".code_fix_tmp")
        shutil.copyfile(SOURCE_ROOT / relative, temporary)
        temporary.replace(destination)
    receipt = {"fix": "evaluation_v4_checked", "applied_unix": time.time(),
               "original_manifest_sha256": old_hash,
               "patched_manifest_sha256": sha(root / "MANIFEST.json"),
               "stopped_processes": stopped, "protocol_files_modified": 0,
               "completed_model_or_prediction_files_modified": 0,
               "selections_requiring_recheck": archived,
               "backup_directory": str(backup), "updated_files": changed}
    (root / "runtime/UPGRADE_V4.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for run in (root / "outputs").glob("*"):
        if (run / "PROTOCOL.json").exists():
            (run / "UPGRADE_V4.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--stop-running", action="store_true",
                        help="Stop run.py processes rooted in this package before applying the fix")
    arguments = parser.parse_args()
    apply(arguments.target.resolve(), arguments.stop_running)
