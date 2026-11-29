"""Read existing fit records and process activity into a compact diagnostic archive."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import json
import statistics
import time
import zipfile
import psutil


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def matching_processes(root):
    found = {}
    for process in psutil.process_iter():
        try:
            command = process.cmdline()
            if not command or not Path(command[0]).name.lower().startswith(("python", "pypy")):
                continue
            scripts = [index for index, argument in enumerate(command) if Path(argument).name == "run.py"]
            if not scripts:
                continue
            index = scripts[0]
            if "-c" in command[:index] or "-m" in command[:index]:
                continue
            if index + 1 >= len(command) or command[index + 1] not in ("run", "_job"):
                continue
            directory = Path(process.cwd())
            if (directory / command[index]).resolve() != root / "run.py":
                continue
            for member in [process, *process.children(recursive=True)]:
                found[member.pid] = member
        except (psutil.Error, OSError, ValueError):
            continue
    return list(found.values())


def diagnose(root, run_id, datasets):
    run = root / "outputs" / run_id
    protocol = read_json(run / "PROTOCOL.json")
    if protocol is None:
        raise ValueError(f"Run protocol missing: {run}")
    selected = datasets or protocol["datasets"]
    if not set(selected) <= set(protocol["datasets"]):
        raise ValueError("Requested dataset is outside this run")
    groups = defaultdict(list)
    job_counts = defaultdict(Counter)
    attachments = []
    errors = []
    for dataset in selected:
        task = run / "runs" / dataset
        for path in sorted(task.glob("*/outer_*/JOB.json")):
            record = read_json(path)
            if record:
                job_counts[path.parent.parent.name][record["status"]] += 1
        for path in sorted(task.glob("*/outer_*/*/fit.json")):
            record = read_json(path)
            if not record:
                continue
            binding = record.get("binding", {})
            method = binding.get("variant", path.parents[2].name)
            stage = binding.get("stage", "unknown")
            groups[method, stage].append(record)
            if record.get("status") != "COMPLETED":
                if len(errors) < 30:
                    errors.append({"path": path.relative_to(run).as_posix(),
                                   "status": record.get("status"),
                                   "elapsed_seconds": record.get("elapsed_seconds"),
                                   "peak_RSS_bytes": record.get("resources", {}).get("peak_process_RSS_bytes"),
                                   "traceback": record.get("traceback", "")[-6000:]})
                    attachments.append(path)
                    backend_log = path.parent / "backend.log"
                    if backend_log.exists():
                        attachments.append(backend_log)
        for path in sorted(task.glob("*/outer_*/JOB.json")):
            record = read_json(path)
            if record and record.get("status") == "PROCESS_FAILED":
                attachments.extend(sorted(path.parent.glob("process_*.log"))[-2:])
    summaries = []
    for (method, stage), records in sorted(groups.items()):
        elapsed = [item["elapsed_seconds"] for item in records if item.get("elapsed_seconds") is not None]
        fits = [item["fit_seconds"] for item in records if item.get("fit_seconds") is not None]
        replay = [item["replay_seconds"] for item in records if item.get("replay_seconds") is not None]
        summaries.append({"method": method, "stage": stage,
                          "fit_status_counts": dict(Counter(item["status"] for item in records)),
                          "elapsed_seconds_sum": sum(elapsed),
                          "elapsed_seconds_median": statistics.median(elapsed) if elapsed else None,
                          "fit_seconds_sum": sum(fits),
                          "fit_seconds_median": statistics.median(fits) if fits else None,
                          "replay_seconds_sum": sum(replay)})
    processes = matching_processes(root)
    for process in processes:
        try:
            process.cpu_percent()
        except psutil.Error:
            pass
    time.sleep(1)
    activity = []
    for process in processes:
        try:
            activity.append({"pid": process.pid, "name": process.name(),
                             "command": process.cmdline(), "cpu_percent_one_second": process.cpu_percent(),
                             "RSS_bytes": process.memory_info().rss,
                             "age_seconds": time.time() - process.create_time()})
        except psutil.Error:
            continue
    report = {"run_id": run_id, "datasets_scanned": selected,
              "profile": protocol["profile"], "planned_jobs": protocol["planned_jobs"],
              "resource_limits": {key: protocol.get(key) for key in
                                  ("rss_gb", "inner_seconds", "final_seconds", "workers_initial")},
              "status": read_json(run / "STATUS.json"),
              "job_status_counts_by_method": {key: dict(value) for key, value in job_counts.items()},
              "fit_timing_by_method_and_stage": summaries,
              "first_failed_fit_records": errors,
              "active_processes": activity,
              "host_memory_available_bytes": psutil.virtual_memory().available,
              "host_swap_used_bytes": psutil.swap_memory().used,
              "cgroup_limits": {str(path): path.read_text(encoding="utf-8").strip()
                                for path in (Path("/sys/fs/cgroup/cpu.max"), Path("/sys/fs/cgroup/memory.max"),
                                             Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
                                             Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")) if path.is_file()},
              "memory_scope_note": "Host counters may exceed a container's cgroup allocation"}
    output = run / "diagnostics"
    output.mkdir(exist_ok=True)
    summary = output / "DIAGNOSTICS.json"
    summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    archive = output / "diagnostics.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(summary, "DIAGNOSTICS.json")
        for path in [run / "PROTOCOL.json", run / "ENVIRONMENT.json", run / "STATUS.json", run / "EXECUTIONS.jsonl"]:
            if path.exists():
                bundle.write(path, path.name)
        for path in sorted(set(attachments)):
            bundle.writestr(path.relative_to(run).as_posix(), path.read_bytes()[-65536:])
    print(json.dumps({"job_counts": report["job_status_counts_by_method"],
                      "fit_timings": summaries, "diagnostic_archive": str(archive)}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset", action="append")
    arguments = parser.parse_args()
    if any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in arguments.run_id):
        parser.error("Invalid run-id")
    diagnose(arguments.root.resolve(), arguments.run_id, arguments.dataset)
