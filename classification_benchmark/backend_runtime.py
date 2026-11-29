"""Configured native baseline runtimes and their frozen identities."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configuration(required=True):
    path = ROOT / "runtime/BACKENDS.json"
    if not path.exists():
        if required:
            raise RuntimeError("Native baseline setup is required. Run python setup_backends.py")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    for name in ("elc", "rscript"):
        if sha(data[name]) != data[name + "_sha256"]:
            raise RuntimeError(f"Configured backend changed: {data[name]}")
    return data


def backend_environment(data):
    result = dict(os.environ)
    for name in ("R_LIBS", "R_LIBS_SITE", "R_HOME", "R_ARCH"):
        result.pop(name, None)
    result["R_LIBS_USER"] = data["r_library"]
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        result[name] = "1"
    directories = data.get("path_prefixes", [])
    result["PATH"] = os.pathsep.join([*directories, result.get("PATH", "")])
    if data.get("library_prefixes"):
        result["LD_LIBRARY_PATH"] = os.pathsep.join([*data["library_prefixes"], result.get("LD_LIBRARY_PATH", "")])
    if data.get("r_home"):
        result["R_HOME"] = data["r_home"]
    if os.name == "nt":
        result["R_ARCH"] = "/x64"
    temporary = ROOT / "runtime/tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    for name in ("TMPDIR", "TEMP", "TMP"):
        result[name] = str(temporary)
    return result


def identity():
    data = configuration()
    return {"configuration_sha256": sha(ROOT / "runtime/BACKENDS.json"),
            "elc_sha256": data["elc_sha256"], "elc_mode": data["elc_mode"],
            "rscript_sha256": data["rscript_sha256"], "r": data["r_probe"],
            "source_threads_setting": 1,
            "elc_thread_note": "Revised timed CLI evaluates candidates sequentially when source_threads_setting is one"}
