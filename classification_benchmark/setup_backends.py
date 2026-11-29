"""Prepare all five original baselines, including the offline R source closure."""
from pathlib import Path
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from backend_runtime import ROOT, sha, backend_environment


def run(command, environment):
    print("Running", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), env=environment, cwd=ROOT, check=True)


def prepare(reuse_root=None):
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True)
    base_environment = dict(os.environ)
    base_environment["MAMBA_ROOT_PREFIX"] = str(runtime / "mamba_root")
    base_environment["MAKEFLAGS"] = "-j1"
    makevars = runtime / "Makevars"
    makevars.write_text("CXXFLAGS=-O1 -fPIC\nCXX11FLAGS=-O1 -fPIC\nCXX14FLAGS=-O1 -fPIC\nCXX17FLAGS=-O1 -fPIC\nCXX20FLAGS=-O1 -fPIC\nCFLAGS=-O2 -fPIC\nFFLAGS=-O2 -fPIC\n", encoding="utf-8")
    base_environment["R_MAKEVARS_USER"] = str(makevars)
    if os.name == "nt":
        if reuse_root is None:
            raise RuntimeError("Windows smoke checks require --reuse-root pointing to the existing Windows backend package")
        origin = Path(reuse_root).resolve()
        data = {"elc": str(origin / "runtime/bin/elc_cli.exe"), "elc_mode": "legacy_cli",
                "rscript": str(origin / "runtime/r/lib/R/bin/x64/Rscript.exe"),
                "r_library": str(origin / "runtime/R_library"),
                "r_home": str(origin / "runtime/r/lib/R"),
                "path_prefixes": [str(origin / relative) for relative in
                                  ("runtime/Library/bin", "runtime/python/Library/bin", "runtime/r/lib/R/bin/x64")],
                "library_prefixes": []}
    else:
        if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
            raise RuntimeError("The bundled offline R environment targets Linux x86_64")
        manager = ROOT / "environment/micromamba-linux-64"
        manager.chmod(0o755)
        prefix = Path(reuse_root).resolve() / ".r_env" if reuse_root else ROOT / ".r_env"
        if reuse_root is None and not (prefix / "conda-meta/history").exists():
            template = (ROOT / "environment/conda-r-local-explicit.template").read_text(encoding="utf-8")
            explicit = runtime / "conda-r-local.explicit"
            lines = []
            for line in template.splitlines():
                if "conda_pkgs/" in line:
                    name, checksum = line.split("conda_pkgs/", 1)[1].split("#", 1)
                    line = (ROOT / "environment/conda_pkgs" / name).as_uri() + "#" + checksum
                lines.append(line)
            explicit.write_text("\n".join(lines) + "\n", encoding="utf-8")
            run([manager, "create", "--offline", "--yes", "--prefix", prefix, "--file", explicit], base_environment)
        if not (prefix / "bin/Rscript").exists():
            raise RuntimeError(f"Rscript missing in {prefix}")
        library = Path(reuse_root).resolve() / "runtime/R_library" if reuse_root else runtime / "R_library"
        data = {"elc": str(runtime / "bin/elc_cli"), "elc_mode": "timed_cli",
                "rscript": str(prefix / "bin/Rscript"), "r_library": str(library),
                "r_home": str(prefix / "lib/R"), "path_prefixes": [str(prefix / "bin")],
                "library_prefixes": [str(prefix / "lib")]}
        environment = backend_environment(data)
        environment.update({key: base_environment[key] for key in
                            ("MAMBA_ROOT_PREFIX", "MAKEFLAGS", "R_MAKEVARS_USER")})
        if reuse_root is None:
            run([manager, "run", "--prefix", prefix, "Rscript", "--vanilla", ROOT / "backend/install_r.R", ROOT], environment)
        run([manager, "run", "--prefix", prefix, "bash", ROOT / "backend/build_elc.sh"], environment)
    for name in ("elc", "rscript"):
        if not Path(data[name]).is_file():
            raise RuntimeError(f"Native backend missing: {data[name]}")
        data[name + "_sha256"] = sha(data[name])
    probe_expression = ('cat(jsonlite::toJSON(list(R=R.version.string,ODRF=as.character(packageVersion("ODRF")),'
                        'jsonlite=as.character(packageVersion("jsonlite"))),auto_unbox=TRUE))')
    probe = subprocess.run([data["rscript"], "--vanilla", "-e", probe_expression],
                           env=backend_environment(data), capture_output=True, text=True, check=True)
    data["r_probe"] = json.loads(probe.stdout)
    if data["r_probe"]["ODRF"] != "0.0.5":
        raise RuntimeError("The original ODT baseline uses ODRF 0.0.5")
    data["prepared_unix"] = time.time()
    temporary = runtime / "BACKENDS.json.tmp"
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(runtime / "BACKENDS.json")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-root", help="Existing original Linux or Windows backend package")
    arguments = parser.parse_args()
    print(json.dumps(prepare(arguments.reuse_root), ensure_ascii=False, indent=2))
