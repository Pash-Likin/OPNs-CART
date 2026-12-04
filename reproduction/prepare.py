"""Restore the exact Linux source trees used by the six archived runs."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent / "classification_benchmark"
WORK = HERE.parent / ".reproduction"
ORIGINAL_RUN = {"exhaustive": "classification_w32", "budgeted": "elc_budgeted_24_w32"}
RELEASE_BASE = "https://github.com/Pash-Likin/OPNs-CART/releases/download"
COHORT_TEST_PROTOCOL = "config/original_v4/PROTOCOL.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_asset(path, record):
    return path.is_file() and path.stat().st_size == record["size"] and sha256(path) == record["sha256"]


def get_assets(directory):
    lock = read_json(HERE / "assets.json")
    cache = WORK / "downloads"
    cache.mkdir(exist_ok=True)
    assets = []
    for name, record in lock["assets"].items():
        if directory:
            path = directory / name
        else:
            path = cache / name
            if not check_asset(path, record):
                print(f"Downloading {name}", flush=True)
                with tempfile.TemporaryDirectory(dir=cache) as temporary:
                    partial = Path(temporary) / name
                    url = f"{RELEASE_BASE}/{lock['release']}/{name}"
                    with urlopen(url, timeout=90) as response, partial.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                    if not check_asset(partial, record):
                        raise ValueError(f"Unexpected download size or SHA-256: {name}")
                    partial.replace(path)
        if not check_asset(path, record):
            raise ValueError(f"Missing or invalid reproduction asset: {path}")
        assets.append(path)
    return assets


def extract_assets(assets, target, expected):
    for asset in assets:
        with tarfile.open(asset, "r:gz") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                is_plot = len(path.parts) == 3 and path.parts[:2] == ("environment", "plot-wheels")
                if (not member.isfile() or path.is_absolute() or ".." in path.parts
                        or "\\" in member.name or ":" in member.name
                        or not (member.name in expected or is_plot)):
                    raise ValueError(f"Unexpected member in {asset.name}: {member.name}")
                output = target.joinpath(*path.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, output.open("xb") as stream:
                    shutil.copyfileobj(source, stream)


def verify_snapshot(target, protocol):
    manifest = target / "MANIFEST.json"
    if sha256(manifest) != protocol["package_manifest_sha256"]:
        raise ValueError(f"Wrong archived code version in {target}")
    for name, expected in read_json(manifest)["files"].items():
        path = target / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Archived package file missing or changed: {path}")


def build_edition(edition, assets):
    output = WORK / edition
    protocol = read_json(BENCHMARK / "outputs" / ORIGINAL_RUN[edition] / "PROTOCOL.json")
    if output.exists():
        verify_snapshot(output, protocol)
        if not (output / COHORT_TEST_PROTOCOL).is_file():
            shutil.copyfile(BENCHMARK / COHORT_TEST_PROTOCOL, output / COHORT_TEST_PROTOCOL)
        print(f"Verified existing {output}")
        return
    with ZipFile(HERE / f"{edition}.zip") as overlay, tempfile.TemporaryDirectory(dir=WORK) as temp:
        target = Path(temp) / "snapshot"
        target.mkdir()
        manifest = overlay.read("MANIFEST.json")
        expected = json.loads(manifest)["files"]
        replacements = set(overlay.namelist()) - {"MANIFEST.json"}
        if not replacements <= expected.keys():
            raise ValueError(f"Unexpected archived code paths in {edition}.zip")
        extract_assets(assets, target, expected)
        (target / "MANIFEST.json").write_bytes(manifest)
        for name in expected:
            path = target / name
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if name in replacements:
                path.write_bytes(overlay.read(name))
            else:
                shutil.copyfile(BENCHMARK / name, path)
        fixture = target / COHORT_TEST_PROTOCOL
        fixture.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BENCHMARK / COHORT_TEST_PROTOCOL, fixture)
        verify_snapshot(target, protocol)
        target.rename(output)
    print(f"Prepared and verified {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="Directory containing the three pre-downloaded Release files")
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True)
    assets = get_assets(args.assets)
    for edition in ORIGINAL_RUN:
        build_edition(edition, assets)


if __name__ == "__main__":
    main()
