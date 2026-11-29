"""Execute all six real backends on a small multiclass fold."""
from pathlib import Path
import argparse
import json
import tempfile
import time
import numpy as np
from run import ROOT, STUDY_VARIANTS, FIXED, BASELINE_FIXED, fit_one, write
from backend_runtime import identity


def check():
    random = np.random.default_rng(812601)
    X = random.normal(size=(72, 4))
    X[0, 1] = np.nan
    labels = np.tile(np.arange(3), 24)
    train, test = np.arange(54), np.arange(54, 72)
    protocol = {"cache_mb": 64, "rss_gb": 2, "inner_seconds": 120, "final_seconds": 120}
    results = []
    (ROOT / "runtime/tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="six_backends_", dir=ROOT / "runtime/tmp") as temporary:
        for variant in STUDY_VARIANTS:
            binding = {"stage": "final", "variant": variant, "seed": 812601,
                       "parameters": FIXED if variant == "fast_exact" else BASELINE_FIXED[variant],
                       "protocol_sha256": "synthetic_backend_check", "dataset": "synthetic_multiclass",
                       "outer": 0, "configuration": 0, "inner": None}
            started = time.perf_counter()
            record = fit_one(Path(temporary) / variant, protocol, binding,
                             X, labels, train, test, False)
            result = {"variant": variant, "status": record["status"],
                      "seconds": time.perf_counter() - started}
            if record["status"] == "COMPLETED":
                result.update({key: record[key] for key in ("accuracy", "macro_f1", "weighted_f1")})
                result["fit_timing_scope"] = record["fit_timing_scope"]
                if variant in ("cart_elc", "odt"):
                    result.update({key: record["complexity"][key] for key in ("nodes", "leaves", "depth")})
                    result["native_timing_scope"] = record["complexity"]["fit_timing_scope"]
            else:
                result["error"] = record.get("traceback", record["status"])
            results.append(result)
            print(variant, record["status"], flush=True)
    report = {"scope": "real backend synthetic smoke, not benchmark performance",
              "backend_identity": identity(), "methods": results,
              "all_six_passed": len(results) == 6 and all(row["status"] == "COMPLETED" for row in results)}
    write(ROOT / "runtime/SIX_BACKEND_CHECK.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = check()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["all_six_passed"] else 2)
