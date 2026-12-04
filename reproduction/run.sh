#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/.reproduction"
PYTHON="${OPNS_PYTHON:-python3.13}"
PY="$WORK/.venv/bin/python"
WORKERS="${OPNS_WORKERS:-32}"
MODE="${1:-smoke}"

case "$MODE" in
    smoke|all|classification_w32|elc_budgeted_24_w32|structure_w32|search_budget_fixed_w32|search_budget_retuned_w32|capacity_w32) ;;
    *) printf 'Unknown run: %s\n' "$MODE" >&2; exit 64 ;;
esac

if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    printf '%s\n' 'Native reproduction requires Linux x86_64.' >&2
    exit 64
fi

if [[ ! -f "$WORK/exhaustive/MANIFEST.json" || ! -f "$WORK/budgeted/MANIFEST.json" ]]; then
    "$PYTHON" -B "$ROOT/reproduction/prepare.py"
fi

"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) else "The frozen wheels require Python 3.13")'
if [[ ! -x "$PY" ]]; then
    "$PYTHON" -m venv "$WORK/.venv"
fi
if [[ ! -f "$WORK/.venv/.opns-dependencies-ready" ]]; then
    ENVIRONMENT="$WORK/exhaustive/environment"
    "$PY" -m pip install --no-index --require-hashes --find-links "$ENVIRONMENT/wheels/linux-64" \
        -r "$ENVIRONMENT/requirements-linux-hashed.txt"
    "$PY" -m pip install --no-index --no-deps --require-hashes --find-links "$ENVIRONMENT/plot-wheels" \
        -r "$ENVIRONMENT/plot-wheels/requirements.txt"
    "$PY" -m pip check
    touch "$WORK/.venv/.opns-dependencies-ready"
fi

setup() (
    cd "$WORK/$1"
    "$PY" -B run.py doctor
    if [[ ! -f runtime/BACKENDS.json ]]; then
        if [[ "$1" == budgeted && -f "$WORK/exhaustive/runtime/BACKENDS.json" ]]; then
            "$PY" -B setup_backends.py --reuse-root "$WORK/exhaustive"
        else
            "$PY" -B setup_backends.py
        fi
    fi
    "$PY" -B check_backends.py
)

run() (
    local edition="$1" id="$2" preset="$3" profile="$4" rc=0
    shift 4
    cd "$WORK/$edition"
    local resume=()
    if [[ -f "outputs/$id/PROTOCOL.json" ]]; then
        resume+=(--resume)
    fi
    "$PY" -B run.py run --run-id "$id" --preset "$preset" --profile "$profile" \
        --cohort paper24_grouped --selection-metric macro_f1 \
        --workers "$WORKERS" --inner-seconds 600 --final-seconds 3600 --rss-gb 2 --cache-mb 64 \
        "${resume[@]}" "$@" || rc=$?
    if [[ "$id" == classification_w32 && "$rc" == 2 ]]; then
        "$PY" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "INCOMPLETE")' \
            "outputs/$id/STATUS.json"
    else
        return "$rc"
    fi
)

case "$MODE" in
    smoke)
        setup exhaustive
        setup budgeted
        run exhaustive smoke_exhaustive study retuned --datasets pmlb_appendicitis --repeats 1
        run budgeted smoke_budgeted study retuned --datasets pmlb_appendicitis --repeats 1 \
            --variants fast_exact,cart_elc_budgeted
        ;;
    all)
        setup exhaustive
        setup budgeted
        run exhaustive classification_w32 study retuned --repeats 5
        run budgeted elc_budgeted_24_w32 study retuned --repeats 5 --variants fast_exact,cart_elc_budgeted
        run exhaustive structure_w32 structure retuned --repeats 5
        run exhaustive search_budget_fixed_w32 budget fixed --repeats 5
        run exhaustive search_budget_retuned_w32 budget retuned --repeats 5
        run exhaustive capacity_w32 capacity retuned --repeats 5
        "$PY" -B "$ROOT/reproduction/merge_main.py"
        ;;
    classification_w32) setup exhaustive; run exhaustive "$MODE" study retuned --repeats 5 ;;
    elc_budgeted_24_w32) setup budgeted; run budgeted "$MODE" study retuned --repeats 5 --variants fast_exact,cart_elc_budgeted ;;
    structure_w32) run exhaustive "$MODE" structure retuned --repeats 5 ;;
    search_budget_fixed_w32) run exhaustive "$MODE" budget fixed --repeats 5 ;;
    search_budget_retuned_w32) run exhaustive "$MODE" budget retuned --repeats 5 ;;
    capacity_w32) run exhaustive "$MODE" capacity retuned --repeats 5 ;;
esac
