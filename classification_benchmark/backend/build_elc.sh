#!/usr/bin/env bash
set -euo pipefail
OPNS_BUILD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$OPNS_BUILD_ROOT"
mkdir -p runtime/bin
OPNS_CXX="${CXX:-g++}"
"$OPNS_CXX" -std=c++17 -O2 -pthread backend/elc_cli.cpp vendor/cart_elc/src/ELCClassifier.cpp vendor/cart_elc/src/TreeNode.cpp -o runtime/bin/elc_cli
"$OPNS_CXX" --version > runtime/compiler_version.txt
chmod u+x runtime/bin/elc_cli
