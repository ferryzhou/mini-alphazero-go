#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
g++ -O3 -march=native -std=c++17 -Wall -Wextra -shared -fPIC \
    "$ROOT/cpp/bindings.cpp" \
    -o "$ROOT/azgo/libgo_engine.so"

echo "Built $ROOT/azgo/libgo_engine.so"
ls -lh "$ROOT/azgo/libgo_engine.so"
