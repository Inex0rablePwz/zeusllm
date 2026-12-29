#!/usr/bin/env bash
# Build ZeusLLM with CUDA kernels (sm_86) and run unit tests.
# Usage: [ZEUS_BUILD=build-cuda] [ZEUS_JOBS=8] ./scripts/build_cuda.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${ZEUS_BUILD:-$ROOT/build-cuda}"
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DZEUS_BUILD_CUDA=ON
cmake --build "$BUILD" -j"${ZEUS_JOBS:-8}"
ctest --test-dir "$BUILD" --output-on-failure
