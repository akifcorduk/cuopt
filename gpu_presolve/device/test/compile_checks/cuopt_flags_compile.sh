#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Does a CUDA source that includes the engine's headers compile with the options that cuOpt's
# build gives a CUDA source of its mathopt library (cpp/CMakeLists.txt, release build without
# assertions, x86-64, CUDA 12.9), warnings as errors included? The source is the device side of
# the bit test (../bits_device.cu). Compile only; one JSON line per option list.
#
#   cuopt_flags_compile.sh <work directory> <result file (JSON lines)>

set -u -o pipefail

WORK=${1:?usage: cuopt_flags_compile.sh <work directory> <result file>}
OUT=${2:?usage: cuopt_flags_compile.sh <work directory> <result file>}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
G=$HERE/../../..
mkdir -p "$WORK"
: > "$OUT"

# CMake's call of nvcc, the language standard, the build type with CMAKE_CUDA_LINEINFO,
# CMAKE_CUDA_FLAGS, CUOPT_CUDA_FLAGS, what the target adds for position-independent code,
# hidden symbols and OpenMP.
cuopt=(-forward-unknown-to-host-compiler -std=c++20 -O3 -DNDEBUG -lineinfo
  --expt-relaxed-constexpr --expt-extended-lambda
  --Werror=all-warnings --diag-suppress=177 -Werror=cross-execution-space-call
  -Wno-deprecated-declarations -Xcompiler=-Werror --default-stream=per-thread
  -Xcompiler=-Wall -Wno-error=non-template-friend -Xfatbin=-compress-all
  -Xfatbin=--compress-level=3
  -Xcompiler=-march=x86-64-v3 -Xcompiler=-fno-math-errno -Xcompiler=-fno-trapping-math
  -Xcompiler=-fPIC -Xcompiler=-fvisibility=hidden -Xcompiler=-fopenmp)

# compile <label> <further options...>
compile() {
  local label=$1 accepted=true error=""
  shift
  if ! nvcc "${cuopt[@]}" "$@" "-I$G/include" -c "$HERE/../bits_device.cu" \
    -o "$WORK/bits_device.o" 2> "$WORK/compile.err"; then
    accepted=false
    error=$(grep -m1 -i -E "error|fatal" "$WORK/compile.err" | tr -d '"\\' | cut -c1-240)
  fi
  printf '{"check": "cuopt_flags_compile", "label": "%s", "added": "%s", "compiles": %s, "warning_or_error_lines": %s, "error": "%s"}\n' \
    "$label" "$*" "$accepted" "$(grep -c -i -E "warning|error" "$WORK/compile.err")" "$error" >> "$OUT"
}

compile "a CUDA source of cuOpt today"
compile "with the per-source option of the engine sources" -ffp-contract=off
compile "with the per-source option and --fmad=false" -ffp-contract=off --fmad=false
compile "the same for the architectures of a RAPIDS build" -ffp-contract=off --fmad=false \
  "--generate-code=arch=compute_75,code=[compute_75,sm_75]" \
  "--generate-code=arch=compute_80,code=[compute_80,sm_80]" \
  "--generate-code=arch=compute_90,code=[compute_90,sm_90]"
{
  echo "options: ${cuopt[*]}"
  cat "$OUT"
}
