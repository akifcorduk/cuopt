#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Release build of the host library and of the two tools the probe runs use (gprs_presolve,
# gprs_strength), without CMake and without the tests, with the flags of build_host_local.sh.
# A source is compiled again when it or a header is newer than its object.
#
#   build_probe.sh <build dir>
#
# Environment: CXX (default c++), JOBS (default 3), DEFINE (for a build with assertions:
# -DGPRS_ASSERT=1, into its own build directory), FUZZ (1: also gprs_fuzz with the exact
# oracle of tests/oracle.cpp).

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
out="$1"
cxx="${CXX:-c++}"
jobs="${JOBS:-3}"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$root/include")
if [[ "$(uname -m)" == "x86_64" ]]; then
  flags+=(-mfma)
fi
if [[ -n "${DEFINE:-}" ]]; then
  flags+=("$DEFINE")
fi
mkdir -p "$out/obj"

newest_header="$(ls -t "$root"/include/gprs/*.hpp "$root"/src/*.hpp "$root"/tools/*.hpp | head -1)"
pids=()
sources=("$root"/src/*.cpp "$root/tools/gprs_presolve.cpp" "$root/tools/gprs_strength.cpp")
if [[ "${FUZZ:-0}" == 1 ]]; then
  sources+=("$root/tools/gprs_fuzz.cpp" "$root/tests/oracle.cpp")
fi
for src in "${sources[@]}"; do
  [[ -f "$src" ]] || continue
  obj="$out/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
  if [[ -f "$obj" && "$obj" -nt "$src" && "$obj" -nt "$newest_header" ]]; then
    continue
  fi
  "$cxx" "${flags[@]}" -c "$src" -o "$obj" &
  pids+=("$!")
  if ((${#pids[@]} >= jobs)); then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
if ((${#pids[@]} > 0)); then
  for pid in "${pids[@]}"; do wait "$pid"; done
fi
rm -f "$out/libgprs_host.a"
ar rcs "$out/libgprs_host.a" "$out"/obj/src_*.o
"$cxx" "${flags[@]}" "$out/obj/tools_gprs_presolve.o" "$out/libgprs_host.a" -o "$out/gprs_presolve"
if [[ -f "$out/obj/tools_gprs_strength.o" ]]; then
  "$cxx" "${flags[@]}" "$out/obj/tools_gprs_strength.o" "$out/libgprs_host.a" -o "$out/gprs_strength"
fi
if [[ "${FUZZ:-0}" == 1 ]]; then
  "$cxx" "${flags[@]}" "$out/obj/tools_gprs_fuzz.o" "$out/obj/tests_oracle.o" \
    "$out/libgprs_host.a" -o "$out/gprs_fuzz"
fi
echo "== built $out"
