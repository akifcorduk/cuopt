#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# M0 probe "state without history": builds libgprs_host.a, gprs_presolve and the bit tests
# (probe_bits) of this source tree with the flags of build_host_local.sh, release or with
# assertions, without CMake.
#
#   build.sh <out dir> [release|assert]
#
# Environment: CXX (default c++), JOBS (default 3).

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="${1:?usage: build.sh <out dir> [release|assert]}"
kind="${2:-release}"
cxx="${CXX:-c++}"
jobs="${JOBS:-3}"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$here/include")
if [[ "$(uname -m)" == "x86_64" ]]; then
  flags+=(-mfma)
fi
if [[ "$kind" == "assert" ]]; then
  flags+=(-DGPRS_ASSERT=1)
fi
mkdir -p "$out/obj"
pids=()
objects=()
for src in "$here"/src/*.cpp "$here/tools/gprs_presolve.cpp"; do
  obj="$out/obj/$(basename "$src" .cpp).o"
  if [[ "$src" != "$here/tools/gprs_presolve.cpp" ]]; then
    objects+=("$obj")
  fi
  "$cxx" "${flags[@]}" -c "$src" -o "$obj" &
  pids+=("$!")
  if ((${#pids[@]} >= jobs)); then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in "${pids[@]:-}"; do
  if [[ -n "$pid" ]]; then wait "$pid"; fi
done
rm -f "$out/libgprs_host.a"
ar rcs "$out/libgprs_host.a" "${objects[@]}"
"$cxx" "${flags[@]}" "$out/obj/gprs_presolve.o" "$out/libgprs_host.a" -o "$out/gprs_presolve"
"$cxx" "${flags[@]}" "$here/tools/m0_probe_state/probe_bits.cpp" "$out/libgprs_host.a" \
  -o "$out/probe_bits"
echo "built $out/gprs_presolve and $out/probe_bits ($kind)"
