#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# build_release.sh <tree (gpu_presolve dir)> <out dir> <jobs>
# The release library of a tree and its tools gprs_presolve, gprs_fuzz and gprs_numeric, with the
# flags of build_host_local.sh and without the tests: for the exports of the base and of the
# two branches (git archive <commit> gpu_presolve | tar -x -C <dir>), whose engines the gates
# of the merge compare with. Writes <out dir>/release/ as build_host_local.sh does.
set -uo pipefail
tree="$1"; out="$2/release"; jobs="$3"
rm -rf "$out"
mkdir -p "$out/obj"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$tree/include")
if [[ "$(uname -m)" == "x86_64" ]]; then flags+=(-mfma); fi
pids=(); bad=0
for src in "$tree"/src/*.cpp "$tree/tests/oracle.cpp" "$tree/tools/gprs_presolve.cpp" \
  "$tree/tools/gprs_fuzz.cpp" "$tree/tools/gprs_numeric.cpp"; do
  obj="$out/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
  c++ "${flags[@]}" -c "$src" -o "$obj" &
  pids+=("$!")
  if ((${#pids[@]} >= jobs)); then
    for p in "${pids[@]}"; do wait "$p" || bad=1; done
    pids=()
  fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done
if ((bad)); then echo "$tree: does not compile"; exit 1; fi
ar rcs "$out/libgprs_host.a" "$out"/obj/src_*.o
c++ "${flags[@]}" "$out/obj/tools_gprs_presolve.o" "$out/libgprs_host.a" -o "$out/gprs_presolve" || exit 1
for tool in gprs_fuzz gprs_numeric; do
  c++ "${flags[@]}" "$out/obj/tools_$tool.o" "$out/obj/tests_oracle.o" "$out/libgprs_host.a" \
    -o "$out/$tool" || exit 1
done
echo "built $out: libgprs_host.a, gprs_presolve, gprs_fuzz, gprs_numeric"
