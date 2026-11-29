#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# build_merge.sh <jobs>: the release library, gprs_numeric and gprs_fuzz of the scratch merge
# of M1 and M3 (attack/merge/gpu_presolve), no tests.
set -u
A="${ATTACK_DIR:?the scratch directory of the review}"
here="$A/merge/gpu_presolve"
out="$A/build_merge"
jobs="$1"
rm -rf "$out"
mkdir -p "$out/obj"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$here/include")
pids=()
bad=0
for src in "$here"/src/*.cpp "$here/tests/oracle.cpp" "$here/tools/gprs_numeric.cpp" "$here/tools/gprs_fuzz.cpp"; do
  obj="$out/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
  c++ "${flags[@]}" -c "$src" -o "$obj" &
  pids+=("$!")
  if ((${#pids[@]} >= jobs)); then
    for p in "${pids[@]}"; do wait "$p" || bad=1; done
    pids=()
  fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done
if ((bad)); then echo "does not compile"; exit 1; fi
ar rcs "$out/libgprs_host.a" "$out"/obj/src_*.o
c++ "${flags[@]}" "$out/obj/tools_gprs_numeric.o" "$out/obj/tests_oracle.o" "$out/libgprs_host.a" -o "$out/gprs_numeric" || exit 1
c++ "${flags[@]}" "$out/obj/tools_gprs_fuzz.o" "$out/obj/tests_oracle.o" "$out/libgprs_host.a" -o "$out/gprs_fuzz" || exit 1
echo "built $out/gprs_numeric and gprs_fuzz"
