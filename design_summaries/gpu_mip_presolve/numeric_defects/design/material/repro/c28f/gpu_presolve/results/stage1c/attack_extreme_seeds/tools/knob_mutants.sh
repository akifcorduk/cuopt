#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Part 5: do the wrong engines ps_takes_skewed and ps_subtracts_skewed get a campaign verdict
# with the skew knob? Each is built (release) and linked with the fuzz tool of the review
# branch and the oracle of 6cfddea0e, and run on the seeds of the release campaign
# (first seed 20000000000, <seeds per profile> seeds, one process per run, two at a time)
# with --skew, --skew-singletons and --skew-kept at the default limit. The failures of each
# run are listed; compare.sh sets them against those of the engine.
#   knob_mutants.sh <seeds per profile>
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
count="$1"
ref="$S/export/gpu_presolve"
base="$S/build/release/obj"
work="$S/part5/mutants"
mkdir -p "$work"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$ref/include")
export GPRS_FUZZ_LIST=1
for m in ps_takes_skewed ps_subtracts_skewed; do
  src="$S/mut/src/$m/src"
  out="$work/$m"
  mkdir -p "$out/obj"
  for f in "$src"/*.cpp; do
    n="$(basename "$f" .cpp)"
    if cmp -s "$f" "$ref/src/$n.cpp"; then
      cp "$base/src_$n.o" "$out/obj/src_$n.o"
    else
      c++ "${flags[@]}" "-I$src" -c "$f" -o "$out/obj/src_$n.o" || exit 1
    fi
  done
  rm -f "$out/lib.a"
  ar rcs "$out/lib.a" "$out"/obj/src_*.o
  c++ "${flags[@]}" "$S/knob/release/gprs_fuzz.o" "$base/tests_oracle.o" "$out/lib.a" -o "$out/fuzz" || exit 1
  "$out/fuzz" 20000000000 "$count" --skew > "$out/skew.txt" 2>&1 &
  "$out/fuzz" 20000000000 "$count" --skew-singletons > "$out/skew-singletons.txt" 2>&1 &
  wait
  "$out/fuzz" 20000000000 "$count" --skew-kept > "$out/skew-kept.txt" 2>&1
  echo "$m done $(date +%H:%M:%S)" >> "$work/log.txt"
done
echo finished >> "$work/log.txt"
