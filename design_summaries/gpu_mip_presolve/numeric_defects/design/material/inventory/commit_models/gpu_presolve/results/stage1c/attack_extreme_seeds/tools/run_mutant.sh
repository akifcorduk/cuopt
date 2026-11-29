#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# run_mutant.sh <name> <mutant src dir> <work dir> [fuzz options sets file]
# Builds the engine of <mutant src dir> (release flags of build_host_local.sh, only the sources
# that differ from the committed engine are compiled again), links it with the fuzz tool and
#   new: the oracle of 6cfddea0e      old: the oracle of ff6af6000 (tests/oracle.cpp, oracle.hpp)
# and runs the campaign of the start commit's table of wrong engines with each: first seed
# 8000000000, 32,000 seeds per profile, no option, --singletons, --columns (1,440,000 models).
# Appends one line per oracle to <work dir>/table.txt:
#   name oracle build models oracle_failures structure second sides accepted
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
name="$1"
src="$2"
work="$3"
ref="$S/export/gpu_presolve"
base="$S/build/release/obj"
out="$work/$name"
mkdir -p "$out/obj"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$ref/include")

all=0
for h in "$src"/*.hpp; do
  cmp -s "$h" "$ref/src/$(basename "$h")" || all=1
done
pids=()
ok=1
for f in "$src"/*.cpp; do
  n="$(basename "$f" .cpp)"
  if [[ $all -eq 0 ]] && cmp -s "$f" "$ref/src/$n.cpp"; then
    cp "$base/src_$n.o" "$out/obj/src_$n.o"
    continue
  fi
  c++ "${flags[@]}" "-I$src" -c "$f" -o "$out/obj/src_$n.o" 2> "$out/compile_$n.txt" &
  pids+=("$!")
  if ((${#pids[@]} >= 2)); then
    for p in "${pids[@]}"; do wait "$p" || ok=0; done
    pids=()
  fi
done
if ((${#pids[@]} > 0)); then
  for p in "${pids[@]}"; do wait "$p" || ok=0; done
fi
if [[ $ok -eq 0 ]]; then
  echo "$name - build_failed" >> "$work/table.txt"
  exit 0
fi
rm -f "$out/lib.a"
ar rcs "$out/lib.a" "$out"/obj/src_*.o
c++ "${flags[@]}" "$base/tools_gprs_fuzz.o" "$base/tests_oracle.o" "$out/lib.a" -o "$out/fuzz_new" || exit 1
c++ "${flags[@]}" "$base/tools_gprs_fuzz.o" "$S/mut/oracle_old.o" "$out/lib.a" -o "$out/fuzz_old" || exit 1

run() { # <oracle> <tag> [option]
  local oracle="$1" tag="$2"
  shift 2
  "$out/fuzz_$oracle" 8000000000 32000 "$@" > "$out/$oracle.$tag.txt" 2>&1
  echo "$?" > "$out/$oracle.$tag.exit"
}
run new plain &
run new sing --singletons &
wait
run new cols --columns &
run old plain &
wait
run old sing --singletons &
run old cols --columns &
wait
for oracle in old new; do
  cat "$out/$oracle".{plain,sing,cols}.txt | awk -v name="$name" -v oracle="$oracle" '
    /^models / {m += $2; f += $8}
    /^structure / {s += $5}
    /^crush / {c += $15}
    /^sides / {d += $7}
    /^accepted / {a += $5 + $9}
    END {printf "%s %s ok models %d oracle %d structure %d second %d sides %d accepted %d", name, oracle, m, f, s, c, d, a}' >> "$work/table.txt"
  crashed=0
  for t in plain sing cols; do
    code="$(cat "$out/$oracle.$t.exit")"
    [[ "$code" != 0 && "$code" != 1 ]] && crashed=1
  done
  echo " crashed $crashed" >> "$work/table.txt"
done
rm -rf "$out/obj" "$out/lib.a" "$out/fuzz_new" "$out/fuzz_old"
