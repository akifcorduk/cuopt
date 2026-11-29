#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Part 4 b, c: wrong engines just outside the allowances, on the seeds of the triage, with the
# oracle of ff6af6000 (old) and of 6cfddea0e (new), release build.
#   class (a) seeds: ax_bound_x2, ax_bound_x8, ax_bound_x64, ax_bound_mirror, and the engine
#   class (b) seeds and the far point: ax_offset_ulp, ax_offset_ulp_down, and the engine
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
ref="$S/export/gpu_presolve"
base="$S/build/release/obj"
work="$S/mut/seedwork"
mkdir -p "$work"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$ref/include")
python3 -I "$S/mut/my_mutants.py" "$ref/src" "$S/mut/mysrc" ax_bound_mirror > /dev/null
build() { # <name> <src dir>
  local name="$1" src="$2" out="$work/$1"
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
  c++ "${flags[@]}" "$base/tools_gprs_fuzz.o" "$base/tests_oracle.o" "$out/lib.a" -o "$out/fuzz_new"
  c++ "${flags[@]}" "$base/tools_gprs_fuzz.o" "$S/mut/oracle_old.o" "$out/lib.a" -o "$out/fuzz_old"
}
run() { # <engine> <list of seeds: name profile seed option>
  local engine="$1"
  while read -r name profile seed option; do
    [[ -z "$name" ]] && continue
    opt=()
    [[ "$option" != "-" ]] && opt=("$option")
    line="$engine $name $profile $seed $option"
    for oracle in old new; do
      "$work/$engine/fuzz_$oracle" "$seed" 1 ${opt[@]+"${opt[@]}"} --profile "$profile" > "$work/out.txt" 2>&1
      f="$(grep -o 'failures [0-9]*' "$work/out.txt" | head -1)"
      line="$line | $oracle: $f"
    done
    echo "$line"
  done
}
A='a2 open_ends 5302642968 --singletons
a3 huge_parallel 10100538218 -
n1 dense 1000003670828 -
n2 huge_parallel 1000052005627 -
n3 huge_equations 1000052005627 -
n4 dense 1000070054017 -
m4 open_ends 1000294564032 --columns
m6 bounded_continuous 1000427998608 --singletons'
B='b open_ends 403349198 -
n5 huge_parallel 1000074524938 -
n6 huge_equations 1000149468558 --singletons
n7 open_ends 1000110929538 --singletons
n8 equations 1000118664898 --singletons
m1 huge_parallel 1000209869848 --columns
m3 huge_parallel 1000242124018 --columns
m5 huge_parallel 1000342975398 -
m7 huge_equations 1000409012258 --singletons
m8 huge_parallel 1000409012258 --singletons
m9 open_ends 1000407955258 --singletons
n9 huge_parallel 1000130321033 --singletons'
build real "$ref/src"
for m in ax_bound_x2 ax_bound_x8 ax_bound_x64 ax_bound_mirror ax_offset_ulp ax_offset_ulp_down; do
  build "$m" "$S/mut/mysrc/$m/src"
done
for m in real ax_bound_x2 ax_bound_x8 ax_bound_x64 ax_bound_mirror; do
  echo "$A" | run "$m"
done
for m in real ax_offset_ulp ax_offset_ulp_down; do
  echo "$B" | run "$m"
done
