#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# seeds.sh <base build root> <head build root> <out dir>
# The campaign seeds on the engine of the project branch (base: its own oracle, before the
# allowances) and on the integrated engine (head), release and assertion build, one process:
#   t  the 22 seeds of the triage (results/stage1c/triage_extreme_seeds/seeds/list.txt)
#   n  the 18 of the first node campaign (results/stage1c/campaign/s1c_m1_big1/*.failures.txt)
#   s  the 11 of the second node campaign (s1c_m1sw_sw1), with --switches
# The profile option of a node seed is that of its run: the first seed of the run is the
# campaign's first seed plus 1e8 times 0 (plain), 1 (--singletons), 2 (--columns), and the
# same three again for the assertion runs (3, 4, 5).
# One line per run: set name profile seed options | engine build | exit code, failures | the
# first FAIL line.
set -uo pipefail
base="$1"
head="$2"
out="$3"
mkdir -p "$out"
: > "$out/seeds.txt"
run() { # <set> <name> <profile> <seed> <options...>
  local set="$1" name="$2" profile="$3" seed="$4"
  shift 4
  local engine build bin text code fail
  for engine in base head; do
    for build in release assert; do
      bin="$base/$build/gprs_fuzz"
      [[ "$engine" == head ]] && bin="$head/$build/gprs_fuzz"
      text="$("$bin" "$seed" 1 "$@" --profile "$profile" 2>&1)"
      code=$?
      fail="$(printf '%s\n' "$text" | grep '^FAIL' | head -1 | cut -c1-260)"
      echo "$set $name $profile $seed [$*] | $engine $build | exit $code, $(printf '%s\n' "$text" | grep -o 'failures [0-9]*' | head -1) | $fail" >> "$out/seeds.txt"
    done
  done
}
while read -r name profile seed option; do
  [[ -z "$name" ]] && continue
  opt=()
  [[ "$option" != "-" ]] && opt=("$option")
  run t "$name" "$profile" "$seed" ${opt[@]+"${opt[@]}"}
done <<'EOF'
a1 huge_parallel 32077278 --singletons
a2 open_ends 5302642968 --singletons
a3 huge_parallel 10100538218 -
b open_ends 403349198 -
n1 dense 1000003670828 -
n2 huge_parallel 1000052005627 -
n3 huge_equations 1000052005627 -
n4 dense 1000070054017 -
n5 huge_parallel 1000074524938 -
n6 huge_equations 1000149468558 --singletons
n7 open_ends 1000110929538 --singletons
n8 equations 1000118664898 --singletons
n9 huge_parallel 1000130321033 --singletons
m1 huge_parallel 1000209869848 --columns
m2 huge_parallel 1000213883241 --columns
m3 huge_parallel 1000242124018 --columns
m4 open_ends 1000294564032 --columns
m5 huge_parallel 1000342975398 -
m6 bounded_continuous 1000427998608 --singletons
m7 huge_equations 1000409012258 --singletons
m8 huge_parallel 1000409012258 --singletons
m9 open_ends 1000407955258 --singletons
EOF
# The node campaigns: profile and seed from the FAIL lines of the stored failure files.
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_6b42f600-a56-1/gpu_presolve
node() { # <set> <campaign dir> <first seed of the campaign> <extra option or empty>
  local set="$1" dir="$2" first="$3" extra="$4" k=0
  grep -h '^FAIL' "$dir"/*.failures.txt | awk '{print $3, $5}' | sort -k2,2n -k1,1 |
    while read -r profile seed; do
      k=$((k + 1))
      kind=$(((seed - first) / 100000000 % 3))
      opt=()
      [[ $kind -eq 1 ]] && opt=(--singletons)
      [[ $kind -eq 2 ]] && opt=(--columns)
      [[ -n "$extra" ]] && opt+=("$extra")
      run "$set" "$set$k" "$profile" "$seed" ${opt[@]+"${opt[@]}"}
    done
}
node n "$W/results/stage1c/campaign/s1c_m1_big1" 1000000000000 ""
node s "$W/results/stage1c/campaign/s1c_m1sw_sw1" 2000000000000 --switches
echo "runs $(wc -l < "$out/seeds.txt" | tr -d ' ')" >> "$out/seeds.txt"
