#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# g4_campaign.sh <tree (gpu_presolve dir)> <base gprs_fuzz> <new gprs_fuzz> <out dir> [seeds]
# Gate G4 of step M1c: gprs_fuzz through tools/run_campaign.sh with PROCS processes (default 3)
# and GPRS_FUZZ_LIST=1, <seeds> seeds per profile (default 200001: 3,000,015 models) per flag set,
# the engine before the step (base) and the branch (exact) on the same seeds. The eight flag
# sets of the gate, then the sets with --free-singletons, which the tool before the step does
# not have: there the branch with today's position pinned (--pin subtraction_shift_factor)
# stands for the base.
# Then g4_compare.py.
set -uo pipefail
tree="$1"
base="$2"
new="$3"
out="$4"
count="${5:-200001}"
procs="${PROCS:-3}"
mkdir -p "$out"
export GPRS_FUZZ_LIST=1
log="$out/log.txt"
echo "$(date +%H:%M:%S) start, $count seeds per profile" >> "$log"
run() { # <name> <binary> <first seed> [flags]
  local name="$1" bin="$2" first="$3"
  shift 3
  local t0=$SECONDS
  bash "$tree/tools/run_campaign.sh" "$bin" "$out/$name" "$first" "$count" "$procs" "$@" \
    > "$out/$name.txt" 2>&1
  local code=$?
  echo "$(date +%H:%M:%S) $name: exit $code in $((SECONDS - t0)) s, first seed $first, flags '$*', $(head -1 "$out/$name.txt")" >> "$log"
}
k=0
while read -r name flags; do
  first=$((6200000000000 + k * 100000000))
  k=$((k + 1))
  read -r -a words <<< "$flags"
  run "base_$name" "$base" "$first" ${words[@]+"${words[@]}"}
  run "exact_$name" "$new" "$first" ${words[@]+"${words[@]}"}
done << 'EOF'
plain
columns --columns
singletons --singletons
singletons_switches --singletons --switches
probing_switches --probing --switches
skew --skew
skew_singletons --skew-singletons
skew_kept --skew-kept
EOF
while read -r name flags; do
  first=$((6200000000000 + k * 100000000))
  k=$((k + 1))
  read -r -a words <<< "$flags"
  # Today's position: pinned as a value of the table, and set for every presolve where
  # --switches draws the values (a pinned value stands in the place of the draw).
  today=(--pin subtraction_shift_factor)
  if [[ "$flags" == *--switches* ]]; then today=(--subtraction-shift factor); fi
  run "factor_$name" "$new" "$first" ${words[@]+"${words[@]}"} "${today[@]}"
  run "exact_$name" "$new" "$first" ${words[@]+"${words[@]}"}
done << 'EOF'
free --free-singletons
free_switches --free-singletons --switches
free_singletons --free-singletons --singletons
free_columns --free-singletons --columns
free_skew_singletons --free-singletons --skew-singletons
EOF
echo "$(date +%H:%M:%S) end" >> "$log"
python3 "$tree/results/numeric/m1c/tools/g4_compare.py" "$out" | tee "$out/table.txt"
