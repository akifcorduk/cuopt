#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# identity_fuzz.sh <base gprs_fuzz> <new gprs_fuzz> <out dir> [seeds per profile]
# The generator and the engine in today's position are those of the tool before step M1c:
# the output of the new gprs_fuzz with --subtraction-shift factor against that of the base
# tool, byte for byte, on <seeds> seeds per profile (default 300000, in three parts of a third
# each, PROCS of them at a time, default 3) for each of the eight flag sets of the campaign
# gate. A seed without --free-singletons draws the model that it drew before, and the rounded
# factor is the engine before. Prints one line per flag set and exits with 1 when an output
# differs.
set -uo pipefail
base="$1"
new="$2"
out="$3"
count="${4:-300000}"
part=$((count / 3))
procs="${PROCS:-3}"
mkdir -p "$out"
bad=0
k=0
while read -r name flags; do
  first=$((6300000000000 + k * 100000000))
  k=$((k + 1))
  read -r -a words <<< "$flags"
  for side in base new; do
    pids=()
    for p in 0 1 2; do
      if [[ "$side" == base ]]; then
        "$base" $((first + p * part)) "$part" ${words[@]+"${words[@]}"} \
          > "$out/$name.base.$p.txt" 2>&1 &
      else
        "$new" $((first + p * part)) "$part" ${words[@]+"${words[@]}"} --subtraction-shift factor \
          > "$out/$name.new.$p.txt" 2>&1 &
      fi
      pids+=("$!")
      if ((${#pids[@]} >= procs)); then
        for pid in "${pids[@]}"; do wait "$pid"; done
        pids=()
      fi
    done
    for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
  done
  same=0
  models=0
  for p in 0 1 2; do
    if cmp -s "$out/$name.base.$p.txt" "$out/$name.new.$p.txt"; then same=$((same + 1)); fi
    models=$((models + $(grep -h "^models " "$out/$name.base.$p.txt" | awk '{print $2}')))
  done
  if ((same != 3)); then bad=1; fi
  echo "$name ($flags): first seed $first, $part seeds per profile in each of 3 parts," \
    "$models models, $same of 3 outputs byte-identical," \
    "$(cat "$out/$name".base.*.txt | wc -c | tr -d ' ') bytes"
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
exit $bad
