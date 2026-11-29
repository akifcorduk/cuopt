#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# run_knobs.sh <campaign.py> <driver> <out root> <seed> <count> [flags of campaign.py run]
# The models of one seed without a knob and with each knob planted in every model, three
# processes at a time; prints one line of totals per run.
set -uo pipefail
tool="$1"; driver="$2"; root="$3"; seed="$4"; count="$5"; shift 5
jobs=()
for knob in none k1 k2 k3 k4 k5 k6 k7 k8; do
  args=()
  if [[ "$knob" != none ]]; then args=(--knobs "$knob=1"); fi
  python3 "$tool" run "$driver" "$seed" "$count" "$root/$knob" ${args[@]+"${args[@]}"} "$@" > /dev/null &
  jobs+=("$!")
  if ((${#jobs[@]} >= 3)); then
    for j in "${jobs[@]}"; do wait "$j"; done
    jobs=()
  fi
done
for j in ${jobs[@]+"${jobs[@]}"}; do wait "$j"; done
for knob in none k1 k2 k3 k4 k5 k6 k7 k8; do
  python3 "$tool" total "$root/$knob" | awk -v k="$knob" -F'\t' 'NR == 1 { for (i = 1; i <= NF; ++i) h[i] = $i } NR == 2 { printf "%s:", k; for (i = 2; i <= NF; ++i) if ($i != 0) printf " %s %s", h[i], $i; printf "\n" }'
done
