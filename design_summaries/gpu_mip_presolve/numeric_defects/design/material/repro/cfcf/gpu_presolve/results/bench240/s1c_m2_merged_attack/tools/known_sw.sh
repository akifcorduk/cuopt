#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# known_sw.sh: the model files of the switches review through that review's probe, built
# against the merged engine and against d0b01d5e8, both builds, several option sets.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
B=$S/known/bin
M=$S/known/sw/models
out=$S/known/sw/out
mkdir -p "$out"
sets=("default|" "only_cols|--only singleton_cols" "primal_proj|--primal-only --primal-projections"
  "units0|--forcing-rounding-units 0" "units8|--forcing-rounding-units 8" "units64|--forcing-rounding-units 64"
  "units9|--forcing-rounding-units 9" "guard0.0001|--side-guard-scale 0.0001" "guard12|--side-guard-scale 12"
  "only_cols_units0|--only singleton_cols --forcing-rounding-units 0" "early|--singleton-cols-early"
  "whole_row|--zero-cost-whole-row" "one_sided|--zero-cost-one-sided" "nosp|--off simple_probing"
  "order_lp|--singleton-order largest-pivot" "interval_desc|--interval-order descending --interval-start upper")
differ=0
for f in "$M"/*.txt; do
  name=$(basename "$f" .txt)
  for s in "${sets[@]}"; do
    tag=${s%%|*}
    args=${s#*|}
    for k in release assert; do
      for e in merged sw; do
        # shellcheck disable=SC2086
        "$B/sw_probe_${e}_$k" $args < "$f" > "$out/${name}__${tag}__${e}_$k.txt" 2>&1
        echo "exit $?" >> "$out/${name}__${tag}__${e}_$k.txt"
      done
      if cmp -s "$out/${name}__${tag}__merged_$k.txt" "$out/${name}__${tag}__sw_$k.txt"; then same=same; else same=DIFFER; differ=$((differ + 1)); fi
      echo "$name $tag $k: merged and d0b01d5e8 $same | $(tail -1 "$out/${name}__${tag}__merged_$k.txt")"
    done
  done
done
echo "pairs of outputs that differ: $differ"
