#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# known_prow.sh: every model file of the parallel-row attack through the probe of that review,
# built against the merged engine and against the review's final engine (ff6af6000), in both
# builds and several option sets. Prints one summary line per model, engine and option set and
# says whether merged and final agree.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
B=$S/known/bin
M=$S/known/prow/models
out=$S/known/prow/out
mkdir -p "$out"
sets=("alone|--rules parallel_rows" "alone_unequal|--rules parallel_rows --unequal-sides" "all|" "all_primal|--primal-only"
  "all_nosp|--rules row_rules,propagation,tightening,doubleton,parallel_rows,dual_fixing,singleton_cols,dual_cols,parallel_cols"
  "alone_base|--rules parallel_rows --keep-smaller --drift-share inf --chain-share inf --side-share inf --unequal-sides")
differ=0
for f in "$M"/*.txt; do
  name=$(basename "$f" .txt)
  for s in "${sets[@]}"; do
    tag=${s%%|*}
    args=${s#*|}
    for k in release assert; do
      for e in merged pr; do
        # shellcheck disable=SC2086
        "$B/prow_probe_${e}_$k" "$f" $args > "$out/${name}__${tag}__${e}_$k.txt" 2>&1
        echo "exit $?" >> "$out/${name}__${tag}__${e}_$k.txt"
      done
      if cmp -s "$out/${name}__${tag}__merged_$k.txt" "$out/${name}__${tag}__pr_$k.txt"; then same=same; else same=DIFFER; differ=$((differ + 1)); fi
      line=$(grep -h "^status\|^points" "$out/${name}__${tag}__merged_$k.txt" | tr '\n' ' ' | cut -c1-230)
      echo "$name $tag $k: merged and final $same | merged: $line"
    done
  done
done
echo "pairs of outputs that differ: $differ"
