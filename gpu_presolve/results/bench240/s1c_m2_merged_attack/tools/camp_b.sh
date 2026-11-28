#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# camp_b.sh <release|assert> <processes> <scale>
# The interplay campaigns of the attack, one after another, each split over <processes>:
#  X  xfuzz --later --switches: the options of simple probing and of the parallel-row repair at
#     their ends, alone, in a pair with a choice of the switches, or many at once, over six
#     kinds (none, --singletons, --columns, --probing, --probing --columns,
#     --probing --singletons); <scale> * 100,000 seeds per profile and kind.
#  Y  xfuzz --bad: values that no contract names (negative, not a number), four kinds,
#     <scale> * 30,000 seeds.
#  P  gprs_fuzz --pin <value> of the switches next to simple probing and the parallel rows:
#     singleton_cols_early, primal_projections, no_dual_integer_pivots, zero_cost_one_sided,
#     zero_cost_whole_row, each with --probing and with --probing --columns,
#     <scale> * 30,000 seeds.
# Seeds: release from 151e9, assertion from 157e9; every run has its own range.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
build=$1
procs=$2
scale=$3
rc=$S/export/merged/gpu_presolve/tools/run_campaign.sh
first=151000000000
if [[ $build == assert ]]; then first=157000000000; fi
n=0
# one <tag> <binary> <seeds per profile> <options>...
one() {
  local tag=$1 bin=$2 count=$3
  shift 3
  local out=$S/camp/${tag}_$build
  local start
  start=$(date +%s)
  bash "$rc" "$bin" "$out" $((first + n * 20000000)) "$count" "$procs" "$@" > "$out.txt" 2>&1
  local code=$?
  # The lines that run_campaign.sh does not know.
  grep -h "^later " "$out"/part.*.txt | awk '{m += $3; a += $7; b += $12; c += $16;
      for (i = 18; i + 2 <= NF; i += 3) { if (!($i in mm)) order[++k] = $i; mm[$i] += $(i + 1); ff[$i] += $(i + 2) } }
    END { if (m > 0) { print "later: models with a later value", m, "oracle or structure failures: restrictions only", a + 0,
                         "with a measurement value", b + 0, "no later value", c + 0;
                       for (j = 1; j <= k; ++j) print "  " order[j] ": models", mm[order[j]], "failed", ff[order[j]] } }' >> "$out.txt"
  grep -h "^later_sides " "$out"/part.*.txt | awk '{a += $12; b += $17; c += $NF}
    END { if (NR > 0) print "later_sides: results of scale_pair with a failed side point: restrictions only", a + 0,
                            "with a measurement value", b + 0, "no later value", c + 0 }' >> "$out.txt"
  echo "${tag}_$build (first seed $((first + n * 20000000)), $count seeds per profile, options: $*): exit $code in $(($(date +%s) - start)) s" | tee -a "$out.txt"
  n=$((n + 1))
}
x=$S/x/xfuzz_$build
f=$S/build/merged/$build/gprs_fuzz
for kind in "" "--singletons" "--columns" "--probing" "--probing --columns" "--probing --singletons"; do
  # shellcheck disable=SC2086
  one "X_$(echo "none$kind" | tr -d ' -')" "$x" $((scale * 100000)) --later --switches $kind
done
for kind in "" "--singletons" "--columns" "--probing"; do
  # shellcheck disable=SC2086
  one "Y_$(echo "none$kind" | tr -d ' -')" "$x" $((scale * 30000)) --bad $kind
done
for pin in singleton_cols_early primal_projections no_dual_integer_pivots zero_cost_one_sided zero_cost_whole_row; do
  one "P_${pin}_probing" "$f" $((scale * 30000)) --pin "$pin" --probing
  one "P_${pin}_probingcolumns" "$f" $((scale * 30000)) --pin "$pin" --probing --columns
done
echo "camp_b $build done"
