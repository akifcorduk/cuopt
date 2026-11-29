#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ident_cmp.sh: the comparisons of the runs of ident_dumps.sh (vident.py cmp, sizes).
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
D="$V/ident_dumps"
c() { python3 "$V/scripts/vident.py" cmp "$D/$1" "$D/$2" --ignore instance; }
echo "== release builds: 240 and 17 dumps, default options and primal-only"
for which in 240 17; do
  for mode in default primal; do
    t="${which}_${mode}"
    echo "-- $t"
    c "base_$t" "merged_today_$t"      # A3: the merged engine, four switches in today's position
    c "base_$t" "hold_today_$t"        # G1 of the hold: three switches of M1 in today's position
    c "base_$t" "hold_asis_$t"         # G2: must differ only where a counter explains it
    c "base_$t" "merged_asis_$t"
    c "merged_asis_$t" "hold_pin_$t"   # B5: the pin against the merged engine
    c "merged_asis_$t" "hold_asis_$t"  # can these instances tell the two bands apart?
  done
done
echo "== sizes"
for which in 240 17; do
  for mode in default primal; do
    for side in base merged_today merged_asis hold_today hold_asis hold_pin; do
      python3 "$V/scripts/vident.py" sizes "$D/${side}_${which}_${mode}"
    done
  done
done
echo "== assertion builds: the 17 and 40 of the 240 by size"
cat "$D/forty.txt"
for which in 40 17; do
  ref="$which"; if [[ "$which" == 40 ]]; then ref=240; fi
  for mode in default primal; do
    echo "-- ${which}_${mode}"
    c "base_${ref}_${mode}" "mergedassert_today_${which}_${mode}"
    c "base_${ref}_${mode}" "holdassert_today_${which}_${mode}"
    c "merged_asis_${ref}_${mode}" "holdassert_pin_${which}_${mode}"
    c "hold_asis_${ref}_${mode}" "holdassert_asis_${which}_${mode}"
  done
done
echo "== lines with an assertion in the logs of the assertion builds"
grep -il "assert" "$D"/mergedassert_*/*.log "$D"/holdassert_*/*.log 2> /dev/null | wc -l
echo "== exits"
grep -h "instances," "$V/logs/ident_dumps.log" | sed 's|.*/ident_dumps/||' | awk '{print $1, $2, $3, $4, $5, $6, $7, $8}' | sort | uniq -c | awk '$5 != 0' | head
