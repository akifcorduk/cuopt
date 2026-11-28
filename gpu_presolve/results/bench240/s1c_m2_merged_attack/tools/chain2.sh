#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# chain2.sh: after the repair check, two processes at a time, one step after another.
#  R  the campaign of the repaired engine (the guard of this attack): gprs_fuzz of build/repair
#     with --switches, kinds none, --columns, --probing, --probing --columns, --probing
#     --singletons; release 200,000 and assertion 100,000 seeds per profile and kind,
#     seeds from 163e9 and 167e9.
#  M  the wrong engines of the merged tree (2f4e9b408): the three whose text is in
#     src/presolve.cpp through the tests and the campaign (20,000 seeds per profile and kind,
#     from 171e9), then all 159 through the tests.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
rc=$S/export/repair/gpu_presolve/tools/run_campaign.sh
n=0
for build in release assert; do
  count=200000
  first=163000000000
  if [[ $build == assert ]]; then
    count=100000
    first=167000000000
  fi
  for kind in "" "--columns" "--probing" "--probing --columns" "--probing --singletons"; do
    tag=R_$(echo "none$kind" | tr -d ' -')_$build
    start=$(date +%s)
    # shellcheck disable=SC2086
    bash "$rc" "$S/build/repair/$build/gprs_fuzz" "$S/camp/$tag" $((first + n * 10000000)) "$count" 2 --switches $kind > "$S/camp/$tag.txt" 2>&1
    echo "$tag (first seed $((first + n * 10000000)), $count seeds per profile, options: --switches $kind): exit $? in $(($(date +%s) - start)) s" | tee -a "$S/camp/$tag.txt"
    n=$((n + 1))
  done
done
: > "$S/mutants/table_presolve.txt"
python3 "$S/tools/mutants.py" both 171000000000 20000 2 "$S/mutants/table_presolve.txt" m_primal sw_early sw_stack_choices
: > "$S/mutants/table_tests.txt"
python3 "$S/tools/mutants.py" tests 0 0 2 "$S/mutants/table_tests.txt"
echo "chain2 done"
