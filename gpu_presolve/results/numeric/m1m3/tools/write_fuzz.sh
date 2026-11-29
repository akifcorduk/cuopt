#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# write_fuzz.sh <tree (gpu_presolve dir)> <out dir of fuzz_m1m3.sh, release> <the same, assert>
#               <work dir of judge_failures_m1m3.sh>
# Writes results/numeric/m1m3/gates/fuzz: table.txt (fuzz_table.py on the release runs),
# log.txt, assertion_build.txt (the totals of the assertion build) and judged.txt
# (judge_table.py on the exact judgements of the failing seeds).
set -uo pipefail
tree="$1"; release="$2"; assert="$3"; judged="$4"
here="$tree/results/numeric/m1m3"
out="$here/gates/fuzz"
mkdir -p "$out"
{
  echo "Gate G4 of the merge of M1 and M3: gprs_fuzz on the same seeds for four engines, release"
  echo "build (results/numeric/m1m3/tools/fuzz_m1m3.sh through tools/run_campaign.sh, 3 processes,"
  echo "GPRS_FUZZ_LIST=1; fuzz_table.py). 200,001 seeds per profile are 3,000,015 models per flag"
  echo "set; first seed 9200000000000 + k * 1e8 for the k-th flag set."
  echo "base  the engine of 2f83cdca4          m1  review-numeric-m1 d26ff81d4 alone"
  echo "new   the merged engine                m3  review-numeric-m3 d0059828b alone"
  echo "Flag sets: plain, --columns, --singletons, --probing --switches, --skew,"
  echo "--skew-singletons, --skew-kept (the seven of the gate), --probing-wide (no part of a"
  echo "campaign) and --skew --columns (named by the review of M3)."
  echo "\"missed\" of the structure check: oracle failures that the structure check does not share."
  echo
  python3 "$here/tools/fuzz_table.py" "$release" --list 12
  echo "exit code of fuzz_table.py: $?"
} > "$out/table.txt"
sed 's/, sides .*//; s/ in [0-9]* s,/,/; s/ reduced outside.*//' "$release/log.txt" > "$out/log.txt"
{
  echo "The merged engine in the assertion build on the first four flag sets of the gate, the first"
  echo "66,669 seeds per profile of the release run (1,000,035 models per flag set; fuzz_m1m3.sh"
  echo "with the build assert). The totals of tools/run_campaign.sh per flag set. No assertion"
  echo "fails: every process ended with its totals."
  for name in plain columns singletons probing_switches; do
    echo
    echo "== $name"
    grep "^models \|^structure check\|^crush test\|^guards \|^numerical repair\|^findings\|^run_campaign" \
      "$assert/new_$name.txt"
  done
} > "$out/assertion_build.txt"
{
  echo "The oracle failures of the skew and wide sets of gate G4, judged exactly for the model that"
  echo "the presolve got (results/numeric/m1m3/tools/judge_failures_m1m3.sh: attack_dump and"
  echo "exact_judge.py of results/stage1c/campaign/s1c_switch_table_attack/tools; judge_table.py)."
  echo "Every seed on which the oracle fails for one of the four engines of table.txt, in four"
  echo "positions: base (attack_dump built from the export of 2f83cdca4 against its library), m1"
  echo "(the merged engine with --set implied_band_tolerance_share), m3 (the merged engine with"
  echo "the three switches of M1 set back) and new (the merged engine as it is)."
  echo "class=engine is a wrong result: wrong_infeasible (reported infeasible, the model has a"
  echo "point as doubles), lost (the reduced model, even relaxed by the tolerance, is infeasible or"
  echo "has a higher optimum), relaxed (the reduced model has a lower optimum than the model"
  echo "relaxed by the tolerance). ok infeasible_as_doubles_only: reported infeasible, the model"
  echo "has no point as doubles and one within the tolerance (the verdict class of M5). ok -:"
  echo "the exact answer for the model that the presolve got; ok within_tolerance: an answer that"
  echo "a reading of the two models within the tolerance gives."
  echo
  python3 "$here/tools/judge_table.py" "$judged/skew.judged.txt" \
    "$judged/skew_singletons.judged.txt" "$judged/skew_kept.judged.txt" \
    "$judged/skew_columns.judged.txt" "$judged/probing_wide.judged.txt"
} > "$out/judged.txt"
wc -l "$out"/*.txt
