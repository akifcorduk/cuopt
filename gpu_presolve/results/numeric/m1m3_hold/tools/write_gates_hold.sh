#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# write_gates_hold.sh <tree (gpu_presolve dir)> <scratch dir of the runs>
# Writes the tables of results/numeric/m1m3_hold that are logs of a run with a head, from the
# scratch directory in which the scripts of this directory ran:
#   gates/identity_240_and_17.txt, .assertion_build.txt   identity_hold.sh (identity_release,
#                                                          identity_assert)
#   gates/identity_random.txt                              ident_random_hold.sh (logs/ident_*.log)
#   gates/wrong_engines.txt                                mutants_hold.sh (mutants/mutants.txt),
#                                                          mutant_compare_hold.py
#   gates/fuzz/table.txt, log.txt, assertion_build.txt     fuzz_hold.sh (fuzz_release,
#                                                          fuzz_assert), fuzz_table.py of the merge
#   gates/fuzz/judged.txt                                  judge_failures_hold.sh (judged),
#                                                          judge_table_hold.py
#   gates/fuzz/pin_against_merged.txt                      fuzz_pin_compare.py
#   gates/export_check.txt                                 export_check.sh (logs/export_check.log)
#   tests/                                                 the runs of gprs_tests, unit_tests.py
#                                                          --table, three_tests.py,
#                                                          tests_moved.py, held_models.sh and the
#                                                          S0 check tools (tests/), the paths of
#                                                          the tree cut
# A part whose run is not there is left out. The catalogue and the planted campaign are written
# by catalogue_hold.sh and planted_summary_hold.sh.
set -uo pipefail
tree="$1"; scratch="$2"
here="$tree/results/numeric/m1m3_hold"
merge="$tree/results/numeric/m1m3"
mkdir -p "$here/gates/fuzz" "$here/tests"
cut_paths() { sed -e "s|$tree/|gpu_presolve/|g" -e "s|$scratch/|<scratch>/|g"; }
for build in release assert; do
  log="$scratch/identity_$build/log.txt"
  if [[ ! -s "$log" ]]; then continue; fi
  name="identity_240_and_17.txt"; what="the tree in the release build"
  if [[ "$build" == assert ]]; then
    name="identity_240_and_17.assertion_build.txt"
    what="the tree in the assertion build (the base and the merged engine in the release build)"
  fi
  {
    echo "Gates G1 and G2 of the default hold of implied_band on the dump files, and the hold as a"
    echo "default only: results/numeric/m1m3_hold/tools/identity_hold.sh (tools/run_engine.py --set"
    echo "all --reps 1 --jobs 3, then tools/compare_runs.py, results/numeric/m3/tools/sizes.py and"
    echo "results/numeric/m1/tools/identity_summary.py), $what."
    echo "The 240 benchmark dumps (testbed/benchmark240.json) and the 17 local dumps, default"
    echo "options and --primal-only."
    echo "base        the engine of the base (2f83cdca4), release build"
    echo "base_drop   the same with --offset-low dropped"
    echo "today       the tree with --singleton-rounding column --column-crossing"
    echo "            column-tolerance --rest-error with-own-term: the three switches of M1 in the"
    echo "            position of the base. The band has no flag: its default is that position."
    echo "today_drop  the same with --offset-low dropped: all five switches of the repair as"
    echo "            before it"
    echo "new         the tree as it is"
    echo "merged      the merged engine of 15ae1c320 as it is, release build of its export"
    echo "pin         the tree with --implied-band rounding"
    echo "compare_runs.py compares status, sizes, hash, offset pair, rounds, rebuilds, fixed point,"
    echo "findings, column statistics, calls, work, records and removals of every family; a key"
    echo "that only one run reports is named and not compared (column_counts.band_refused and"
    echo "numeric, which the base does not have)."
    echo
    sed -E 's/: exit ([0-9]+) in [0-9]+ s;/: exit \1;/' "$log"
    echo "== counts of this file"
    echo "runs: $(grep -c ': exit [0-9]* in ' "$log"), of them with exit 0 and 0 instances with a failure: $(grep -c ': exit 0 in .* 0 with a failure' "$log")"
    echo "comparisons: $(grep -c ' instances compared' "$log"), of them with 0 instances that differ: $(grep -c ' instances compared, 0 differ, 0 differences' "$log")"
  } > "$here/gates/$name"
done
# models_of <log of run_ident.sh>: the models and the lines that differ, summed over its lines
models_of() {
  awk '{for (i = 1; i <= NF; ++i) { if ($i == "a:") m += $(i + 2); if ($i == "differing") d += $(i + 1) + 0 } }
       END {printf "sum: %d models, %d lines that differ\n", m, d}' "$1"
}
if [[ -s "$scratch/logs/ident_today.log" ]]; then
  {
    echo "Gate G1 on random models, and the hold as a default only: results/numeric/m1m3_hold/tools/"
    echo "ident_random_hold.sh (tools/run_ident.sh and tools/gprs_ident.cpp of the tree), release"
    echo "build, two processes. The 15 profiles of the campaign plain and with --singletons,"
    echo "--columns and --probing, default options and primal-only mode. A line is the hash over"
    echo "the results of 1,000 seeds of a profile; \"a\" is the other engine, \"b\" the tree."
    echo
    echo "== G1: the library of the base (2f83cdca4) against the library of the tree with --set"
    echo "== singleton_rounding=1 column_crossing=1 rest_error=1 offset_low=1 (the band needs no"
    echo "== value: its default is the position of the base)."
    echo "== first seed 9300000000, 4,000 seeds per profile: 480,000 models"
    cat "$scratch/logs/ident_today.log"
    models_of "$scratch/logs/ident_today.log"
    if [[ -s "$scratch/logs/ident_today_big.log" ]]; then
      echo
      echo "== the same, first seed 9310000000, 40,000 seeds per profile: 4,800,000 models"
      cat "$scratch/logs/ident_today_big.log"
      models_of "$scratch/logs/ident_today_big.log"
      echo "G1, the two runs together: $(cat "$scratch/logs/ident_today.log" "$scratch/logs/ident_today_big.log" | models_of -)"
    fi
    if [[ -s "$scratch/logs/ident_asis.log" ]]; then
      echo
      echo "== control: the tree as it is against the base, first seed 9300000000, 4,000 seeds per"
      echo "== profile, default options (the lines differ: the tool sees the three switches of M1)"
      cat "$scratch/logs/ident_asis.log"
      models_of "$scratch/logs/ident_asis.log"
    fi
    if [[ -s "$scratch/logs/ident_pin.log" ]]; then
      echo
      echo "== the hold as a default only: the library built from an export of 15ae1c320 (the"
      echo "== merged engine, as it is) against the library of the tree with --set implied_band=0"
      echo "== (rounding). First seed 9300000000, 4,000 seeds per profile: 480,000 models"
      cat "$scratch/logs/ident_pin.log"
      models_of "$scratch/logs/ident_pin.log"
    fi
    if [[ -s "$scratch/logs/ident_pin_big.log" ]]; then
      echo
      echo "== the same, first seed 9310000000, 40,000 seeds per profile: 4,800,000 models"
      cat "$scratch/logs/ident_pin_big.log"
      models_of "$scratch/logs/ident_pin_big.log"
      echo "the pin, the two runs together: $(cat "$scratch/logs/ident_pin.log" "$scratch/logs/ident_pin_big.log" | models_of -)"
    fi
    if [[ -s "$scratch/logs/ident_pin_control.log" ]]; then
      echo
      echo "== control: the tree as it is against the merged engine, the same seeds, default"
      echo "== options (the lines differ: the tool sees the band)"
      cat "$scratch/logs/ident_pin_control.log"
      models_of "$scratch/logs/ident_pin_control.log"
    fi
  } > "$here/gates/identity_random.txt"
fi
if [[ -s "$scratch/mutants/mutants.txt" ]]; then
  {
    echo "The wrong engines of M1 and M3 and the two wrong trees of the hold on the tree with the"
    echo "default of implied_band held (check/make_mutants.py), each as a release build of the"
    echo "library with the tests of the tree: results/numeric/m1m3_hold/tools/mutants_hold.sh"
    echo "(run_mutants_hold.sh, 3 compile jobs), then mutant_compare_hold.py against the table of"
    echo "the merged tree (results/numeric/m1m3/gates/wrong_engines.txt, read)."
    echo "Per engine: the exit code of gprs_tests and its totals, the tests that fail (a pending"
    echo "test that passes on a wrong engine fails the run and is listed), and what differs from"
    echo "its line on the merged tree. ib_default_rounding (the default of the band is rounding"
    echo "again) and ib_pin_nothing (the pinned value implied_band_rounding sets nothing) are new;"
    echo "their text is in include/gprs/presolve.hpp and tools/switch_values.hpp, and every test"
    echo "is compiled against the wrong header."
    echo
    head -1 "$scratch/mutants/mutants.txt"
    python3 "$here/tools/mutant_compare_hold.py" "$scratch/mutants/mutants.txt" \
      "$merge/gates/wrong_engines.txt"
    echo "exit code of mutant_compare_hold.py: $?"
  } > "$here/gates/wrong_engines.txt"
fi
if [[ -s "$scratch/fuzz_release/log.txt" ]]; then
  {
    echo "Gate G4 of the default hold of implied_band: gprs_fuzz on the same seeds for the base and"
    echo "for the tree, release build (results/numeric/m1m3_hold/tools/fuzz_hold.sh through"
    echo "tools/run_campaign.sh, 3 processes, GPRS_FUZZ_LIST=1; results/numeric/m1m3/tools/"
    echo "fuzz_table.py). 200,001 seeds per profile are 3,000,015 models per flag set; first seed"
    echo "9200000000000 + k * 1e8 for the k-th flag set: the seeds of the merge."
    echo "base  the engine of 2f83cdca4, release build of its export"
    echo "new   the tree as it is (the band at the tolerance share, the three switches of M1 new)"
    echo "Flag sets: plain, --columns, --singletons, --probing --switches, --skew,"
    echo "--skew-singletons, --skew-kept (the seven of the gate), --probing-wide (no part of a"
    echo "campaign) and --skew --columns (named by the review of M3)."
    echo "\"missed\" of the structure check: oracle failures that the structure check does not share."
    echo
    python3 "$merge/tools/fuzz_table.py" "$scratch/fuzz_release" --list 12
    echo "exit code of fuzz_table.py: $?"
    echo
    echo "== sums over the nine flag sets (fuzz_sums.py)"
    python3 "$here/tools/fuzz_sums.py" "$scratch/fuzz_release" base new | grep ", 9 flag sets\|smallest ratio"
  } > "$here/gates/fuzz/table.txt"
  sed 's/ in [0-9]* s,/,/; s/ reduced outside.*//' "$scratch/fuzz_release/log.txt" > "$here/gates/fuzz/log.txt"
fi
if [[ -s "$scratch/fuzz_assert/log.txt" ]]; then
  {
    echo "The tree in the assertion build on the first four flag sets of the gate, the first 66,669"
    echo "seeds per profile of the release run (1,000,035 models per flag set; fuzz_hold.sh with"
    echo "the build assert). The totals of tools/run_campaign.sh per flag set. No assertion fails:"
    echo "every process ended with its totals."
    for name in plain columns singletons probing_switches; do
      echo
      echo "== $name"
      grep "^models \|^structure check\|^crush test\|^guards \|^numerical repair\|^findings\|^run_campaign" \
        "$scratch/fuzz_assert/new_$name.txt"
    done
    echo
    echo "== sums (fuzz_sums.py)"
    python3 "$here/tools/fuzz_sums.py" "$scratch/fuzz_assert" new
  } > "$here/gates/fuzz/assertion_build.txt"
fi
if [[ -s "$scratch/logs/fuzz_pin_compare.log" ]]; then
  {
    echo "The hold as a default only, on random models: gprs_fuzz of the tree with"
    echo "--pin implied_band_rounding against gprs_fuzz of the merged engine (release build of an"
    echo "export of 15ae1c320) as it is, on the seeds of gate G4 (fuzz_hold.sh, the sides merged and"
    echo "pin; fuzz_pin_compare.py). 3,000,015 models per flag set in three part files."
    echo "gprs_fuzz writes two marks of a pinned value that the other run cannot have: the words"
    echo "\" switches implied_band_rounding\" in a line of a failure and the line \"switches models\""
    echo "of the totals of a part. With them taken out the files are compared byte for byte."
    echo
    python3 "$here/tools/fuzz_pin_compare.py" "$scratch/fuzz_release" skew_singletons skew_columns
    echo "exit code of fuzz_pin_compare.py: $?"
    echo
    echo "== the two sides per flag set (fuzz_sums.py)"
    python3 "$here/tools/fuzz_sums.py" "$scratch/fuzz_release" merged pin
    echo
    echo "== the totals of the two sides (tools/run_campaign.sh)"
    for name in skew_singletons skew_columns; do
      for side in merged pin; do
        if [[ -s "$scratch/fuzz_release/${side}_$name.txt" ]]; then
          echo "${side}_$name: $(head -1 "$scratch/fuzz_release/${side}_$name.txt" | sed 's/ reduced outside.*//')"
          grep "^guards \|^numerical repair" "$scratch/fuzz_release/${side}_$name.txt" | sed 's/^/    /'
        fi
      done
    done
  } > "$here/gates/fuzz/pin_against_merged.txt"
fi
judged=()
for name in skew skew_singletons skew_kept skew_columns probing_wide; do
  if [[ -e "$scratch/judged/$name.judged.txt" ]]; then judged+=("$scratch/judged/$name.judged.txt"); fi
done
if ((${#judged[@]} > 0)); then
  {
    echo "The oracle failures of the skew and wide sets of gate G4, judged exactly for the model that"
    echo "the presolve got (results/numeric/m1m3_hold/tools/judge_failures_hold.sh: attack_dump and"
    echo "exact_judge.py of results/stage1c/campaign/s1c_switch_table_attack/tools;"
    echo "judge_table_hold.py). Every seed on which the oracle fails for a side that ran (base and"
    echo "new in every set; merged and pin in --skew-singletons and --skew --columns), in three"
    echo "positions: base (attack_dump built from the export of 2f83cdca4 against its library), new"
    echo "(the tree as it is) and pin (the tree with --set implied_band_rounding: the merged engine)."
    echo "In --skew, --skew-kept and --probing-wide the pin did not run through gprs_fuzz: its line"
    echo "there is of the seeds that fail in the base or in new, not of every seed that would fail"
    echo "with the pin."
    echo "class=engine is a wrong result: wrong_infeasible (reported infeasible, the model has a"
    echo "point as doubles), lost (the reduced model, even relaxed by the tolerance, is infeasible or"
    echo "has a higher optimum), relaxed (the reduced model has a lower optimum than the model"
    echo "relaxed by the tolerance). ok infeasible_as_doubles_only: reported infeasible, the model"
    echo "has no point as doubles and one within the tolerance (the verdict class of M5). ok -:"
    echo "the exact answer for the model that the presolve got; ok within_tolerance: an answer that"
    echo "a reading of the two models within the tolerance gives."
    echo
    python3 "$here/tools/judge_table_hold.py" "${judged[@]}"
  } > "$here/gates/fuzz/judged.txt"
fi
if [[ -s "$scratch/tests/release.txt" ]]; then
  {
    echo "The unit tests of the tree with the default of implied_band held, both builds"
    echo "(build_host_local.sh flags; gprs_tests without a filter)."
    for build in assert release; do
      echo "== $build build: $(tail -1 "$scratch/tests/$build.txt")"
      grep "^pending by" "$scratch/tests/$build.txt"
      echo "   lines FAIL: $(grep -c '^FAIL ' "$scratch/tests/$build.txt")"
    done
    for name in unit_tests check_reasons regen_check judge_selftest; do
      if [[ -s "$scratch/tests/$name.out" ]]; then
        echo "== $name"
        cut_paths < "$scratch/tests/$name.out" | tail -4
      fi
    done
  } > "$here/tests/unit_tests.txt"
  cp "$scratch/tests/model_tests.tsv" "$here/tests/"
  cut_paths < "$scratch/tests/numeric_tests.txt" > "$here/tests/numeric_tests.txt"
  for name in three_tests tests_moved held_models; do
    if [[ -s "$scratch/tests/$name.txt" ]]; then
      cut_paths < "$scratch/tests/$name.txt" > "$here/tests/$name.txt"
    fi
  done
fi
if [[ -s "$scratch/logs/export_check.log" ]]; then
  {
    echo "The export check of the default hold: results/numeric/m1m3_hold/tools/export_check.sh on"
    echo "the commit that its first line names: an export of the commit (git archive),"
    echo "build_host_local.sh of the export with 3 jobs (both builds and their tests), then the"
    echo "tools of the export with its release build against the files that the export stores and"
    echo "the part files of the gate runs. \"exit 0\" behind a comparison: the two files are equal"
    echo "byte for byte (cmp)."
    echo
    cat "$scratch/logs/export_check.log"
  } > "$here/gates/export_check.txt"
fi
find "$here" -name "*.txt" -newer "$0" | sort
