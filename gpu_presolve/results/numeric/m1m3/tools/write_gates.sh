#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# write_gates.sh <tree (gpu_presolve dir)> <scratch dir of the runs>
# Writes the tables of results/numeric/m1m3 that are logs of a run with a head, from the
# scratch directory in which the scripts of this directory ran:
#   gates/identity_240_and_17.txt, .assertion_build.txt   identity_m1m3.sh (identity_release,
#                                                          identity_assert)
#   gates/identity_random.txt                              ident_random.sh (logs/ident_random*.log)
#   gates/wrong_engines.txt                                mutants_m1m3.sh (mutants/mutants.txt),
#                                                          mutant_compare.py
#   gates/tests_in_todays_position.txt                     tests_in_todays_position.sh (today),
#                                                          tests_today_table.py
#   boundary/summary.txt                                   boundary_m1m3.sh (logs/boundary.log)
#   tests/model_tests.tsv, tests/numeric_tests.txt         unit_tests.py --table and gprs_tests
#                                                          numeric_ of the release build
#                                                          (tests/), the paths of the tree cut
# A part whose run is not there is left out.
set -uo pipefail
tree="$1"; scratch="$2"
here="$tree/results/numeric/m1m3"
mkdir -p "$here/gates" "$here/boundary"
for build in release assert; do
  log="$scratch/identity_$build/log.txt"
  if [[ ! -s "$log" ]]; then continue; fi
  name="identity_240_and_17.txt"; what="the merged engine in the release build"
  if [[ "$build" == assert ]]; then
    name="identity_240_and_17.assertion_build.txt"
    what="the merged engine in the assertion build (the base in the release build)"
  fi
  {
    echo "Gates G1 and G2 of the merge of M1 and M3 on the dump files: results/numeric/m1m3/tools/"
    echo "identity_m1m3.sh (tools/run_engine.py --set all --reps 1 --jobs 3, then"
    echo "tools/compare_runs.py, results/numeric/m3/tools/sizes.py and results/numeric/m1/tools/"
    echo "identity_summary.py), $what."
    echo "The 240 benchmark dumps (testbed/benchmark240.json) and the 17 local dumps, default"
    echo "options and --primal-only."
    echo "base        the engine of the base (2f83cdca4), release build"
    echo "base_drop   the same with --offset-low dropped"
    echo "today       the merged engine with --singleton-rounding column --column-crossing"
    echo "            column-tolerance --rest-error with-own-term --implied-band tolerance-share:"
    echo "            its four new switches in the position of the base"
    echo "today_drop  the same with --offset-low dropped: all five switches of the repair as"
    echo "            before it"
    echo "new         the merged engine as it is"
    echo "compare_runs.py compares status, sizes, hash, offset pair, rounds, rebuilds, fixed point,"
    echo "findings, column statistics, calls, work, records and removals of every family; a key"
    echo "that only one run reports is named and not compared (column_counts.band_refused and"
    echo "numeric, which the base does not have)."
    echo
    sed -E 's/: exit ([0-9]+) in [0-9]+ s;/: exit \1;/' "$log"
  } > "$here/gates/$name"
done
if [[ -s "$scratch/logs/ident_random.log" ]]; then
  {
    echo "Gate G1 on random models: results/numeric/m1m3/tools/ident_random.sh (tools/run_ident.sh"
    echo "and tools/gprs_ident.cpp of the tree), release build, two processes. The library of the"
    echo "base (2f83cdca4) against the library of the merged engine with --set"
    echo "singleton_rounding=1 column_crossing=1 rest_error=1 implied_band=1 offset_low=1: every"
    echo "switch of the repair in the position of the engine before it. The 15 profiles of the"
    echo "campaign plain and with --singletons, --columns and --probing, default options and"
    echo "primal-only mode. A line is the hash over the results of 1,000 seeds of a profile."
    echo
    echo "== first seed 9300000000, 4,000 seeds per profile: 480,000 models"
    cat "$scratch/logs/ident_random.log"
    if [[ -s "$scratch/logs/ident_random_big.log" ]]; then
      echo
      echo "== first seed 9310000000, 40,000 seeds per profile: 4,800,000 models"
      cat "$scratch/logs/ident_random_big.log"
    fi
    if [[ -s "$scratch/logs/ident_random_defaults.log" ]]; then
      echo
      echo "== control: the merged engine as it is against the base, first seed 9300000000,"
      echo "== 4,000 seeds per profile, default options (the lines differ: the tool sees the new"
      echo "== positions)"
      cat "$scratch/logs/ident_random_defaults.log"
    fi
  } > "$here/gates/identity_random.txt"
fi
if [[ -s "$scratch/mutants/mutants.txt" ]]; then
  {
    echo "The wrong engines of both milestones on the merged tree (check/make_mutants.py), each as"
    echo "a release build of the library with the tests of the tree:"
    echo "results/numeric/m1m3/tools/mutants_m1m3.sh (results/numeric/m1/tools/run_mutants.sh,"
    echo "3 compile jobs), then mutant_compare.py against the stored tables of the two branches"
    echo "(results/numeric/m1/gates and m1/review/gates, m3/gates and m3_review/gates)."
    echo "Per engine: the exit code of gprs_tests and its totals, the tests that fail (a pending"
    echo "test that passes on a wrong engine fails the run and is listed), and what differs from"
    echo "the line of its branch."
    echo
    head -1 "$scratch/mutants/mutants.txt"
    python3 "$here/tools/mutant_compare.py" "$scratch/mutants/mutants.txt" \
      "$tree/results/numeric/m1/gates/wrong_engines.txt" \
      "$tree/results/numeric/m1/review/gates/wrong_engines.txt" \
      "$tree/results/numeric/m3/gates/wrong_engines.txt" \
      "$tree/results/numeric/m3_review/gates/wrong_engines.txt"
    echo "exit code of mutant_compare.py: $?"
  } > "$here/gates/wrong_engines.txt"
fi
if [[ -s "$scratch/today/release.tests.txt" ]]; then
  {
    echo "Gate G1 for the unit tests: results/numeric/m1m3/tools/tests_in_todays_position.sh, a"
    echo "copy of the tree in which the defaults of singleton_rounding, column_crossing, rest_error"
    echo "and implied_band are today's positions and nothing else is changed; then"
    echo "tests_today_table.py against the test sources of the base (2f83cdca4) and the run of"
    echo "the tree as it is."
    for build in assert release; do
      if [[ ! -s "$scratch/today/$build.tests.txt" ]]; then continue; fi
      echo
      echo "== $build build: $(tail -1 "$scratch/today/$build.tests.txt")"
      python3 "$here/tools/tests_today_table.py" "$scratch/export_base/gpu_presolve/tests" \
        "$tree/tests" "$scratch/today/$build.tests.txt" "$scratch/tests/$build.asis.txt"
      echo "exit code of tests_today_table.py: $?"
    done
  } > "$here/gates/tests_in_todays_position.txt"
fi
if [[ -s "$scratch/logs/boundary.log" ]]; then
  {
    echo "The boundary models that the two reviews stored, on the merged engine:"
    echo "results/numeric/m1m3/tools/boundary_m1m3.sh (judge_dir.py of results/numeric/m1/review/"
    echo "tools, catalogue_four.py). Each model in the ten option sets of the judge, for the base"
    echo "(2f83cdca4), the merged engine with implied_band in today's position (M1), with the"
    echo "three switches of M1 in today's position (M3), and as it is (merged)."
    echo "S H N C T: the 1,033 models of results/numeric/m1/review/tools/boundary_models.py;"
    echo "m1_review, m3_review: the model files of results/numeric/m1/review/models and"
    echo "results/numeric/m3_review/models; tests: tools/numeric/models/tests."
    echo
    cat "$scratch/logs/boundary.log"
  } > "$here/boundary/summary.txt"
fi
if [[ -s "$scratch/tests/model_tests.tsv" && -s "$scratch/tests/numeric_tests.txt" ]]; then
  mkdir -p "$here/tests"
  cp "$scratch/tests/model_tests.tsv" "$here/tests/"
  sed "s|$tree/|gpu_presolve/|" "$scratch/tests/numeric_tests.txt" > "$here/tests/numeric_tests.txt"
fi
ls "$here/gates" "$here/boundary" "$here/tests"
