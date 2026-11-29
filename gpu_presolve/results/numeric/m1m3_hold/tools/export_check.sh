#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# export_check.sh <repository> <commit> <work dir> <scratch dir of the gates> [<jobs>]
# The export check of a commit of the default hold: git archive <commit> gpu_presolve into
# <work dir>/export, build_host_local.sh of the export (both builds and their tests) into
# <work dir>/build, then the tools of the export with its release build on what the gates
# used, against the files that the export stores and the files of the gate runs in the scratch
# directory:
#   - unit_tests.py: the table against the engine, and the table as stored
#   - judge.py catalogue at the defaults: results/numeric/m1m3_hold/catalogue/hold.tsv; with
#     --implied-band rounding: results/numeric/m1m3/catalogue/m1m3.tsv
#   - judge_selftest.py; check/make_mutants.py, every wrong engine
#   - gprs_fuzz --skew-singletons on the seeds of gate G4 (3,000,015 models), as it is and
#     with --pin implied_band_rounding: the part files of the gate runs, byte for byte
# Prints one line per check.
set -uo pipefail
repo="$1"; commit="$2"; work="$3"; scratch="$4"; jobs="${5:-3}"
rm -rf "$work/export" "$work/build"
mkdir -p "$work/export" "$work/logs"
(cd "$repo" && git archive "$commit" gpu_presolve) | tar -x -C "$work/export"
E="$work/export/gpu_presolve"
echo "export of $commit: $(find "$E" -type f | wc -l | tr -d ' ') files"
JOBS="$jobs" GPRS_BUILD_DIR="$work/build" bash "$E/build_host_local.sh" > "$work/logs/build.log" 2>&1
echo "build_host_local.sh of the export: exit $?"
grep "tests, \|pending by\|^== " "$work/logs/build.log" | sed "s|$work/|<work>/|g" | cut -c1-90
python3 "$E/tools/numeric/unit_tests.py" "$work/build/release/gprs_numeric" \
  --table "$work/model_tests.tsv" > "$work/logs/unit_tests.log" 2>&1
echo "unit_tests.py of the export against its engine: exit $?, $(tail -1 "$work/logs/unit_tests.log")"
cmp "$work/model_tests.tsv" "$E/results/numeric/m1m3_hold/tests/model_tests.tsv" > /dev/null 2>&1
echo "the table of tests equals the stored one (tests/model_tests.tsv): exit $?"
python3 "$E/tools/numeric/judge.py" catalogue "$work/build/release/gprs_numeric" \
  "$work/catalogue_hold" > /dev/null 2>&1
cmp "$work/catalogue_hold.tsv" "$E/results/numeric/m1m3_hold/catalogue/hold.tsv" > /dev/null 2>&1
echo "the catalogue table at the defaults equals the stored one (catalogue/hold.tsv): exit $?"
python3 "$E/tools/numeric/judge.py" catalogue "$work/build/release/gprs_numeric" \
  "$work/catalogue_pin" --flags "--implied-band rounding" > /dev/null 2>&1
cmp "$work/catalogue_pin.tsv" "$E/results/numeric/m1m3/catalogue/m1m3.tsv" > /dev/null 2>&1
echo "the catalogue table with --implied-band rounding equals that of the merge (m1m3/catalogue/m1m3.tsv): exit $?"
python3 "$E/tools/numeric/judge_selftest.py" > "$work/logs/judge_selftest.log" 2>&1
echo "judge_selftest.py: exit $?, $(tail -1 "$work/logs/judge_selftest.log")"
python3 "$E/check/make_mutants.py" "$work/mutants" > "$work/logs/mutants.log" 2>&1
echo "make_mutants.py of the export, all engines: exit $?, $(grep -c ': ' "$work/logs/mutants.log") written"
rm -rf "$work/mutants"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
for side in new pin; do
  extra=()
  if [[ "$side" == pin ]]; then extra=(--pin implied_band_rounding); fi
  bash "$E/tools/run_campaign.sh" "$work/build/release/gprs_fuzz" "$work/fuzz_$side" \
    9200500000000 200001 3 --skew-singletons ${extra[@]+"${extra[@]}"} > "$work/fuzz_$side.txt" 2>&1
  differ=0
  for part in "$scratch/fuzz_release/${side}_skew_singletons"/part.*.txt; do
    if ! cmp -s "$part" "$work/fuzz_$side/$(basename "$part")"; then differ=$((differ + 1)); fi
  done
  echo "gprs_fuzz --skew-singletons ${extra[*]-} of the export: $(head -1 "$work/fuzz_$side.txt" | cut -d' ' -f1-7); part files that differ from the gate run: $differ of 3"
done
echo "end of the export check"
