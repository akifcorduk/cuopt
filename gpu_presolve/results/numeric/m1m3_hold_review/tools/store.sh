#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# store.sh: the tables and the scripts of the check into results/numeric/m1m3_hold_review.
set -euo pipefail
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_9d2de29d-7f6-2/gpu_presolve
R="$W/results/numeric/m1m3_hold_review"
L="$V/logs"
mkdir -p "$R"/{tools,merge,gates,catalogue,planted,tests,models}
# the absolute paths of the scratch directory are of no use in a stored table
clean() { sed -e "s|$V/||g" -e "s|/private/tmp/claude-502/[^ ]*/scratchpad/||g" -e 's/[[:space:]]*$//' "$1" > "$2"; }
# The scripts are in tools/ already, as the commit hooks formatted them (ruff, the SPDX lines);
# the runs used the copies of the scratch directory, which differ in that alone.
bash "$V/scripts/merge_diffs.sh" > "$R/merge/lines.txt"
clean "$L/readme_m1m3.txt" "$R/tests/readme_m1m3.txt"
clean "$L/ident_cmp.txt" "$R/gates/identity_dumps.txt"
{
  grep -v "^ident_\|^$" "$L/ident_random.log" | sed 's/, stderr a:.*//'
  echo "== control on the 1,080,000 results from 5610000000000: the merged engine as it is | the hold tip as it is"
  cat "$L/control_big_hold_merged.txt"
  echo "== control on the 1,080,000 results from 5620000000000: M1 as it is | the merged engine as it is"
  cat "$L/control_big_merged_m1.txt"
} | sed 's/, stderr a:.*//' > "$R/gates/identity_random.txt"
{
  cat "$L/g4_table.txt"
  echo "== the hold tip as it is against M1 alone, without the line 'guards' of the hold tip"
  python3 "$V/scripts/fuzz_m1_hold.py" "$V/fuzz"
  echo "== the runs"
  cut -c1-260 "$L/g4.log"
  echo "== a stored figure of the hold reproduced: --skew-singletons on the seeds of the merge's gate (first seed 9200500000000)"
  cat "$L/fuzz_stored.txt"
} > "$R/gates/fuzz_table.raw"
clean "$R/gates/fuzz_table.raw" "$R/gates/fuzz_table.txt"
rm "$R/gates/fuzz_table.raw"
clean "$L/judged_table.txt" "$R/gates/judged.txt"
# Of the judged lines (one per seed and position) those of the seeds that are wrong in a position.
for f in "$V"/judged/*.judged.txt; do
  name="$(basename "$f" .judged.txt)"
  grep "class=engine" "$f" | awk '{print $1 " " $2 " "}' | sort -u > "$V/judged/$name.wrong_seeds"
  grep -F -f "$V/judged/$name.wrong_seeds" "$f" > "$V/judged/$name.wrong_lines" || true
  clean "$V/judged/$name.wrong_lines" "$R/gates/judged_wrong_$name.txt"
done
{
  bash "$V/scripts/catalogue_cmp.sh"
  echo "== the moves of the verdict (verdict_moves.py)"
  cat "$L/verdict_moves.txt"
  echo "== the runs"
  for f in "$V"/catalogue/*.out; do echo "$(basename "$f" .out): $(tail -1 "$f")"; done
} > "$R/catalogue/summary.raw"
clean "$R/catalogue/summary.raw" "$R/catalogue/summary.txt"
rm "$R/catalogue/summary.raw"
clean "$L/g3.txt" "$R/planted/summary.txt"
clean "$L/g3_triage.txt" "$R/planted/triage.txt"
clean "$L/planted_trace.txt" "$R/planted/trace.txt"
cp "$V/planted/turned.tsv" "$R/planted/turned.tsv"
for side in base hold; do
  python3 "$W/tools/numeric/campaign.py" total "$V/planted/$side" > "$R/planted/$side.totals.tsv"
done
python3 "$W/tools/numeric/campaign.py" total "$V/planted/base321" > "$R/planted/base_321.totals.tsv"
python3 "$V/export_hold/gpu_presolve/tools/numeric/campaign.py" total "$V/planted/base321" > "$R/planted/base_321.totals_before_the_correction.tsv"
cp "$V/planted/base321/seed_321.json" "$R/planted/base_321.json"
for m in 9102_23182 9104_1956 9104_16694; do cp "$V/planted/models/planted_$m.txt" "$R/planted/planted_$m.txt"; done
clean "$L/tooltest.txt" "$R/tests/tooltest.txt"
clean "$L/tests_moves.txt" "$R/tests/moves.txt"
clean "$L/unit_tests_tool.txt" "$R/tests/unit_tests_tool.txt"
clean "$L/repin.txt" "$R/tests/repin.txt"
{
  echo "The wrong engines on the export of commit 1c6bd18c5 (tools/vmutants.sh): the totals of gprs_tests"
  echo "and the tests that fail (a pending test that passes on a wrong engine fails the run)."
  cat "$L/mutants_final.txt"
  echo
  echo "Against the stored table of the hold (results/numeric/m1m3_hold/gates/wrong_engines.txt), by name"
  echo "(tools/mutants_compare.py):"
  cat "$L/mutants_compare.txt"
} > "$L/wrong_engines.raw"
clean "$L/wrong_engines.raw" "$R/tests/wrong_engines.txt"
clean "$L/stored_check.txt" "$R/tests/stored_scripts.txt"
clean "$L/export_check.txt" "$R/tests/export_check.txt"
clean "$L/refusals.txt" "$R/tests/refusals.txt"
clean "$L/pending.txt" "$R/tests/pending.txt"
clean "$L/lost_models.txt" "$R/models/judged.txt"
for m in dense_5500800029457 dense_5500800142434 huge_equations_5500500189686; do cp "$V/lost/$m.txt" "$R/models/skew_$m.txt"; done
for t in default.5500800058686 dense.5500800112592; do
  python3 "$V/scripts/trace_to_model.py" "$V/judged/skew_columns/$t.pin.jsonl" "skew $(echo "$t" | tr '.' ' ')" A4 \
    "gprs_fuzz --skew --columns, the model that the presolve got; lost with --pin implied_band_rounding" \
    > "$R/models/skew_$(echo "$t" | tr '.' '_')_pin.txt"
done
ls -R "$R" | head -120
