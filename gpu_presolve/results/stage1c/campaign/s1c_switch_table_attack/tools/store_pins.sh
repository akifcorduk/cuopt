#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The tables of one pinned campaign (a step of run_attack.sh), with the exact judgement of its
# failures.
#
#   store_pins.sh <runs dir> <attack_dump> <work dir> <out dir> <name> [defaults]
#
# <runs dir> holds one directory per option set with default.txt and <value>.txt. Writes
#   <name>.totals.txt     one line per run (compare_pins.py)
#   <name>.added.txt      the oracle failures that a value adds, each judged exactly at the
#                         defaults and with the value (two lines; triage_added.sh)
#   <name>.removed.txt    the failures of the defaults that a pinned run does not have or has
#                         with another message
#   <name>.other_verdicts.txt  every line SECOND, SIDES, ACCEPTED, STRUCTURE-ONLY of any run
#   <name>.defaults.txt   with a sixth argument: every oracle failure of the runs at the
#                         defaults, judged exactly (the failure lines of a pinned run are those
#                         of the defaults on the same seeds but for the two files above)
#   <name>.classes.txt    counts of the exact classes
# A judged line is cut behind its field oracle=.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runs="$1"
dump="$2"
work="$3"
out="$4"
name="$5"
with_defaults="${6:-}"
mkdir -p "$work" "$out"
python3 "$here/compare_pins.py" "$runs" --added "$work/added.txt" --defaults "$work/defaults.txt" \
  --removed "$out/$name.removed.txt" --lines "$work/lines.txt" > "$out/$name.totals.txt"
grep -E "\| (SECOND|SIDES|ACCEPTED|STRUCTURE-ONLY) " "$work/lines.txt" \
  > "$out/$name.other_verdicts.txt"
cut_tail() { sed -E 's/ structure=.*$//'; }
bash "$here/triage_added.sh" "$work/added.txt" "$dump" "$work/added" | cut_tail \
  > "$out/$name.added.txt"
{
  echo "the oracle failures that a value adds, by exact class (set, value, run, class, kind):"
  awk '{print $1, $2, $5, $7, $8}' "$out/$name.added.txt" | sort | uniq -c
} > "$out/$name.classes.txt"
if [[ -n "$with_defaults" ]]; then
  bash "$here/triage_added.sh" "$work/defaults.txt" "$dump" "$work/defaults" | cut_tail \
    > "$out/$name.defaults.txt"
  {
    echo "the oracle failures of the runs at the defaults, by exact class (set, class, kind):"
    awk '{print $1, $7, $8}' "$out/$name.defaults.txt" | sort | uniq -c
  } >> "$out/$name.classes.txt"
fi
tail -n 1 "$out/$name.totals.txt"
cat "$out/$name.classes.txt"
