#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# planted_summary.sh <tree (gpu_presolve dir)> <out root of planted_m1m3.py>
#                    [<directory of the outputs of turned_triage.py>]
# Writes results/numeric/m1m3/planted from the runs of planted_m1m3.py: per part and engine the
# totals (tools/numeric/campaign.py total), and the comparisons model by model
# (results/numeric/m1/tools/planted_compare.py, results/numeric/m3/tools/turned.py,
# results/numeric/m1/tools/planted_points.py):
#   main    the merged engine against the base on the 1,000,000 models in ten option sets; on
#           the first 300,000 of them the merged engine against each branch alone and each
#           branch against the base
#   s0      the six seeds of the stored baseline at the default options: the base and the
#           merged engine in today's position against results/numeric/s0/planted (byte for
#           byte), the merged engine as it is against it
#   knobs41 the stored knob baseline (seed 41): the same against results/numeric/s0/planted_knobs
#   knobs, k2   the merged engine against the base
# With the third argument, triage_<part>.txt: the outputs <part>.<tag>.txt of turned_triage.py
# of a part, joined (triage_join.py).
# Only the parts whose runs are there are written. In the comparison of a part with knobs the
# list of the points off by what was planted is left out (one line per model).
set -uo pipefail
tree="$1"; root="$2"; triage="${3:-}"
here="$tree/results/numeric/m1m3"
out="$here/planted"
campaign="$tree/tools/numeric/campaign.py"
compare="$tree/results/numeric/m1/tools/planted_compare.py"
turned="$tree/results/numeric/m3/tools/turned.py"
points="$tree/results/numeric/m1/tools/planted_points.py"
mkdir -p "$out"
for dir in "$root"/*_*; do
  if [[ -d "$dir" ]]; then
    python3 "$campaign" total "$dir" > "$out/$(basename "$dir").totals.tsv"
  fi
done
pair() { # <part> <a> <b>: b against a
  if [[ -d "$root/$1_$2" && -d "$root/$1_$3" ]]; then
    python3 "$compare" "$root/$1_$2" "$root/$1_$3" --list 10 > "$out/$1_$3_against_$2.txt"
    echo "$1: $3 against $2: exit $? (1: a result that is right in $2 is wrong in $3)"
    if [[ "$1" != main && "$1" != s0 ]]; then
      sed -i.bak '/^== wrong results of the new run with a point off/,/^== counters/{/^== counters/!d;}' \
        "$out/$1_$3_against_$2.txt"
      rm -f "$out/$1_$3_against_$2.txt.bak"
    fi
    python3 "$turned" "$root/$1_$2" "$root/$1_$3" --list 60 > "$out/$1_$3_turned_from_$2.txt"
  fi
}
for part in main knobs k2 knobs41 s0; do
  pair "$part" base new
done
pair main base m1
pair main base m3
pair main m1 new
pair main m3 new
if [[ -d "$root/main_new" && -d "$root/main_base" ]]; then
  python3 "$points" "$root/main_new" "$root/main_base" > "$out/main_new_points.txt"
fi
stored() { # <part> <stored directory>: the base, today's position and the merged engine
  local part="$1" dir="$2" side name differ
  for side in base today new; do
    if [[ ! -d "$root/${part}_$side" ]]; then continue; fi
    differ=0
    for name in "$dir"/seed_*.verdicts.txt "$dir"/seed_*.wrong.tsv; do
      if ! cmp -s "$name" "$root/${part}_$side/$(basename "$name")"; then differ=$((differ + 1)); fi
    done
    echo "$part: $side against $dir: $differ files of verdicts and wrong results differ"
    python3 "$campaign" compare "$dir" "$root/${part}_$side" > "$out/${part}_${side}_against_stored.txt"
    echo "$part: campaign.py compare, $side against the stored baseline: exit $?"
  done
}
stored s0 "$tree/results/numeric/s0/planted"
stored knobs41 "$tree/results/numeric/s0/planted_knobs"
if [[ -n "$triage" ]]; then
  for part in main knobs k2 knobs41 s0; do
    files=("$triage/$part".?.txt)
    if [[ -s "${files[0]}" ]]; then
      python3 "$here/tools/triage_join.py" "${files[@]}" > "$out/triage_$part.txt"
      echo "triage $part: $(grep '^whose' "$out/triage_$part.txt")"
    fi
  done
fi
