#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# triage_all.sh <release|assert>: classifies every oracle failure of the four campaign runs of
# the build (triage.sh, classify.py) and prints the table of classes per run.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
build="$1"
cd "$S/part5/camp" || exit 1
for knob in ${KNOBS:-skew skew-singletons skew-kept}; do
  for limit in 64 inf; do
    tag="$build.$knob.$limit"
    flag=--knob
    [[ "$knob" == skew-singletons ]] && flag=--knob-singletons
    [[ "$knob" == skew-kept ]] && flag=--knob-kept
    cat "$tag"/part.*.txt > "$tag.all.txt"
    bash "$S/part5/triage.sh" "$tag.all.txt" "$flag" "$limit" > "$tag.triage.txt"
    echo "== $tag: $(grep -c '^LIST' "$tag.all.txt") failures listed, $(wc -l < "$tag.triage.txt") classified"
    cut -d'|' -f2 "$tag.triage.txt" | awk '{print $1, $2, $3, $4}' | sed 's/@[0-9]*//' | sort | uniq -c | sort -rn
  done
done
