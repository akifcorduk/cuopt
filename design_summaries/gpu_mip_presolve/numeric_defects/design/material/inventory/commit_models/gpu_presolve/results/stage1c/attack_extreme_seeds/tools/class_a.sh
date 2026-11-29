#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Part 4 a: the eight seeds of class (a) on the engine of 6cfddea0e (trace build): the outward
# moves of the bounds against the rule (moves.py), and the objective of the result.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
cd "$S/part4" || exit 1
while read -r name profile seed option; do
  opt=()
  [[ "$option" != "-" ]] && opt=("$option")
  "$S/trace/head/attack_trace" --seed "$seed" --profile "$profile" ${opt[@]+"${opt[@]}"} \
    --dump "$name.model.txt" > "$name.jsonl"
  echo "== $name $profile $seed $option"
  python3 -I "$S/exact/moves.py" "$name.jsonl" | grep -v "no row implies"
done <<'EOF'
a2 open_ends 5302642968 --singletons
a3 huge_parallel 10100538218 -
n1 dense 1000003670828 -
n2 huge_parallel 1000052005627 -
n3 huge_equations 1000052005627 -
n4 dense 1000070054017 -
m4 open_ends 1000294564032 --columns
m6 bounded_continuous 1000427998608 --singletons
EOF
