#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# seeds22.sh <build root>: the 22 seeds of the triage, release and assertion build.
# Prints one line per run: name profile seed option build exit-code failures.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
root="${1:-$S/build}"
fails=0
runs=0
while read -r name profile seed option; do
  [[ -z "$name" ]] && continue
  opt=()
  [[ "$option" != "-" ]] && opt=("$option")
  for b in release assert; do
    out="$("$root/$b/gprs_fuzz" "$seed" 1 "${opt[@]}" --profile "$profile" 2>&1)"
    code=$?
    f="$(printf '%s\n' "$out" | grep -o 'failures [0-9]*' | head -1)"
    echo "$name $profile $seed $option $b exit=$code $f"
    runs=$((runs + 1))
    [[ $code -ne 0 ]] && fails=$((fails + 1)) && printf '%s\n' "$out" | head -5
  done
done <<'EOF'
a1 huge_parallel 32077278 --singletons
a2 open_ends 5302642968 --singletons
a3 huge_parallel 10100538218 -
b open_ends 403349198 -
n1 dense 1000003670828 -
n2 huge_parallel 1000052005627 -
n3 huge_equations 1000052005627 -
n4 dense 1000070054017 -
n5 huge_parallel 1000074524938 -
n6 huge_equations 1000149468558 --singletons
n7 open_ends 1000110929538 --singletons
n8 equations 1000118664898 --singletons
n9 huge_parallel 1000130321033 --singletons
m1 huge_parallel 1000209869848 --columns
m2 huge_parallel 1000213883241 --columns
m3 huge_parallel 1000242124018 --columns
m4 open_ends 1000294564032 --columns
m5 huge_parallel 1000342975398 -
m6 bounded_continuous 1000427998608 --singletons
m7 huge_equations 1000409012258 --singletons
m8 huge_parallel 1000409012258 --singletons
m9 open_ends 1000407955258 --singletons
EOF
echo "runs $runs failed $fails"
