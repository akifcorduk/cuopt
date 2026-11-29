#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Part 4 a: the eleven seeds of class (b) and the far point on the engine of 6cfddea0e (trace
# build): the offset of the state as a pair after the last step, the double that the reduced
# model gets for it, and what that double loses against half a unit in its last place.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
cd "$S/part4" || exit 1
while read -r name profile seed option; do
  opt=()
  [[ "$option" != "-" ]] && opt=("$option")
  "$S/trace/head/attack_trace" --seed "$seed" --profile "$profile" ${opt[@]+"${opt[@]}"} > "$name.jsonl"
  python3 -I - "$name" "$profile" "$seed" "$option" <<'EOF'
import json, math, sys
from fractions import Fraction as F
name, profile, seed, option = sys.argv[1:5]
lines = [json.loads(s) for s in open(name + ".jsonl") if s.startswith("{")]
last, result = lines[-2], lines[-1]
hi, lo = float.fromhex(last["offset_hi"]), float.fromhex(last["offset_lo"])
value = hi + lo
lost = F(hi) + F(lo) - F(value)
half = (math.nextafter(abs(value), math.inf) - abs(value)) / 2
print("%s %s %s %s | state offset (%.17g, %.17g) | as one double %.17g | lost %.6g | half a unit %.6g | "
      "within: %s | status %s, oracle ok %s"
      % (name, profile, seed, option, hi, lo, value, float(lost), half, abs(lost) <= half,
         result["result"], result["oracle_ok"]))
EOF
done <<'EOF'
b open_ends 403349198 -
n5 huge_parallel 1000074524938 -
n6 huge_equations 1000149468558 --singletons
n7 open_ends 1000110929538 --singletons
n8 equations 1000118664898 --singletons
m1 huge_parallel 1000209869848 --columns
m3 huge_parallel 1000242124018 --columns
m5 huge_parallel 1000342975398 -
m7 huge_equations 1000409012258 --singletons
m8 huge_parallel 1000409012258 --singletons
m9 open_ends 1000407955258 --singletons
n9 huge_parallel 1000130321033 --singletons
EOF
