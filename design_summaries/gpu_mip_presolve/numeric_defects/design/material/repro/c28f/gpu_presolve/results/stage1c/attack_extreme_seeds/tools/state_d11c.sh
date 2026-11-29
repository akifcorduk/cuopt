#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The record of the state without the subtraction limit (d11c511b2), from the runs of d11c.sh.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
T=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage
echo "d11c511b2 (3b535f870 and d11c511b2 on ff6af6000: the limit of the merge and the oracle,"
echo "without the limit of the subtraction), from an archive export of the commit, on this machine."
echo "build_host_local.sh, assertion build then release build: $(grep '^[0-9]* tests, ' "$S/build_d11c.log" | tr '\n' ';')"
echo "  (504 = the 505 of 6cfddea0e less near_skewed_core_is_not_subtracted, which de07247da adds)"
echo "the 22 seeds of the triage, release and assertion build: $(tail -1 "$S/seeds22_d11c.txt")"
echo "identity with 6cfddea0e on the 257 dumps, default options (status, sizes, reduced-model hash,"
echo "  fixed-point flag, rounds): $(python3 -I "$S/ident/cmp_ident.py" "$S/ident/d11c.default.txt" "$S/ident/head.default.txt" | head -1)"
echo "models (trace build, default options, the model as its own base model):"
cd "$S/part5" || exit 1
for m in lost_model lost_head_model reg1 k211590; do
  echo "  $m: $("$S/trace/d11c/attack_trace" --file "$m.txt" --quiet | tail -1)"
done
echo "  sub_skew_of_the_triage: $("$S/trace/d11c/attack_trace" --file "$T/seeds/sub_skew.txt" --quiet | tail -1)"
echo "campaign with the skew options: its engine is that of the wrong engine ps_subtracts_skewed,"
echo "  see README.txt section 5 and wrong_engines_of_the_limit.txt"
