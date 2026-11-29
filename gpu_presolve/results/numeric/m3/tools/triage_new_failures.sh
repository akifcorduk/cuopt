#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# triage_new_failures.sh <tree (gpu_presolve dir)> <build dir of the branch> <work dir>
#                        <out dir of campaign_m3.sh> <flag set> "<options of the campaign>"
# The oracle failures of a flag set of gate G4 that the branch has and the base has not, each
# judged exactly for the model that the presolve got: the tool attack_dump and the judge
# exact_judge.py of results/stage1c/campaign/s1c_switch_table_attack/tools, built against the
# branch. Per seed two lines: the branch at its options, and with the band of the tolerance
# share (--set implied_band_tolerance_share), which is the base.
set -uo pipefail
tree="$1"; build="$2"; work="$3"; out="$4"; name="$5"; campaign="$6"
tools="$tree/results/stage1c/campaign/s1c_switch_table_attack/tools"
mkdir -p "$work"
if [[ ! -x "$work/attack_dump" ]]; then
  c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include" "-I$tree/tools" \
    -Wno-unused-function "-DNEW_FUZZ=\"$tree/tools/gprs_fuzz.cpp\"" "$tools/attack_dump.cpp" \
    "$build/release/obj/tests_oracle.o" "$build/release/libgprs_host.a" -o "$work/attack_dump" || exit 1
fi
list() { grep -h "^LIST " "$out/$1"/part.*.txt | awk '{print $2, $3}' | sort; }
comm -13 <(list "${name}_base") <(list "${name}_new") | while read -r profile seed; do
  bash "$tools/judge_seed.sh" "$work/attack_dump" "$work/$name" "$profile" "$seed" "$campaign" \
    "" "--set implied_band_tolerance_share"
done
