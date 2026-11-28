#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# models.sh <runner dir of the base engine> <runner dir of the integrated engine> <stage1c dir>
# The stored model files of the triage and of its attack on the engine of the project branch
# (base) and on the integrated engine (head), release and assertion build, default options
# unless a line names others (build_runner.sh; the model is its own base model for the oracle).
# One line per model and engine: the result of the release build, and whether the assertion
# build prints the same line.
set -uo pipefail
base="$1"
head="$2"
dir="$3"
one() { # <label> <file> [options...]
  local label="$1" file="$2"
  shift 2
  local engine rel as
  for engine in base head; do
    local r="$base"
    [[ "$engine" == head ]] && r="$head"
    rel="$("$r/release/run_model" --file "$dir/$file" --quiet "$@" 2>&1 | tail -1)"
    as="$("$r/assert/run_model" --file "$dir/$file" --quiet "$@" 2>&1 | tail -1)"
    echo "$label [$*] | $engine | $rel | assertion build: $([[ "$rel" == "$as" ]] && echo same || echo "$as")"
  done
}
A=attack_extreme_seeds
T=triage_extreme_seeds/seeds
one lost_model $A/part2/models/lost_model.txt
one lost_head_model $A/part2/models/lost_head_model.txt
one lost_head $T/lost_head.txt
for m in a_side0 a_side4 a_side60 a_side64 a_side68 a_side3000 a_sub0 a_sub60 a_sub68; do
  one $m $A/part2/models/$m.txt
done
for m in probe1 probe2 two_stage_a two_stage_b decimal_c; do
  one $m $A/part3/models/$m.txt
done
one skew_seed_9000001738 $A/part3/models/skew_seed_9000001738_parallel_equations.txt
one skew_seed_9000001738 $A/part3/models/skew_seed_9000001738_parallel_equations.txt --variant 9000001738
one reg1 $A/part5/models/reg1.txt
one sub_skew_of_the_triage $A/part5/models/sub_skew_of_the_triage.txt
one sub_skew $T/sub_skew.txt
one seed_20000017657 $A/part5/models/skew_singletons_seed_20000017657_parallel_equations.txt
one seed_20000017657 $A/part5/models/skew_singletons_seed_20000017657_parallel_equations.txt --variant 20000017657
one seed_20000211590 $A/part5/models/skew_singletons_seed_20000211590_huge_parallel.txt
one seed_20000211590 $A/part5/models/skew_singletons_seed_20000211590_huge_parallel.txt --variant 20000211590
one seed_20000361780 $A/part5/models/skew_singletons_seed_20000361780_default.txt
one seed_20000361780 $A/part5/models/skew_singletons_seed_20000361780_default.txt --variant 20000361780
one a1_m0model $T/a1_m0model.txt --variant 32077278
one a1_m0model $T/a1_m0model.txt --variant 32077278 --off singleton_cols
one b_shrunk $T/b_shrunk.txt --variant 403349198
