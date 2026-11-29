#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The exact judgement of every failing seed of the skew and wide sets, three sets at a time.
A="${ATTACK_DIR:?the scratch directory of the review}"
one() { bash "$A/judge_all_failures.sh" "$A/g4_release" "$1" "$2" > "$A/judged/all.$1.txt" 2>&1; }
one skew_singletons "--skew-singletons" &
one skew_singletons_switches "--skew-singletons --switches" &
one skew_columns "--skew --columns" &
wait
one skew "--skew" &
one skew_kept "--skew-kept" &
one probing_wide "--probing-wide" &
wait
one probing_wide_switches "--probing-wide --switches"
cat "$A"/judged/all.*.txt
