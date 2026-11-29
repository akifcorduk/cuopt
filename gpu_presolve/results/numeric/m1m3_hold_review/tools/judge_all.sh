#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# judge_all.sh: the exact judgement (vjudge.py) of the failing seeds of the other flag sets of
# gate G4, one process, one set after the other.
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
one() { # <set> <flags> <positions>
  python3 "$V/scripts/vjudge.py" "$V/fuzz" "$V/judged" "$1" "$2" "$3" > "$V/judged/$1.txt" 2>&1
  echo "$(date +%H:%M:%S) $1: exit $?" >> "$V/logs/judge_all.log"
}
one skew "--skew" base,hold
one skew_kept "--skew-kept" base,hold
one probing_wide "--probing-wide" base,hold
one skew_columns_singletons "--skew --columns --singletons" base,hold
one skew_kept_columns "--skew-kept --columns" base,hold
one skew_singletons "--skew-singletons" base,hold,pin
echo "$(date +%H:%M:%S) end" >> "$V/logs/judge_all.log"
