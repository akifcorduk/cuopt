#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# One model file under several option sets, each judged exactly.
#
#   judge_model.sh <attack_dump> <work dir> <model file> <options>...
#
# Each <options> is one argument with the options of attack_dump for one run, as
# "--set alias_scale_limit_inf --off singleton_cols" ("" for the defaults). Prints per run the
# line of exact_judge.py behind "<model> [<options>] |", and what the checks of the campaign
# tool said of the result (status, hash, aliases, findings of the parallel rows).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dump="$1"
work="$2"
model="$3"
shift 3
mkdir -p "$work"
name="$(basename "$model" .txt)"
k=0
for options in "$@"; do
  k=$((k + 1))
  trace="$work/$name.$k.jsonl"
  # shellcheck disable=SC2086
  "$dump" --model "$model" $options > "$trace"
  python3 -I "$here/exact_judge.py" "$trace" --label "$name [$options]"
  python3 - "$trace" << 'EOF'
import json, sys
last = [json.loads(s) for s in open(sys.argv[1]) if s.startswith("{")][-1]
print("    status %s hash %s rounds %d aliases %d parallel-row findings %d probing rows %d "
      "structure %s" % (last["result"], last["hash"], last["rounds"], last["aliases"],
                        last["parallel"], last["probing_rows"], last["structure"]))
EOF
done
