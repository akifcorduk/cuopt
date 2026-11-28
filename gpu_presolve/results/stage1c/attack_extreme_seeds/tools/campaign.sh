#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign.sh <release|assert> <seeds per profile> <procs>
# Part 5: the campaign with the skew knob, engine of 6cfddea0e, fuzz tool of the review branch.
# Six runs: --skew, --skew-singletons and --skew-kept, each with the limit at 64 (default) and without a
# limit (--parallel-skew-units inf). Every oracle failure is listed (GPRS_FUZZ_LIST).
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_11ce9937-352-1/gpu_presolve
build="$1"
count="$2"
procs="$3"
first=20000000000
[[ "$build" == assert ]] && first=21000000000
out="$S/part5/camp"
mkdir -p "$out"
export GPRS_FUZZ_LIST=1
for knob in ${KNOBS:-skew skew-singletons skew-kept}; do
  for limit in 64 inf; do
    tag="$build.$knob.$limit"
    bash "$W/tools/run_campaign.sh" "$S/knob/$build/gprs_fuzz" "$out/$tag" "$first" "$count" "$procs" \
      "--$knob" --parallel-skew-units "$limit" > "$out/$tag.txt" 2>&1
    echo "$tag exit $? $(date +%H:%M:%S)" >> "$out/log.txt"
  done
done
echo "$build finished" >> "$out/log.txt"
