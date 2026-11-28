#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# bench.sh <gprs_presolve> <set: d240|d17> <out root> <label> [tool argument]...
# One run of tools/run_engine.py: the tool on the 240 local dumps or on the 17 local dumps,
# one repetition, JOBS processes (default 3). The summary goes to <out root>/<set>/<label>.
set -uo pipefail
SCRATCH=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad
S=$SCRATCH/s1c_m2_triage
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_6b42f600-a56-1/gpu_presolve
tool=$1
set=$2
root=$3
label=$4
shift 4
args=()
for a in "$@"; do args+=("--tool-arg=$a"); done
mkdir -p "$root/$set" "$S/logs/bench"
cd "$W" || exit 2
if [[ "$set" == d240 ]]; then
  where=(--dumps "$SCRATCH/csr_dumps_bench" --testbed testbed/benchmark240.json --set all)
else
  where=(--dumps /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps --set all
    --only "istanbul-no-cutoff,wachplan,radiationm18-12-05,ns1830653,unitcal_7,brazil3,piperout-d27,uccase9,sorrell3,supportcase42,triptim1,neos-4306827-ravan,var-smallemery-m6j6,rd-rplusc-21,neos-5116085-kenana,bnatt500,fhnw-binpack4-4")
fi
python3 tools/run_engine.py --tool "$tool" "${where[@]}" --reps 1 --jobs "${JOBS:-3}" \
  --out "$root/$set/$label" ${args[@]+"${args[@]}"} > "$S/logs/bench/${set}_$(basename "$root")_$label.log" 2>&1
code=$?
n=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d['instances']), d.get('failures'))" "$root/$set/$label/summary.json" 2> /dev/null)
echo "$(date +%H:%M:%S) $(basename "$root") $set $label [$*]: exit $code, instances and failures: $n" >> "$S/logs/bench.log"
