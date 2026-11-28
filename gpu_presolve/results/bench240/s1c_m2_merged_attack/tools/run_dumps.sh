#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# run_dumps.sh <engine: merged|sw|sp|pr|base> <build: release|assert> <set: d240|d17> <label> [tool argument]...
# One run of the merged tree's tools/run_engine.py with the gprs_presolve of my build of the
# engine, one repetition, one process. Summary: runs/<engine>_<build>/<set>/<label>/summary.json
# The 17 local dumps are read (never written) from the main worktree's gpu_presolve/local_dumps.
set -uo pipefail
SCRATCH=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad
S=$SCRATCH/s1c_m2_merge4_attack
engine=$1; build=$2; set=$3; label=$4
shift 4
args=()
for a in "$@"; do args+=("--tool-arg=$a"); done
tool=$S/build/$engine/$build/gprs_presolve
root=$S/runs/${engine}_$build
mkdir -p "$root/$set" "$S/logs/runs"
cd $S/export/merged/gpu_presolve || exit 2
if [[ "$set" == d240 ]]; then
  where=(--dumps "$SCRATCH/csr_dumps_bench" --testbed testbed/benchmark240.json --set all)
else
  where=(--dumps /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps --set all
    --only "istanbul-no-cutoff,wachplan,radiationm18-12-05,ns1830653,unitcal_7,brazil3,piperout-d27,uccase9,sorrell3,supportcase42,triptim1,neos-4306827-ravan,var-smallemery-m6j6,rd-rplusc-21,neos-5116085-kenana,bnatt500,fhnw-binpack4-4")
fi
python3 tools/run_engine.py --tool "$tool" "${where[@]}" --reps 1 --jobs 1 \
  --out "$root/$set/$label" ${args[@]+"${args[@]}"} > "$S/logs/runs/${engine}_${build}_${set}_$label.log" 2>&1
code=$?
n=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d['instances']), d.get('failures'))" "$root/$set/$label/summary.json" 2> /dev/null)
echo "$(date +%H:%M:%S) ${engine}_$build $set $label [$*]: exit $code, instances and failures: $n" >> "$S/logs/runs.log"
