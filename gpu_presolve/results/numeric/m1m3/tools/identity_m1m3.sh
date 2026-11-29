#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# identity_m1m3.sh <tree (gpu_presolve dir)> <base gprs_presolve> <new gprs_presolve> <out dir>
# Gates G1 and G2 of the merge of M1 and M3 on the 240 benchmark dumps and the 17 local dumps,
# default options and primal-only mode. Runs (tools/run_engine.py --set all --reps 1 --jobs 3):
#   base        the engine of the base (2f83cdca4)
#   base_drop   the same with --offset-low dropped
#   today       the merged engine with its four new switches in today's position
#   today_drop  the same with --offset-low dropped: all five switches of the repair as before it
#   new         the merged engine as it is
# and the comparisons (tools/compare_runs.py): today against base; today_drop against base
# without the offset pair, and against base_drop with it; new against base. Then the sizes
# (results/numeric/m3/tools/sizes.py) and the summary of results/numeric/m1/tools.
set -uo pipefail
tree="$1"; base="$2"; new="$3"; out="$4"
jobs="${IDENT_JOBS:-3}"
# The two dump directories of this Mac; BENCH_DUMPS and LOCAL_DUMPS name others.
bench="${BENCH_DUMPS:-/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench}"
local_dumps="${LOCAL_DUMPS:-/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps}"
today=(--singleton-rounding column --column-crossing column-tolerance --rest-error with-own-term
  --implied-band tolerance-share)
names=""
for dump in "$local_dumps"/*.csr; do
  names="${names:+$names,}$(basename "$dump" .csr)"
done
mkdir -p "$out"
log="$out/log.txt"
: > "$log"
run() { # <name> <tool> <set: 240|17> [tool args]
  local name="$1" tool="$2" which="$3"
  shift 3
  local args=()
  for a in "$@"; do args+=("--tool-arg=$a"); done
  local t0=$SECONDS
  if [[ "$which" == 240 ]]; then
    python3 "$tree/tools/run_engine.py" --tool "$tool" --dumps "$bench" --out "$out/$name" --set all \
      --testbed "$tree/testbed/benchmark240.json" --reps 1 --jobs "$jobs" ${args[@]+"${args[@]}"} \
      > "$out/$name.txt" 2>&1
  else
    python3 "$tree/tools/run_engine.py" --tool "$tool" --dumps "$local_dumps" --out "$out/$name" --set all \
      --testbed "$tree/testbed/testbed.json" --only "$names" --reps 1 --jobs "$jobs" ${args[@]+"${args[@]}"} \
      > "$out/$name.txt" 2>&1
  fi
  echo "$name: exit $? in $((SECONDS - t0)) s; $(tail -1 "$out/$name.txt")" >> "$log"
}
compare() { # <a> <b> [compare_runs.py arguments]
  local a="$1" b="$2"
  shift 2
  echo "== $b against $a $*" >> "$log"
  python3 "$tree/tools/compare_runs.py" "$out/$a" "$out/$b" "$@" >> "$log" 2>&1
  echo "exit $?" >> "$log"
}
for which in 240 17; do
  for mode in default primal; do
    extra=()
    if [[ "$mode" == primal ]]; then extra=(--primal-only); fi
    tag="${which}_${mode}"
    run "base_$tag" "$base" "$which" ${extra[@]+"${extra[@]}"}
    run "base_drop_$tag" "$base" "$which" ${extra[@]+"${extra[@]}"} --offset-low dropped
    run "today_$tag" "$new" "$which" ${extra[@]+"${extra[@]}"} "${today[@]}"
    run "today_drop_$tag" "$new" "$which" ${extra[@]+"${extra[@]}"} "${today[@]}" --offset-low dropped
    run "new_$tag" "$new" "$which" ${extra[@]+"${extra[@]}"}
  done
done
for which in 240 17; do
  for mode in default primal; do
    tag="${which}_${mode}"
    compare "base_$tag" "today_$tag"
    compare "base_$tag" "today_drop_$tag" --ignore objective_offset
    compare "base_drop_$tag" "today_drop_$tag"
    compare "base_$tag" "new_$tag"
    for side in today today_drop new; do
      echo "-- sizes, ${side}_$tag against base_$tag" >> "$log"
      python3 "$tree/results/numeric/m3/tools/sizes.py" "$out/base_$tag" "$out/${side}_$tag" >> "$log" 2>&1
    done
  done
done
echo "== summary (results/numeric/m1/tools/identity_summary.py)" >> "$log"
python3 "$tree/results/numeric/m1/tools/identity_summary.py" "$out" >> "$log" 2>&1
cat "$log"
