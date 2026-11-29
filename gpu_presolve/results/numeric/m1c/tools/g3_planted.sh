#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# g3_planted.sh <tree (gpu_presolve dir)> <gprs_numeric> <out dir> [processes]
# Gate G3 of step M1c: the planted-class campaign under the exact judge
# (tools/numeric/campaign.py) with subtraction_shift exact and factor.
#   baseline  the 100,000 models of results/numeric/s0/planted (seeds 11, 12 with 10,000 models,
#             21 to 24 with 20,000), default options: compared with the stored verdicts of the
#             engine before the step
#   plain     seeds 3101 to 3110, 100,000 models each, no knob, the default options, primal-only
#             mode and each family off in turn (--sets all): 1,000,000 models, 10,000,000 results
#   knobs     seeds 3201 and 3202, 20,000 models each, every knob at 0.25, --sets all (a model
#             with knobs takes ten times as long under the judge)
# One process per seed and position, <processes> at a time (default 2). Then g3_compare.py.
# A seed whose verdicts are there is not run again. campaign.py runs through g3_campaign.py,
# which names one tally that the tool of this branch cannot write.
set -uo pipefail
tree="$1"
driver="$2"
out="$3"
procs="${4:-2}"
tool="$tree/tools/numeric/campaign.py"
wrapper="$tree/results/numeric/m1c/tools/g3_campaign.py"
knobs="k1=0.25,k2=0.25,k3=0.25,k4=0.25,k5=0.25,k6=0.25,k7=0.25,k8=0.25"
mkdir -p "$out"
jobs_file="$out/jobs.txt"
: > "$jobs_file"
for position in exact factor; do
  for pair in "11 10000" "12 10000" "21 20000" "22 20000" "23 20000" "24 20000"; do
    read -r seed count <<< "$pair"
    echo "baseline_$position $seed $count default - $position" >> "$jobs_file"
  done
  for seed in 3101 3102 3103 3104 3105 3106 3107 3108 3109 3110; do
    echo "plain_$position $seed 100000 all - $position" >> "$jobs_file"
  done
  for seed in 3201 3202; do
    echo "knobs_$position $seed 20000 all $knobs $position" >> "$jobs_file"
  done
done
run_one() {
  local dir="$1" seed="$2" count="$3" sets="$4" knob="$5" position="$6"
  if [[ -f "$out/$dir/seed_$seed.verdicts.txt" ]]; then return 0; fi
  local args=(run "$driver" "$seed" "$count" "$out/$dir" --sets "$sets"
    --flags "--subtraction-shift $position")
  if [[ "$knob" != "-" ]]; then args+=(--knobs "$knob"); fi
  local t0=$SECONDS
  python3 "$wrapper" "$tree/tools/numeric" "${args[@]}" > "$out/$dir.seed_$seed.txt" 2>&1
  echo "$dir seed $seed: exit $? in $((SECONDS - t0)) s" >> "$out/log.txt"
}
export -f run_one
export driver out tool wrapper tree
xargs -P "$procs" -L 1 bash -c 'run_one "$@"' _ < "$jobs_file"
for kind in baseline plain knobs; do
  for position in exact factor; do
    echo "== ${kind}_$position"
    python3 "$tool" total "$out/${kind}_$position" | tail -1
  done
done
python3 "$tree/results/numeric/m1c/tools/g3_compare.py" "$tree/results/numeric/s0/planted" \
  "$out/baseline_factor" "the engine before the step (stored)" "factor"
python3 "$tree/results/numeric/m1c/tools/g3_compare.py" "$tree/results/numeric/s0/planted" \
  "$out/baseline_exact" "the engine before the step (stored)" "exact"
for kind in plain knobs; do
  python3 "$tree/results/numeric/m1c/tools/g3_compare.py" "$out/${kind}_factor" \
    "$out/${kind}_exact" "factor, $kind" "exact, $kind"
done
