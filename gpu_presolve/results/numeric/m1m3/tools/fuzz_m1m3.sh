#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# fuzz_m1m3.sh <tree (gpu_presolve dir)> <out dir> <seeds per profile> <procs>
#              <build: release|assert> "<side> ..." ["<flag set> ..."]
# Gate G4 of the merge of M1 and M3: gprs_fuzz through tools/run_campaign.sh on the same seeds
# for several engines, with GPRS_FUZZ_LIST=1 (one line per oracle failure) and GPRS_FUZZ_SHOW=5.
# A side is a name and the build directory of its engine, <name>=<dir>, whose
# <dir>/<build>/gprs_fuzz is run: base (2f83cdca4), m1 and m3 (the two reviewed branches alone)
# and new (the merged engine).
# Flag sets: the seven of the gate (plain, columns, singletons, probing_switches, skew,
# skew_singletons, skew_kept), probing_wide (no part of a campaign: the base fails there at the
# default options) and skew_columns, where the review of M3 found the exposure of the band
# largest. 200,001 seeds per profile are 3,000,015 models with 3 processes.
# A run whose totals are there is not run again. FIRST_SEED names another first seed.
set -uo pipefail
tree="$1"; out="$2"; count="$3"; procs="$4"; build="$5"; sides="$6"; wanted="${7:-}"
first="${FIRST_SEED:-9200000000000}"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
log="$out/log.txt"
echo "$(date +%H:%M:%S) start: $count seeds per profile, $build build, $procs processes, sides $sides" >> "$log"
k=0
for set in "plain:" "columns:--columns" "singletons:--singletons" \
  "probing_switches:--probing --switches" "skew:--skew" "skew_singletons:--skew-singletons" \
  "skew_kept:--skew-kept" "probing_wide:--probing-wide" "skew_columns:--skew --columns"; do
  name="${set%%:*}"
  read -r -a flags <<< "${set#*:}"
  seed=$((first + k * 100000000))
  k=$((k + 1))
  if [[ -n "$wanted" && " $wanted " != *" $name "* ]]; then continue; fi
  for side in $sides; do
    tag="${side%%=*}_$name"
    bin="${side#*=}/$build/gprs_fuzz"
    if [[ -s "$out/$tag.txt" ]] && grep -q "^models " "$out/$tag.txt"; then continue; fi
    t0=$SECONDS
    bash "$tree/tools/run_campaign.sh" "$bin" "$out/$tag" "$seed" "$count" "$procs" \
      ${flags[@]+"${flags[@]}"} > "$out/$tag.txt" 2>&1
    code=$?
    echo "$(date +%H:%M:%S) $tag: exit $code in $((SECONDS - t0)) s, first seed $seed, flags '${flags[*]-}', $(head -1 "$out/$tag.txt")" >> "$log"
  done
done
echo "$(date +%H:%M:%S) end" >> "$log"
