#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# fuzz_hold.sh <tree (gpu_presolve dir)> <out dir> <seeds per profile> <procs>
#              <build: release|assert> "<side>;<side>..." ["<flag set> ..."]
# Gate G4 of the default hold of implied_band: gprs_fuzz through tools/run_campaign.sh on the
# same seeds for several engines, with GPRS_FUZZ_LIST=1 (one line per oracle failure) and
# GPRS_FUZZ_SHOW=5. It is results/numeric/m1m3/tools/fuzz_m1m3.sh, with one addition: a side
# is <name>=<dir> or <name>=<dir>@<option of gprs_fuzz>, whose <dir>/<build>/gprs_fuzz is run
# with that option behind the flags of the set; the sides are separated by semicolons. The
# sides of the hold:
#   base    the engine of 2f83cdca4
#   new     the tree as it is
#   merged  the merged engine of 15ae1c320 as it is (the band at rounding by default)
#   pin     the tree with --pin implied_band_rounding ("pin=<dir>@--pin implied_band_rounding")
# Flag sets, first seeds and counts are those of the merge: the seven of the gate (plain,
# columns, singletons, probing_switches, skew, skew_singletons, skew_kept), probing_wide and
# skew_columns; 200,001 seeds per profile are 3,000,015 models with 3 processes; the k-th set
# starts at 9200000000000 + k * 1e8.
# A run whose totals are there is not run again. FIRST_SEED names another first seed.
set -uo pipefail
tree="$1"; out="$2"; count="$3"; procs="$4"; build="$5"; sides="$6"; wanted="${7:-}"
first="${FIRST_SEED:-9200000000000}"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
log="$out/log.txt"
echo "$(date +%H:%M:%S) start: $count seeds per profile, $build build, $procs processes" >> "$log"
IFS=';' read -r -a side_list <<< "$sides"
k=0
for set in "plain:" "columns:--columns" "singletons:--singletons" \
  "probing_switches:--probing --switches" "skew:--skew" "skew_singletons:--skew-singletons" \
  "skew_kept:--skew-kept" "probing_wide:--probing-wide" "skew_columns:--skew --columns"; do
  name="${set%%:*}"
  read -r -a flags <<< "${set#*:}"
  seed=$((first + k * 100000000))
  k=$((k + 1))
  if [[ -n "$wanted" && " $wanted " != *" $name "* ]]; then continue; fi
  for side in "${side_list[@]}"; do
    side="${side# }"
    tag="${side%%=*}_$name"
    spec="${side#*=}"
    extra=()
    if [[ "$spec" == *@* ]]; then read -r -a extra <<< "${spec#*@}"; fi
    bin="${spec%%@*}/$build/gprs_fuzz"
    if [[ -s "$out/$tag.txt" ]] && grep -q "^models " "$out/$tag.txt"; then continue; fi
    t0=$SECONDS
    bash "$tree/tools/run_campaign.sh" "$bin" "$out/$tag" "$seed" "$count" "$procs" \
      ${flags[@]+"${flags[@]}"} ${extra[@]+"${extra[@]}"} > "$out/$tag.txt" 2>&1
    code=$?
    echo "$(date +%H:%M:%S) $tag: exit $code in $((SECONDS - t0)) s, first seed $seed, flags '${flags[*]-} ${extra[*]-}', $(head -1 "$out/$tag.txt")" >> "$log"
  done
done
echo "$(date +%H:%M:%S) end" >> "$log"
