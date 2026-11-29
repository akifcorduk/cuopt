#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_m1.sh <tree (gpu_presolve dir)> <base build dir> <new build dir> <out dir> <procs>
#                [<seeds per profile> [<build: release|assert> [<sides: "base new">]]]
# Gate G4 of milestone M1: gprs_fuzz through tools/run_campaign.sh on the same seeds for the
# engine of the base and of the branch, with GPRS_FUZZ_LIST=1 (one line per oracle failure) and
# GPRS_FUZZ_SHOW=5. Flag sets: none, --columns, --singletons, --probing --switches, --skew,
# --skew-singletons, --skew-kept and --probing-wide (no part of a campaign: the base fails
# there at the default options). 200,000 seeds per profile are 3,000,000 models.
set -uo pipefail
tree="$1"; base="$2"; new="$3"; out="$4"; procs="$5"
count="${6:-200000}"; build="${7:-release}"; sides="${8:-base new}"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
log="$out/log.txt"
echo "$(date +%H:%M:%S) start: $count seeds per profile, $build build, $procs processes" >> "$log"
run() { # <name> <first seed> [flags]
  local name="$1" first="$2"
  shift 2
  local side dir t0 code
  for side in $sides; do
    dir="$base"
    if [[ "$side" == new ]]; then dir="$new"; fi
    t0=$SECONDS
    bash "$tree/tools/run_campaign.sh" "$dir/$build/gprs_fuzz" "$out/${side}_$name" "$first" "$count" \
      "$procs" "$@" > "$out/${side}_$name.txt" 2>&1
    code=$?
    echo "$(date +%H:%M:%S) ${side}_$name: exit $code in $((SECONDS - t0)) s, first seed $first, flags '$*', $(head -1 "$out/${side}_$name.txt")" >> "$log"
  done
}
run plain 6100000000000
run columns 6100100000000 --columns
run singletons 6100200000000 --singletons
run probing_switches 6100300000000 --probing --switches
run skew 6100400000000 --skew
run skew_singletons 6100500000000 --skew-singletons
run skew_kept 6100600000000 --skew-kept
run probing_wide 6100700000000 --probing-wide
echo "$(date +%H:%M:%S) end" >> "$log"
