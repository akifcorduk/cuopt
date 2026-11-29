#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# fuzz_sets.sh <tree (gpu_presolve dir)> <base build dir> <new build dir> <out dir> <procs>
#              <seeds per profile> <list file>
# The review of milestone M1 of the numerical repair: gprs_fuzz of the base and of the branch on
# the same seeds through tools/run_campaign.sh, with GPRS_FUZZ_LIST=1 and GPRS_FUZZ_SHOW=5.
# The list file has one flag set per line:
#   <name>|<first seed>|<family for GPRS_FUZZ_OFF, or ->|<flags of gprs_fuzz>
# FUZZ_BUILD names the build (release, the default, or assert); FUZZ_SIDES the engines
# ("base new").
set -uo pipefail
tree="$1"; base="$2"; new="$3"; out="$4"; procs="$5"; count="$6"; list="$7"
build="${FUZZ_BUILD:-release}"
sides="${FUZZ_SIDES:-base new}"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
log="$out/log.txt"
while IFS='|' read -r name first off flags; do
  if [[ -z "$name" || "$name" == \#* ]]; then continue; fi
  for side in $sides; do
    dir="$base"
    if [[ "$side" == new ]]; then dir="$new"; fi
    t0=$SECONDS
    if [[ "$off" != "-" ]]; then export GPRS_FUZZ_OFF="$off"; else unset GPRS_FUZZ_OFF; fi
    # The flags are words of a command line.
    # shellcheck disable=SC2086
    bash "$tree/tools/run_campaign.sh" "$dir/$build/gprs_fuzz" "$out/${side}_$name" "$first" \
      "$count" "$procs" $flags > "$out/${side}_$name.txt" 2>&1
    code=$?
    echo "$(date +%H:%M:%S) ${side}_$name: exit $code in $((SECONDS - t0)) s, first seed $first," \
      "off '$off', flags '$flags', $(head -1 "$out/${side}_$name.txt")" >> "$log"
  done
done < "$list"
echo "$(date +%H:%M:%S) end" >> "$log"
