#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_extra.sh: beyond what part 5 asks for, the two kinds in which simple probing meets
# the singleton columns, on the integrated engine (clean export of dad2f664e), with --switches,
# tools/run_campaign.sh with 3 processes:
#   release build, 15 profiles x 1,000,002 seeds: --probing --columns, --probing --singletons
#   assertion build, 15 profiles x 500,001 seeds: the same two
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
R="$S/head_export/gpu_presolve"
out="$S/camp"
export GPRS_FUZZ_LIST=1
run() { # <tag> <build> <first seed> <seeds per profile> <processes> [options...]
  local tag="$1" build="$2" first="$3" count="$4" procs="$5"
  shift 5
  local start code
  start=$(date +%s)
  bash "$R/tools/run_campaign.sh" "$S/build/$build/gprs_fuzz" "$out/$tag" "$first" "$count" "$procs" \
    "$@" > "$out/$tag.txt" 2>&1
  code=$?
  echo "$(date +%H:%M:%S) $tag: exit $code, $(($(date +%s) - start)) s, $build build, first seed $first, $count seeds per profile, $procs processes, options: $*" >> "$out/log_extra.txt"
}
run rel_probing_columns release 201000000000 1000002 3 --switches --probing --columns
run rel_probing_singletons release 202000000000 1000002 3 --switches --probing --singletons
run as_probing_columns assert 203000000000 500001 3 --switches --probing --columns
run as_probing_singletons assert 204000000000 500001 3 --switches --probing --singletons
echo "$(date +%H:%M:%S) finished" >> "$out/log_extra.txt"
