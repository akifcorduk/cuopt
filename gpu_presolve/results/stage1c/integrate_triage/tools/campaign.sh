#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign.sh: the campaigns of part 5 on the integrated engine (clean export of dad2f664e),
# tools/run_campaign.sh with 3 processes (2 for the skew runs), one run after the other.
#   release build, --switches, 15 profiles x 1,000,002 seeds: no profile option, --singletons,
#     --columns, --probing (15,000,030 models each, 60,000,120 in all)
#   assertion build, --switches, 15 profiles x 500,001 seeds: the same four (7,500,015 each,
#     30,000,060 in all)
#   release build, 15 profiles x 700,000 seeds from 20000000000 (the seeds of the attack's
#     release campaign, 10,500,000 models each): --skew, --skew-singletons, --skew-kept at the
#     default limit, then the same three with --parallel-skew-units inf
# Every oracle failure is listed (GPRS_FUZZ_LIST).
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
R="$S/head_export/gpu_presolve"
out="$S/camp"
mkdir -p "$out"
export GPRS_FUZZ_LIST=1
run() { # <tag> <build> <first seed> <seeds per profile> <processes> [options...]
  local tag="$1" build="$2" first="$3" count="$4" procs="$5"
  shift 5
  local start
  start=$(date +%s)
  bash "$R/tools/run_campaign.sh" "$S/build/$build/gprs_fuzz" "$out/$tag" "$first" "$count" "$procs" \
    "$@" > "$out/$tag.txt" 2>&1
  echo "$(date +%H:%M:%S) $tag: exit $?, $(($(date +%s) - start)) s, $build build, first seed $first, $count seeds per profile, $procs processes, options: $*" >> "$out/log.txt"
}
for part in ${PARTS:-release assert skew skewinf}; do
  case "$part" in
    release)
      run rel_plain release 191000000000 1000002 3 --switches
      run rel_singletons release 192000000000 1000002 3 --switches --singletons
      run rel_columns release 193000000000 1000002 3 --switches --columns
      run rel_probing release 194000000000 1000002 3 --switches --probing
      ;;
    assert)
      run as_plain assert 195000000000 500001 3 --switches
      run as_singletons assert 196000000000 500001 3 --switches --singletons
      run as_columns assert 197000000000 500001 3 --switches --columns
      run as_probing assert 198000000000 500001 3 --switches --probing
      ;;
    skew)
      run skew.64 release 20000000000 700000 2 --skew
      run skew-singletons.64 release 20000000000 700000 2 --skew-singletons
      run skew-kept.64 release 20000000000 700000 2 --skew-kept
      ;;
    skewinf)
      run skew.inf release 20000000000 700000 2 --skew --parallel-skew-units inf
      run skew-singletons.inf release 20000000000 700000 2 --skew-singletons --parallel-skew-units inf
      run skew-kept.inf release 20000000000 700000 2 --skew-kept --parallel-skew-units inf
      ;;
  esac
  echo "$(date +%H:%M:%S) part $part finished" >> "$out/log.txt"
done
