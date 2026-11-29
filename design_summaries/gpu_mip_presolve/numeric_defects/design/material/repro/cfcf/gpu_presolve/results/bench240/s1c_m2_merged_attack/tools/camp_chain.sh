#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# camp_chain.sh <build: release|assert> <first seed> <seeds per profile> <processes> <tag>
# The campaign of the merged engine with --switches over six kinds, one after another.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
build="$1"; first="$2"; count="$3"; procs="$4"; tag="$5"
bin=$S/build/merged/$build/gprs_fuzz
rc=$S/export/merged/gpu_presolve/tools/run_campaign.sh
k=0
for kind in "" "--singletons" "--columns" "--probing" "--probing --columns" "--probing --singletons"; do
  name=$(echo "none $kind" | tr -d ' -' )
  out=$S/camp/${tag}_${build}_$name
  start=$(date +%s)
  bash $rc $bin $out $((first + k * 2 * count)) $count $procs --switches $kind > $out.txt 2>&1
  code=$?
  echo "${tag}_${build}_$name (first seed $((first + k * 2 * count)), $count seeds per profile, options: --switches $kind): exit $code in $(( $(date +%s) - start )) s" | tee -a $out.txt
  k=$((k + 1))
done
