#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# check_tool.sh: gprs_check of the exported merged tree against my release library and the
# stock HiGHS static library that the audit left in the scratch directory (64-bit HighsInt),
# then the check without a solver (time limits 0) on the 17 local dumps (default and
# primal-only, two cost variants, four pushed points) and on the 240 local dumps (both modes
# per dump, two cost variants, no pushed points). One process.
set -uo pipefail
SCRATCH=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad
S=$SCRATCH/s1c_m2_merge4_attack
G=$S/export/merged/gpu_presolve
HS=$SCRATCH/src/highs
HB=$SCRATCH/audit/hb/stock_i64
R=/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve
OUT=$S/check
mkdir -p "$OUT/build" "$OUT/d17" "$OUT/d240"
flags=(-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror "-I$G/include")
INC=(-isystem "$HB/inc" -isystem "$HS/extern" -isystem "$HS/highs")
for d in interfaces io io/filereader ipm ipm/ipx ipm/basiclu lp_data mip model parallel pdlp pdlp/cupdlp pdlp/hipdlp presolve qpsolver simplex util; do
  INC+=(-isystem "$HS/highs/$d")
done
if [[ ! -x $OUT/build/gprs_check ]]; then
  c++ "${flags[@]}" "${INC[@]}" -c "$G/check/gprs_check.cpp" -o "$OUT/build/gprs_check.o" || exit 1
  c++ "$OUT/build/gprs_check.o" "$S/build/merged/release/libgprs_host.a" "$HB/libhighs.a" -o "$OUT/build/gprs_check" || exit 1
fi
TOOL=$OUT/build/gprs_check
D=$R/local_dumps
DEV=istanbul-no-cutoff,wachplan,radiationm18-12-05,ns1830653,unitcal_7,brazil3,piperout-d27,uccase9,sorrell3,supportcase42,triptim1,neos-4306827-ravan,var-smallemery-m6j6,rd-rplusc-21,neos-5116085-kenana
STATUS=bnatt500,fhnw-binpack4-4
for mode in default primal; do
  extra=()
  if [[ $mode == primal ]]; then extra=(--primal-only); fi
  for set in dev status; do
    only=$DEV
    if [[ $set == status ]]; then only=$STATUS; fi
    python3 "$G/check/run_check.py" --tool "$TOOL" --dumps "$D" \
      --stats-dir "$R/results/stage1/refs/stage1c" --out "$OUT/d17/${mode}_$set" --set "$set" \
      --only "$only" --solutions-dir "$D/solutions" --solutions-dir "$D/solutions_long" \
      ${extra[@]+"${extra[@]}"} --lp-time-limit 0 --mip-time-limit 0 \
      --cost-variants 2 --push-points 4 --jobs 1 --threads 1 > "$OUT/d17/${mode}_$set.log" 2>&1
    echo "17 local dumps $mode $set: exit $?"
  done
done
for dump in "$SCRATCH"/csr_dumps_bench/*.csr; do
  name=$(basename "$dump" .csr)
  "$TOOL" "$dump" "$OUT/d240/$name.json" --lp-time-limit 0 --mip-time-limit 0 --threads 1 --cost-variants 2 \
    --push-points 0 > "$OUT/d240/$name.log" 2>&1
  echo $? > "$OUT/d240/$name.exit"
done
echo "240 local dumps: $(find "$OUT/d240" -name '*.json' | wc -l) results, exit codes: $(cat "$OUT"/d240/*.exit | sort | uniq -c | tr '\n' ' ')"
