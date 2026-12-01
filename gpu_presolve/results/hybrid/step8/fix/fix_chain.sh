#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The checks of the fix of the warm-up (commit C): the build with every device test, the
# lifetime of the block under slow helpers on the nine, then on all three sets four at a time,
# the stress of step 8 on the fixed build, and the seconds of the base, of step 8 before the
# fix and of the fixed build.
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
F=$DEPS/results/hybrid/fix
C=77e1f928287ab4681b463a7606855f35e2a1f65d
FULL=--state-build,device,--start-filters,--device-rounds
cd "$F" || exit 1
say() { echo "$(date -u +%FT%TZ) $*"; }
say "CHAIN_START on $(hostname), $(lscpu | grep 'Model name' | sed 's/  */ /g'), $(nproc) CPUs, $(nvidia-smi --query-gpu=name,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader), load $(cut -d' ' -f1-3 /proc/loadavg)"
git -C "$DEPS/src/v4" fetch -q origin $C
M2_OUT=$F M2_JOBS=24 bash m2_build.sh hy11 $C release device > build_hy11.log 2>&1
grep -a "^20" build_hy11.log | tail -3
if [ -n "$(tr -d ' \n' < "$F/m2_hy11.ended")" ]; then say "CHAIN_FAILED build"; exit 1; fi
say "MILESTONE build"
BUILD=m2_hy11 bash fix_slow.sh nine_hy11 20000 1 nine
say "MILESTONE slow_nine"
BUILD=m2_hy11 bash fix_slow.sh all_hy11 20000 4 nine dev bench
say "MILESTONE slow_all"
BUILD_FIX=m2_hy11 bash fix_stress.sh b 40 fix | grep -v "^ROUND"
say "MILESTONE stress"
T=$DEPS/build/m2_hy11
python3 "$DEPS/src/m2_hy11/gpu_presolve/tools/hybrid_step4_run.py" --out "$F/time_spr0420" --passes 3 --jobs 1 \
  --side "a=$T/release/gprs_presolve,--no-hash" \
  --side "e2=$DEPS/build/m2_hy7/device/gprs_presolve_device,$FULL,--no-hash" \
  --side "q=$DEPS/build/m2_hy8/device/gprs_presolve_device,$FULL,--no-hash" \
  --side "p0=$T/device/gprs_presolve_device,$FULL,--no-device-parallel-rows,--no-hash" \
  --side "p=$T/device/gprs_presolve_device,$FULL,--no-hash" \
  "nine=$DEPS/csr_dumps" "dev=$DEPS/csr_dumps_dev" "bench=$DEPS/csr_dumps_bench" > time_spr0420.log 2>&1
say "MILESTONE time, exit $?"
python3 "$DEPS/results/hybrid/step8/step8_table.py" "$F/time_spr0420" > "$F/tables_spr0420.txt" 2> "$F/tables_spr0420.err"
say "CHAIN_ENDED tables exit $?, scratch $(df -h --output=avail "$DEPS" | tail -1)"
