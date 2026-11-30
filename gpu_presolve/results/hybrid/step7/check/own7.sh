#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Own check of step 7 on a second node: recount, hash pass on the nine, two timed passes.
set -u -o pipefail
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
C=$DEPS/results/hybrid/step7_check
BASE=$DEPS/build/m2_hy56
NEW=$DEPS/build/m2_hy7
SRC=$DEPS/src/m2_hy7
FULL=--state-build,device,--start-filters,--device-rounds
OLD=$BASE/device/gprs_presolve_device
DEV=$NEW/device/gprs_presolve_device
CPU=$NEW/release/gprs_presolve
echo "$(date -u +%FT%TZ) OWN7_START on $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) gpu $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
lscpu | grep "Model name"; nproc; cat /sys/kernel/mm/transparent_hugepage/enabled
git -C $DEPS/src/v4 fetch -q origin 49f4f61d5133e70ec55c95cec456b5c22eff5edb; echo "fetch exit $?"
python3 $C/check7.py > $C/recount.txt 2>&1; echo "recount exit $?"
python3 $SRC/gpu_presolve/tools/hybrid_step4_run.py --out $C/hash_ipp0050 --passes 1 --jobs 1 \
  --side "base_full=$OLD,$FULL,--no-malloc-huge-pages" --side "locked_full=$DEV,$FULL,--transfer,locked" nine=$DEPS/csr_dumps
python3 $DEPS/results/hybrid/step7/step7_equal.py $C/hash_ipp0050
echo "$(date -u +%FT%TZ) hash pass ended, load $(cut -d' ' -f1-3 /proc/loadavg)"
python3 $SRC/gpu_presolve/tools/hybrid_step4_run.py --out $C/time_ipp0050 --passes 2 --jobs 1 \
  --side "a=$CPU,--no-hash" --side "e0=$OLD,$FULL,--no-malloc-huge-pages,--no-hash" --side "e2=$DEV,$FULL,--transfer,locked,--no-hash" nine=$DEPS/csr_dumps
python3 $C/check7.py $C/time_ipp0050 2>&1 | tail -n 6
echo "$(date -u +%FT%TZ) OWN7_ENDED load $(cut -d' ' -f1-3 /proc/loadavg)"
