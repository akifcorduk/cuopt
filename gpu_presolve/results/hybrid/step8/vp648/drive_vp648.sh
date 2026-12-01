#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Step 8 on viking-prod-648: device CTest, a quick pass on the nine, then the full steps.
set -u -o pipefail
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
TAG=vp648
SRC=$DEPS/src/m2_hy8
FULL=--state-build,device,--start-filters,--device-rounds
OLD=$DEPS/build/m2_hy7/device/gprs_presolve_device
DEV=$DEPS/build/m2_hy8/device/gprs_presolve_device
CPU=$DEPS/build/m2_hy8/release/gprs_presolve
say() { echo "$(date -u +%FT%TZ) $*"; }
say "DRIVE_START on $(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg), scratch $(df -h --output=avail "$DEPS" | tail -1)"
bash "$R/node_runs.sh" "$TAG" ctest
if [ ! -f "$R/$TAG.quick.done" ]; then
  say "quick: start, load $(cut -d' ' -f1-3 /proc/loadavg)"
  python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" --out "$R/quick_$TAG" --passes 1 --jobs 1 \
    --side "a=$CPU,--no-hash" --side "e2=$OLD,$FULL,--no-hash" \
    --side "p0=$DEV,$FULL,--no-device-parallel-rows,--no-hash" --side "p=$DEV,$FULL,--no-hash" \
    "nine=$DEPS/csr_dumps" &&
    python3 "$R/step8_table.py" "$R/quick_$TAG" > "$R/quick_$TAG.txt" &&
    python3 "$R/step8_before.py" "$R/quick_$TAG" e2 > "$R/quick_before_$TAG.txt" &&
    python3 "$R/step8_before.py" "$R/quick_$TAG" p > "$R/quick_after_$TAG.txt" &&
    touch "$R/$TAG.quick.done"
  say "quick: end, exit $?, load $(cut -d' ' -f1-3 /proc/loadavg)"
fi
say "QUICK_ENDED"
bash "$R/node_runs.sh" "$TAG" equal check time tables solver
say "DRIVE_ENDED"
