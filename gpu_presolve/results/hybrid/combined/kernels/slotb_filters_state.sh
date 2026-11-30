#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Deck source run (slot b only): state build and start filters, host against device, on the nine.
# One pass, one process at a time. Reads only; writes JSON results under results/hybrid/deck_kernels.
set -u -o pipefail
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/deck_kernels
B=$DEPS/build/m2_hy56
SRC=$DEPS/src/m2_hy56
HOST=$B/release/gprs_presolve
DEV=$B/device/gprs_presolve_device
mkdir -p "$R"
echo "$(date -u +%FT%TZ) DECK_RUN_START on $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) gpu $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
lscpu | grep "Model name"
python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" --out "$R/run_b" --passes 1 --jobs 1 \
  --side "cpuf=$HOST,--start-filters,--no-hash" \
  --side "cpuf_huge=$HOST,--huge-pages,--start-filters,--no-hash" \
  --side "hybrid=$DEV,--state-build,device,--start-filters,--no-hash" \
  "nine=$DEPS/csr_dumps"
echo "$(date -u +%FT%TZ) run exit $?"
echo "$(date -u +%FT%TZ) DECK_RUN_ENDED load $(cut -d' ' -f1-3 /proc/loadavg)"
