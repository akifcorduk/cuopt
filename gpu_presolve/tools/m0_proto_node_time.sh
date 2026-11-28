#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Milestone M0 of the Stage 1 GPU plan, task "prototype", on the GPU node: what the scratch code
# costs with its switches off. Times, on the 240 benchmark dumps, the engine of the project
# branch (the stored build s1c_m1sw), the release build of this branch with GPRS_BATCH unset,
# and that build with GPRS_BATCH=7, with tools/time_multi.py: five passes, one process at a
# time, the order of the binaries turning with every pass. No GPU is used.
#
#   m0_proto_node_time.sh       (inside the container; start it detached)
#
# The seconds are those of the machine the script runs on and of its load at that time. They
# are compared only with each other: never with stored seconds of another node, of the engine
# or of HiGHS. The result file names the host, its CPUs and the load after every pass.
#
# Uses the builds of tools/m0_proto_node.sh ($DEPS/build/m0_prototype/release, whose commit is
# in release.commit) and writes to that commit's result directory: time240.txt (the table of
# time_multi.py), time240_instances.txt (the minimum per instance) and both into small/.
# One hold of the node lock, about two minutes per pass. Restartable: skipped when
# time240.done exists. Environment: PASSES (default 5), TIME_DUMPS (default the 240).

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_prototype
BUILD=$DEPS/build/m0_prototype
BASE=$DEPS/build/s1c_m1sw/release/gprs_presolve
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  prototype)
passes="${PASSES:-5}"
dumps="${TIME_DUMPS:-$DEPS/csr_dumps_bench}"

say() { echo "$(date -u +%FT%TZ) $*"; }

commit="$(cat "$BUILD/release.commit")"
OUT=$DEPS/results/gpu_s1_m0/prototype/${commit:0:12}
mkdir -p "$OUT/small" "$OUT/bin"
say "start: build of $commit on $(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
if [[ -f "$OUT/time240.done" ]]; then
  say "time240: done before"
  exit 0
fi
printf '#!/bin/bash\nGPRS_BATCH=7 exec %s "$@"\n' "$BUILD/release/gprs_presolve" > "$OUT/bin/batch7"
chmod +x "$OUT/bin/batch7"
{
  echo "host $(hostname), $(nproc) CPUs, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "base: $BASE"
  echo "off: $BUILD/release/gprs_presolve of $commit, GPRS_BATCH unset"
  echo "batch7: the same binary with GPRS_BATCH=7"
  echo "$passes passes; started $(date -u +%FT%TZ), load $(cut -d' ' -f1-3 /proc/loadavg)"
} > "$OUT/time240.txt"
rm -f "$OUT/time240_instances.txt"
"${LOCK[@]}" python3 "$SRC/gpu_presolve/tools/time_multi.py" "$dumps" "$passes" \
  "$OUT/time240_instances.txt" "base=$BASE" "off=$BUILD/release/gprs_presolve" \
  "batch7=$OUT/bin/batch7" >> "$OUT/time240.txt" 2>&1
code=$?
echo "ended $(date -u +%FT%TZ), load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/time240.txt"
say "time240: exit code $code"
cat "$OUT/time240.txt"
if [[ $code == 0 ]]; then
  cp "$OUT/time240.txt" "$OUT/time240_instances.txt" "$OUT/small/"
  touch "$OUT/time240.done"
fi
say "end"
