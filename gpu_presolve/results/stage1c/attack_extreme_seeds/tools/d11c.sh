#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The state without the subtraction limit: commit d11c511b2 (3b535f870 and the oracle), from a
# git archive export: both builds and all tests, the 22 seeds in both builds, the models of the
# two limits, and the identity with 6cfddea0e on the 257 dumps (default options).
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
cd "$S/src_d11c/gpu_presolve" || exit 1
GPRS_BUILD_DIR="$S/build_d11c" JOBS="${JOBS:-2}" ./build_host_local.sh > "$S/build_d11c.log" 2>&1
echo "exit $?" >> "$S/build_d11c.log"
bash "$S/seeds22.sh" "$S/build_d11c" > "$S/seeds22_d11c.txt" 2>&1
: > "$S/ident/d11c.default.txt"
for f in "$S"/../csr_dumps_bench/*.csr \
  /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps/*.csr; do
  echo "== $f" >> "$S/ident/d11c.default.txt"
  "$S/build_d11c/release/gprs_presolve" "$f" >> "$S/ident/d11c.default.txt" 2>&1
done
echo "d11c done $(date +%H:%M:%S)" >> "$S/post.log"
