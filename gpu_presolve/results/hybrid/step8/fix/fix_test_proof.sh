#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The proof of the test of the warm-up's order: transfer_test passes on the commit with the
# test (m2_hy12) and fails on the same commit with the old order of warm_up() put back by
# old_order.patch (m2_hy12x), where the hook of the resource ends the units and counts them.
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
F=$DEPS/results/hybrid/fix
C=b29ffdb3a052ee9fc73a13898435fb5a62f47549
cd "$F" || exit 1
# Not beside the device tests of the chain, which need the GPU for themselves.
until grep -q "MILESTONE build\|CHAIN_FAILED" chain.log; do sleep 5; done
git -C "$DEPS/src/v4" fetch -q origin $C
M2_OUT=$F M2_JOBS=8 M2_CTEST_ARGS="-R transfer_test|flags_check" bash m2_build.sh hy12 $C release device > build_hy12.log 2>&1
grep -a "^20" build_hy12.log | tail -2
"$DEPS/build/m2_hy12/device/transfer_test" | tail -4
echo "transfer_test of m2_hy12: exit $?"
M2_OUT=$F M2_JOBS=8 M2_PATCH=$F/old_order.patch M2_CTEST_ARGS="-R flags_check" bash m2_build.sh hy12x $C release device > build_hy12x.log 2>&1
grep -a "^20" build_hy12x.log | tail -2
"$DEPS/build/m2_hy12x/device/transfer_test" > transfer_test_hy12x.txt 2>&1
echo "transfer_test of m2_hy12x (old order): exit $?"
tail -4 transfer_test_hy12x.txt
echo "PROOF_ENDED $(date -u +%FT%TZ)"
