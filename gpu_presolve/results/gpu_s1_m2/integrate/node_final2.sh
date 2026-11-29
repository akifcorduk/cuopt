#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The last commit of code of gpu-m2/a on the node: the six parts of m2_build.sh; the review
# driver and one pass of the kernel dumps; the further checks of node_extra.sh; then the rest of
# node_checks.sh once more. Results in a directory named by the commit.
#   node_final2.sh <commit>
D=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$D/results/gpu_s1_m2/a
C=$1
say() { echo "$(date -u +%FT%TZ) $*"; }
git -C $D/src/v4 fetch -q origin "$C" || exit 1
git -C $D/src/v4 show "$C:gpu_presolve/tools/m2_build.sh" > $R/m2_build.sh || exit 1
bash $R/m2_build.sh a "$C" release assert device device_assert device_cccl3 flags_faults
say "m2_build.sh: exit $?"
[[ -z "$(tr -d ' \n' < $R/m2_a.ended)" ]] || exit 1
export A_OUT=$R/${C:0:9}
bash $R/node_checks.sh attack dumps_run1 memory bench tools
say "node_checks.sh, first part: exit $?"
bash $R/node_extra.sh "$A_OUT" big baseh dryrun hashes asan
say "node_extra.sh: exit $?"
bash $R/node_checks.sh dumps_run2 dumps_run3 dumps_assert ident dumps_cccl3
say "node_checks.sh, second part: exit $?"
