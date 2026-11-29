#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The final commit of gpu-m2/a on the node: the six parts of m2_build.sh, then node_checks.sh
# with its results in a directory of their own.
D=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$D/results/gpu_s1_m2/a
C=$1
git -C $D/src/v4 fetch -q origin "$C" || exit 1
git -C $D/src/v4 show "$C:gpu_presolve/tools/m2_build.sh" > $R/m2_build.sh || exit 1
bash $R/m2_build.sh a "$C" release assert device device_assert device_cccl3 flags_faults
echo "$(date -u +%FT%TZ) m2_build.sh: exit $?"
[[ -z "$(tr -d ' \n' < $R/m2_a.ended)" ]] || exit 1
A_OUT=$R/${C:0:9} bash $R/node_checks.sh
echo "$(date -u +%FT%TZ) node_checks.sh: exit $?"
