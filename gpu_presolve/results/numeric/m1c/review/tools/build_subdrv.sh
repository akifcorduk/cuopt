#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# build_subdrv.sh <tree (gpu_presolve dir)> <build dir of build_host_local.sh, e.g. .../release>
#                 <output binary> [base]
# Builds the review driver subdrv.cpp against the library of a build. With "base" the tree has
# no options_t::subtraction_shift (the engine before step M1c): the words factor and exact are
# not compiled.
set -euo pipefail
tree="$1"
build="$2"
out="$3"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
define=()
if [[ "${4:-}" == base ]]; then define=(-DSUBDRV_BASE=1); fi
c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include" ${define[@]+"${define[@]}"} \
  "$here/subdrv.cpp" "$build/libgprs_host.a" -o "$out"
