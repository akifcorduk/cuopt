#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ident_random.sh <tree (gpu_presolve dir)> <export of the base (gpu_presolve dir)>
#                 <libgprs_host.a of the base> <libgprs_host.a of the tree> <out dir>
#                 [<first seed> [<seeds per profile>]]
# Gate G1 on random models: tools/run_ident.sh of the tree, the library of the base (2f83cdca4)
# against the library of the merged engine with all five switches of the repair in the
# position of the engine before it (--set singleton_rounding=1 column_crossing=1 rest_error=1
# implied_band=1 offset_low=1), the 15 profiles plain and with --singletons, --columns and
# --probing, default options and primal-only mode: 4,000 seeds per profile are 480,000 models.
# Two processes. Prints the lines of run_ident.sh; exit code 1 when a line differs.
set -uo pipefail
tree="$1"; base="$2"; lib_base="$3"; lib_new="$4"; out="$5"
first="${6:-9300000000}"; count="${7:-4000}"
export IDENT_ARGS_B="--set singleton_rounding=1 --set column_crossing=1 --set rest_error=1 --set implied_band=1 --set offset_low=1"
JOBS=2 bash "$tree/tools/run_ident.sh" "$out" "$base/include" "$lib_base" "$tree/include" "$lib_new" \
  random "$first" "$count" default primal
