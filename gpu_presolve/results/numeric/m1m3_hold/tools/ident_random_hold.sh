#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ident_random_hold.sh <kind: today|asis|pin> <tree (gpu_presolve dir)>
#                      <export of the other engine (gpu_presolve dir)>
#                      <libgprs_host.a of the other engine> <libgprs_host.a of the tree>
#                      <out dir> [<first seed> [<seeds per profile>]]
# tools/run_ident.sh of the tree on random models, the library of another engine against the
# library of the tree, the 15 profiles plain and with --singletons, --columns and --probing,
# default options and primal-only mode: 4,000 seeds per profile are 480,000 models. Two
# processes. Prints the lines of run_ident.sh; exit code 1 when a line differs.
#   today  gate G1: the other engine is the base (2f83cdca4), the tree runs with --set
#          singleton_rounding=1 column_crossing=1 rest_error=1 offset_low=1. The band needs no
#          value: its default is today's position.
#   asis   the control of G1: the base against the tree as it is (the lines differ: the tool
#          sees the three switches of M1 in their new positions).
#   pin    the hold as a default only: the other engine is the merged engine of 15ae1c320, the
#          tree runs with --set implied_band=0 (rounding).
set -uo pipefail
kind="$1"; tree="$2"; other="$3"; lib_other="$4"; lib_new="$5"; out="$6"
first="${7:-9300000000}"; count="${8:-4000}"
case "$kind" in
  today) export IDENT_ARGS_B="--set singleton_rounding=1 --set column_crossing=1 --set rest_error=1 --set offset_low=1" ;;
  asis) export IDENT_ARGS_B="" ;;
  pin) export IDENT_ARGS_B="--set implied_band=0" ;;
  *) echo "ident_random_hold.sh: today, asis or pin, not $kind" >&2; exit 2 ;;
esac
modes=(default primal)
if [[ "$kind" == asis ]]; then modes=(default); fi
JOBS=2 bash "$tree/tools/run_ident.sh" "$out" "$other/include" "$lib_other" "$tree/include" "$lib_new" \
  random "$first" "$count" "${modes[@]}"
