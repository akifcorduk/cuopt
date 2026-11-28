#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The trace builds of the three engines: head (6cfddea0e), start (ff6af6000), base (fa8430e24).
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
set -e
[[ -x "$S/trace/head/attack_trace" ]] || bash "$S/trace/mk.sh" "$S/export/gpu_presolve" "$S/trace/head" -DHAS_SKEW_OPTION -DHAS_UNEQUAL_OPTION
bash "$S/trace/mk.sh" "$S/src_fa84/gpu_presolve" "$S/trace/fa84"
bash "$S/trace/mk.sh" "$S/src_ff6a/gpu_presolve" "$S/trace/ff6a" -DHAS_UNEQUAL_OPTION
