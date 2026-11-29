#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The wrong engines of the band (check/make_mutants.py of the worktree: the ten of the
# implementer and the two of the review), each as a release library with the tests of the
# worktree, through results/numeric/m3/tools/run_mutants.sh; 3 compile jobs.
A="${ATTACK_DIR:?the scratch directory of the review}"
W="${GPRS_TREE:?the gpu_presolve directory of the branch}"
bash "$W/results/numeric/m3/tools/run_mutants.sh" "$W" "$A/mutants" 3 "$@" > "$A/mutants.$1.txt" 2>&1
cat "$A/mutants.$1.txt"
