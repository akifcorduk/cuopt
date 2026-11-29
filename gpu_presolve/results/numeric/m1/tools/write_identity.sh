#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# write_identity.sh <tree (gpu_presolve dir)> <out dir of identity_m1.sh> [<the same of a build
#                   without the floor of the rest sum>]
# Writes results/numeric/m1/gates/identity_240_and_17.txt from the runs of identity_m1.sh and,
# with the third argument, rest_sum_floor.txt.
set -uo pipefail
tree="$1"; runs="$2"; without="${3:-}"
here="$tree/results/numeric/m1"
gates="$here/gates"
mkdir -p "$gates"
{
  echo "Gates G1 and G2 of milestone M1 on the dump files: results/numeric/m1/tools/identity_m1.sh,"
  echo "then identity_summary.py. Release build, at most 3 processes."
  echo "base  = the engine of the commit that the milestone starts from (2f83cdca4)"
  echo "today = the branch with --singleton-rounding column --column-crossing column-tolerance"
  echo "        --rest-error with-own-term, the three switches in the position of the base"
  echo "new   = the branch as it is"
  echo "tools/run_engine.py --set all --reps 1 --jobs 3 on the 240 benchmark dumps"
  echo "(testbed/benchmark240.json) and the 17 local dumps, default options and --primal-only."
  echo
  python3 "$here/tools/identity_summary.py" "$runs"
  echo
  echo "tools/compare_runs.py: status, sizes, hash, offset pair, rounds, rebuilds, fixed point,"
  echo "findings, column statistics, calls, work, records and removals of every family."
  grep -v "^base_\|^today_\|^new_" "$runs/log.txt"
} > "$gates/identity_240_and_17.txt"
if [[ -n "$without" ]]; then
  {
    echo "The rest sum of rest_error = rest_only (F12 of the design) and its floor on the error"
    echo "bound. As the design writes the rule, the rest is summed by itself when the own term is"
    echo "the largest of the activity and the error bound is above the rounding of the candidate."
    echo "A candidate of exactly 0 has the rounding 0, so every such candidate in a row whose"
    echo "largest term is that of the column asks for a sum of the row. The branch adds: only an"
    echo "error bound above tol.zero * tol.feasibility counts (the size from which the row rules"
    echo "sum an activity again, refresh_activity)."
    echo "results/numeric/m1/tools/work_compare.py on the runs of identity_m1.sh, release build,"
    echo "the new position against the base. The work of a rest sum is the used slots of its row."
    echo
    echo "Without the floor (a build of the branch before it):"
    python3 "$here/tools/work_compare.py" "$without"
    echo
    echo "With the floor (the branch):"
    python3 "$here/tools/work_compare.py" "$runs"
  } > "$gates/rest_sum_floor.txt"
fi
