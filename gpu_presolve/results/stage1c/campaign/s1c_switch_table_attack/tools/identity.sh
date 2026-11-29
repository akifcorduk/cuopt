#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The campaign tool of commit 20f600536 against the tool of the tree, output byte for byte.
#
#   identity.sh <build dir of the tree> <out dir> <first seed> <seeds per profile>
#
# <build dir>: a build of build_host_local.sh of the tree (release/ and assert/). The old tool
# is tools/gprs_fuzz.cpp of commit 20f600536, compiled here for each build and linked with the
# library of the tree (the engine sources of the two commits are equal, which the script
# tests). GPRS_FUZZ_SHOW=5 and GPRS_FUZZ_LIST=1 in every run. Three comparisons per build:
#   plain     without --switches: old against new, nine option sets
#   switches  old with --switches against new with --switches --table 17, the same sets
#   pin       old with --pin <name> against new with --pin <name> --table 17 (the line
#             "switches" of the new tool lists the values of the table that it is given),
#             every name of the old table, with --columns (which the old values act on)
# Prints one line per pair and the number of pairs that differ; exit code 1 when one differs.
# The assertion build runs a third of the seeds.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/../../../../.." && pwd)"
build="$1"
out="$2"
first="$3"
count="$4"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
mkdir -p "$out"
if [[ -n "$(git -C "$project" diff 20f600536 HEAD --stat -- src include)" ]]; then
  echo "identity.sh: the engine sources differ from commit 20f600536" >&2
  exit 1
fi
git -C "$project" show 20f600536:gpu_presolve/tools/gprs_fuzz.cpp > "$out/gprs_fuzz_old.cpp"
flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$project/include" "-I$project/tools")
if [[ "$(uname -m)" == "x86_64" ]]; then flags+=(-mfma); fi
c++ "${flags[@]}" "$out/gprs_fuzz_old.cpp" "$build/release/obj/tests_oracle.o" \
  "$build/release/libgprs_host.a" -o "$out/old_release"
c++ "${flags[@]}" -DGPRS_ASSERT=1 "$out/gprs_fuzz_old.cpp" "$build/assert/obj/tests_oracle.o" \
  "$build/assert/libgprs_host.a" -o "$out/old_assert"
sets=("" "--singletons" "--columns" "--probing" "--probing --columns" "--skew"
  "--skew-singletons" "--skew-kept --columns" "--probing-wide")
names="no_dual_integer_pivots primal_projections growth_ratio_continuous
  growth_ratio_integer_exempt zero_cost_one_sided zero_cost_whole_row order_largest_pivot
  order_zero_cost_first order_single_pass interval_start_upper interval_start_nearest_zero
  interval_start_middle interval_order_descending forcing_rounding_units_0
  side_guard_scale_0.01 side_guard_scale_8 singleton_cols_early"
differ=0
pairs=0
# pair <label> <old binary> <new binary> <seeds> "<old options>" "<new options>"
pair() {
  local label="$1" old="$2" new="$3" seeds="$4" old_options="$5" new_options="$6"
  # shellcheck disable=SC2086
  "$old" "$first" "$seeds" $old_options > "$out/old.txt" 2>&1
  # shellcheck disable=SC2086
  "$new" "$first" "$seeds" $new_options > "$out/new.txt" 2>&1
  pairs=$((pairs + 1))
  local verdict="equal"
  if ! cmp -s "$out/old.txt" "$out/new.txt"; then
    verdict="DIFFER"
    differ=$((differ + 1))
    cp "$out/old.txt" "$out/differ.$pairs.old.txt"
    cp "$out/new.txt" "$out/differ.$pairs.new.txt"
  fi
  echo "$verdict $label: $(grep -m1 '^models ' "$out/new.txt" | cut -d' ' -f1-2,7-8)," \
    "$(grep -c '^LIST ' "$out/new.txt") LIST lines, $(wc -c < "$out/new.txt" | tr -d ' ') bytes"
}
for b in release assert; do
  seeds="$count"
  [[ "$b" == assert ]] && seeds=$((count / 3))
  old="$out/old_$b"
  new="$build/$b/gprs_fuzz"
  for options in "${sets[@]}"; do
    pair "$b plain [$options]" "$old" "$new" "$seeds" "$options" "$options"
    pair "$b switches [$options]" "$old" "$new" "$seeds" "$options --switches" \
      "$options --switches --table 17"
  done
  for name in $names; do
    pair "$b pin $name" "$old" "$new" "$seeds" "--columns --pin $name" \
      "--columns --pin $name --table 17"
  done
done
echo "pairs $pairs, differ $differ"
rm -f "$out/old.txt" "$out/new.txt"
exit $((differ != 0))
