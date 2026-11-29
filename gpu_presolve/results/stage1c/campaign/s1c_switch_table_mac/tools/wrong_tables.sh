#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The tests of tests/test_oracle_switch_table.cpp against wrong tables: each change of
# tools/switch_values.hpp below breaks the rule of the table and must fail a test.
#
#   wrong_tables.sh <scratch dir> <release build dir of build_host_local.sh>
#
# Per change one line: the exit code of the tests switch_table_* and the tests that failed.

set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="$(cd "$here/../../../../.." && pwd)"
S="$1"
B="$2"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$W/include")

# run <name> <text of the header> <its replacement>
run() {
  local name="$1" old="$2" new="$3"
  local dir="$S/$name"
  rm -rf "$dir"
  mkdir -p "$dir/tests" "$dir/tools"
  ln -s "$W/check" "$dir/check"
  for f in "$W"/tests/*.hpp; do ln -s "$f" "$dir/tests/"; done
  cp "$W/tests/test_oracle_switch_table.cpp" "$dir/tests/"
  for f in "$W"/tools/*.hpp; do ln -s "$f" "$dir/tools/"; done
  rm "$dir/tools/switch_values.hpp"
  python3 "$here/replace_once.py" "$W/tools/switch_values.hpp" "$dir/tools/switch_values.hpp" \
    "$old" "$new" || return
  if ! c++ "${flags[@]}" -c "$dir/tests/test_oracle_switch_table.cpp" -o "$dir/test.o" \
    2> "$dir/compile.txt"; then
    echo "$name: does not compile: $(grep -m1 error "$dir/compile.txt" | cut -c1-160)"
    return
  fi
  c++ "${flags[@]}" "$dir/test.o" "$B/obj/tests_main.o" "$B/obj/tests_oracle.o" \
    "$B/libgprs_host.a" -o "$dir/tests_bin"
  "$dir/tests_bin" switch_table > "$dir/out.txt" 2>&1
  local code=$?
  echo "$name: exit $code, failed: $(grep -i '^fail' "$dir/out.txt" | awk '{print $2}' | tr '\n' ' ')"
}

run unchanged "drawn[rng.uniform(begin, end - 1)] = 1;" "drawn[rng.uniform(begin, end - 1)] = 1; "
# The draw of commit 20f600536 with a longer table: one value of the whole table.
run draw_reads_the_whole_length "drawn[rng.uniform(begin, end - 1)] = 1;" \
  "drawn[rng.uniform(0, switch_count - 1)] = 1;"
run entry_renamed '{"order_single_pass",' '{"order_one_pass",'
run entry_removed \
  '  {"singleton_cols_early", [](gprs::options_t& o) { o.singleton_cols_early = true; }},
' ''
run one_group 'constexpr int32_t switch_table_lengths[] = {17, switch_count};' \
  'constexpr int32_t switch_table_lengths[] = {switch_count};'
run value_is_the_default \
  '{"parallel_side_share_0", [](gprs::options_t& o) { o.parallel_side_share = 0.; }},' \
  '{"parallel_side_share_0", [](gprs::options_t& o) { o.parallel_side_share = 0.1; }},'
run later_values_drawn_backwards 'for (int32_t k = begin; k < length; ++k) {' \
  'for (int32_t k = length - 1; k >= begin; --k) {'
run later_group_on_every_seed '    begin = end;
  }' '    begin = end;
  }
  if (length > 17) { drawn[17 + (int32_t)(seed % (uint64_t)(length - 17))] = 1; }'
run value_out_of_range \
  '{"probing_slack_0", [](gprs::options_t& o) { o.probing_slack = 0.; }},' \
  '{"probing_slack_0", [](gprs::options_t& o) { o.forcing_rounding_units = 64.; }},'
run value_not_valid \
  '{"parallel_skew_units_0", [](gprs::options_t& o) { o.parallel_skew_units = 0.; }},' \
  '{"parallel_skew_units_0", [](gprs::options_t& o) { o.parallel_keep_larger = false; }},'
