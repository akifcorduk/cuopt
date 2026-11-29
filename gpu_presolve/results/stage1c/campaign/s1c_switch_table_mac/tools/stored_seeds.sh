#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The failure lines of the stored node campaign results/stage1c/campaign/s1c_m1sw_sw1 (engine
# commit 5611b07df, table of 17 values) name what each seed drew. Per line: the seed run alone
# with the tool of commit 20f600536, with the new tool and --table 17, and with the new tool and
# its whole table.
#
#   stored_seeds.sh <old build dir> <new build dir> <out dir>
#
# The build dirs hold release/gprs_fuzz and assert/gprs_fuzz. Printed per line of the stored
# campaign: the values of the stored line, the values of the three runs (read from the line
# "switches" of a run of one model: a value with a count), whether the output of the new tool
# with --table 17 equals that of the old tool byte for byte, and the oracle failures of the
# three runs. Exit code 1 when a draw of the first 17 values or an output differs.

set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stored="$here/../../s1c_m1sw_sw1"
old="$1"
new="$2"
out="$3"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1

# The values of the line "switches" that a run of one model drew, separated by commas.
drawn() {
  grep "^switches " "$1" | awk '{
    names = "";
    for (i = 7; i + 3 <= NF; i += 4)
      if ($(i + 1) + $(i + 3) > 0) names = names (names == "" ? "" : ",") $i;
    print names }'
}
failures() { grep -m1 "^models " "$1" | awk '{print $8}'; }

bad=0
lines=0
for file in "$stored"/*.failures.txt; do
  run="$(basename "$file" .failures.txt)"
  build="${run%%_*}"
  kind="${run#*_}"
  flag=""
  [ "$kind" != plain ] && flag="--$kind"
  while read -r line; do
    profile="$(echo "$line" | awk '{print $3}')"
    seed="$(echo "$line" | awk '{print $5}')"
    was="$(echo "$line" | sed -n 's/^[^:]* switches \([^:]*\):.*/\1/p')"
    name="${run}_${profile}_$seed"
    # shellcheck disable=SC2086
    "$old/$build/gprs_fuzz" "$seed" 1 --profile "$profile" $flag --switches > "$out/$name.old.txt" 2>&1
    # shellcheck disable=SC2086
    "$new/$build/gprs_fuzz" "$seed" 1 --profile "$profile" $flag --switches --table 17 \
      > "$out/$name.table17.txt" 2>&1
    # shellcheck disable=SC2086
    "$new/$build/gprs_fuzz" "$seed" 1 --profile "$profile" $flag --switches > "$out/$name.whole.txt" 2>&1
    a="$(drawn "$out/$name.old.txt")"
    b="$(drawn "$out/$name.table17.txt")"
    c="$(drawn "$out/$name.whole.txt")"
    same=no
    cmp -s "$out/$name.old.txt" "$out/$name.table17.txt" && same=yes
    # The first 17 values of the whole draw: the names of the stored line, then later ones.
    first="${c:0:${#was}}"
    ok=yes
    if [ "$a" != "$was" ] || [ "$b" != "$was" ] || [ "$first" != "$was" ] || [ "$same" != yes ]; then
      ok=NO
      bad=$((bad + 1))
    fi
    lines=$((lines + 1))
    echo "$ok $run profile $profile seed $seed"
    echo "    stored line (5611b07df):  ${was:-(none)}"
    echo "    tool of 20f600536:        ${a:-(none)}"
    echo "    new tool, --table 17:     ${b:-(none)}   output equal to the old tool's: $same"
    echo "    new tool, whole table:    ${c:-(none)}"
    echo "    oracle failures today: old $(failures "$out/$name.old.txt"), --table 17" \
      "$(failures "$out/$name.table17.txt"), whole table $(failures "$out/$name.whole.txt")"
  done < <(grep "^FAIL " "$file")
done
echo "lines $lines, with a draw or an output that differs $bad"
exit $((bad != 0))
