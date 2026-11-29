#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A gate campaign of the Mac repeated on a node, seed for seed: gprs_fuzz of a built tag
# ($DEPS/build/<tag>/release, as node_build_check.sh or stage1c_engine_runs.sh leave it) on
# eleven flag sets with the same first seeds, the same seeds per profile and the same three
# processes per set as the Mac run, so that the seed ranges of the processes are the same.
# It answers one question: does the engine built with the node's compiler fail the oracle on
# the same seeds as the engine built on the Mac.
#
# Start it detached inside the dev container (any directory):
#   setsid nohup bash node_cross_check.sh <tag> <name> <seed base> <seeds per profile> \
#     <summary dir> [gprs_fuzz options for every set] > /dev/null 2>&1 < /dev/null &
# Set k (0 to 10) starts at <seed base> + k * 100000000. Nine sets run at once (27 processes),
# then the last two.
#
# Raw output: $DEPS/results/cross_check/<tag>/<name>/<set>/part.*.txt and <set>.txt.
# <summary dir> (in the synced tree) gets summary.txt (one line per set: models, oracle
# failures, structure failures) and <set>.failures.txt (the FAIL lines, sorted). The last
# line of summary.txt starts with ENDED.

set -u -o pipefail

TAG=${1:?usage: node_cross_check.sh <tag> <name> <seed base> <seeds per profile> <summary dir>}
NAME=${2:?}
BASE=${3:?}
COUNT=${4:?}
SUMMARY=${5:?}
shift 5

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
BIN=$DEPS/build/$TAG/release/gprs_fuzz
RUNNER=$DEPS/src/$TAG/gpu_presolve/tools/run_campaign.sh
OUT=$DEPS/results/cross_check/$TAG/$NAME
PROCS=3

if [ ! -x "$BIN" ] || [ ! -f "$RUNNER" ]; then
  echo "node_cross_check.sh: no build or source tree of tag $TAG" >&2
  exit 2
fi
mkdir -p "$OUT" "$SUMMARY"
rm -f "$SUMMARY/summary.txt"

names=(plain columns singletons probing_switches skew skew_singletons skew_kept probing_wide
  skew_columns skew_columns_singletons skew_kept_columns)
flags=("" "--columns" "--singletons" "--probing --switches" "--skew" "--skew-singletons"
  "--skew-kept" "--probing-wide" "--skew --columns" "--skew --columns --singletons"
  "--skew-kept --columns")

echo "$(date '+%F %T') $(hostname) start: tag $TAG commit $(git -C "$DEPS/src/$TAG" rev-parse HEAD)," \
  "seed base $BASE, seeds per profile $COUNT, $PROCS processes per set, options: $*," \
  "load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$SUMMARY/summary.txt"

run_set() {
  local k=$1
  shift
  local first=$((BASE + k * 100000000))
  # shellcheck disable=SC2086
  bash "$RUNNER" "$BIN" "$OUT/${names[$k]}" "$first" "$COUNT" "$PROCS" ${flags[$k]} "$@" \
    > "$OUT/${names[$k]}.txt" 2>&1
  echo $? > "$OUT/${names[$k]}.exit"
}

# The seven sets with failures on the Mac and two without first, then the last two.
wave1=(4 5 6 7 8 9 10 0 1)
wave2=(2 3)
for k in "${wave1[@]}"; do run_set "$k" "$@" & done
wait
for k in "${wave2[@]}"; do run_set "$k" "$@" & done
wait

for k in $(seq 0 10); do
  set=${names[$k]}
  grep -h "^FAIL " "$OUT/$set"/part.*.txt 2> /dev/null | sort > "$SUMMARY/$set.failures.txt"
  echo "$set first seed $((BASE + k * 100000000)) exit $(cat "$OUT/$set.exit" 2> /dev/null)" \
    "FAIL lines $(wc -l < "$SUMMARY/$set.failures.txt") |" \
    "$(grep -m 1 '^models ' "$OUT/$set.txt") |" \
    "$(grep -m 1 '^structure check' "$OUT/$set.txt" | cut -d, -f1 | cut -c1-90)" \
    >> "$SUMMARY/summary.txt"
done
echo "ENDED $(date '+%F %T')" >> "$SUMMARY/summary.txt"
