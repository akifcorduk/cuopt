#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The timing run after M0 of the Stage 1 GPU plan (branch m0b/batch-time): the driver of the
# node runs.
#
#   M0B_NODE=<node> m0b_node.sh <stage>...        (inside the container; start it detached)
#
# Stages, each restartable (a stage that ended with exit code 0 leaves $OUT/done/<stage>; the
# runs inside a stage that are stored are skipped):
#   build      tools/m0b_build.sh: every engine side from the fork
#   check      the untimed pass: every engine side on the 240, the 31, the four status
#              instances and the nine, several processes at a time, no lock
#   asserts    the assertion build of the batch engine (GPRS_PROBE=239) on the 31, the status
#              instances and the nine, untimed, several processes at a time
#   time240    five alternating passes on the 240: P, O, B, T, H1, HA
#   time31     the same on the 31
#   time9      three alternating passes of the engine sides on the nine (P, O, B, T, B7, F232),
#              H1 and HA in the first; then stock HiGHS once on three instances
#   time9h2    H1 and HA on the nine a second time (the runs of pass 2 that time9 left out)
#   cap        tools/m0b_cap.py: the cap of explicit propagation steps (untimed parts, then timed)
#   captime    the timed part of the cap probe alone
#   wait_untimed  waits until the untimed runs (check, asserts, cap probe and sweep) have ended
# The timed stages run one process at a time under the node lock (tools/with_node_lock.sh of
# the synced project tree). M0B_UNTIL (UTC HH:MM): no timed run starts after it.
# Results: $DEPS/results/gpu_s1_m0b.

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=$DEPS/results/gpu_s1_m0b
mkdir -p "$OUT/done" "$OUT/logs"
export M0B_NODE=${M0B_NODE:-unknown}
until_flag=()
if [[ -n "${M0B_UNTIL:-}" ]]; then until_flag=(--until "$M0B_UNTIL"); fi

say() { echo "$(date -u +%FT%TZ) $*"; }

stage() {
  local name=$1 code
  shift
  if [[ -f "$OUT/done/$name" ]]; then
    say "stage $name: done before"
    return 0
  fi
  say "stage $name: start on $M0B_NODE ($(hostname)), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
  "$@"
  code=$?
  say "stage $name: exit code $code, load $(cut -d' ' -f1-3 /proc/loadavg)"
  if [[ $code == 0 ]]; then
    git -C "$TOOLS" rev-parse HEAD > "$OUT/done/$name"
  fi
  return "$code"
}

check_all() {
  local code=0
  python3 "$TOOLS/m0b_time.py" check --set bench240 --jobs 12 &
  python3 "$TOOLS/m0b_time.py" check --set dev31 --jobs 6 &
  python3 "$TOOLS/m0b_time.py" check --set status4 --jobs 4 &
  python3 "$TOOLS/m0b_time.py" check --set large9 --jobs 6 &
  for job in $(jobs -p); do wait "$job" || code=1; done
  return "$code"
}

asserts() {
  local code=0
  python3 "$TOOLS/m0b_time.py" check --set dev31 --sides BA --jobs 6 &
  python3 "$TOOLS/m0b_time.py" check --set status4 --sides BA --jobs 4 &
  python3 "$TOOLS/m0b_time.py" check --set large9 --sides BA --jobs 5 &
  for job in $(jobs -p); do wait "$job" || code=1; done
  return "$code"
}

failed=0
for name in "$@"; do
  case "$name" in
    build) stage build bash "$TOOLS/m0b_build.sh" ;;
    check) stage check check_all ;;
    asserts) stage asserts asserts ;;
    time240) stage time240 python3 "$TOOLS/m0b_time.py" drive --set bench240 ${until_flag[@]+"${until_flag[@]}"} ;;
    time31) stage time31 python3 "$TOOLS/m0b_time.py" drive --set dev31 ${until_flag[@]+"${until_flag[@]}"} ;;
    time9)
      stage time9 python3 "$TOOLS/m0b_time.py" drive --set large9 --highs-passes 1 \
        ${until_flag[@]+"${until_flag[@]}"}
      ;;
    time9h2) stage time9h2 python3 "$TOOLS/m0b_time.py" drive --set large9 ${until_flag[@]+"${until_flag[@]}"} ;;
    captime) stage captime python3 "$TOOLS/m0b_cap.py" time ${until_flag[@]+"${until_flag[@]}"} ;;
    wait_untimed)
      # The timed stages start when no untimed run of this work is left.
      while pgrep -f "m0b_cap.py|m0b_time.py check" > /dev/null; do sleep 5; done
      ;;
    cap) stage cap python3 "$TOOLS/m0b_cap.py" all ${until_flag[@]+"${until_flag[@]}"} ;;
    *)
      say "unknown stage $name"
      false
      ;;
  esac || failed=1
done
say "end, failed $failed"
exit "$failed"
