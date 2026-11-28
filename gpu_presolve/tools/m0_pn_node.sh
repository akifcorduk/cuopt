#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Milestone M0 of the Stage 1 GPU plan, task "prototype-node": the driver of the node runs.
#
#   m0_pn_node.sh <stage>...        (inside the container; start it detached)
#
# Stages, each restartable (a stage that ended with exit code 0 leaves $OUT/done/<stage> and is
# skipped at the next start; inside a stage every run that is stored is skipped):
#   build     tools/m0_pn_build.sh: release, assertion and trace builds with their tests
#   split     a copy of the release gprs_presolve of the task "prototype" (build/m0_prototype,
#             commit in bin/gprs_presolve_split.commit), the sides s0 and s7 of the timing
#   time240   tools/m0_pn_time.py on the 240 benchmark dumps: five alternating passes of the
#             engine sides, HiGHS in the first three
#   time31    the same on the 31 testbed instances below 1e7 nonzeros, and one pass of the
#             engine sides on the four status instances
#   retry240  the runs of time240 that ended with an error, once more (stock HiGHS could not
#             read square47.mps inside its limit of 10 s)
#   time240x  five alternating passes on the 240 that take the batch position apart: base,
#             GPRS_BATCH=4 (ascending lists alone), 3 (batch rounds without them) and 7
#   time9     two alternating passes of the engine sides on the nine instances above 1e7
#   highs9    HiGHS on the nine, once (Stage 1 reference, then stock with a limit of 60 s)
#   wait_time9  waits until the stage time9 of another driver has ended (two drivers that take
#             the lock in turn make each other wait)
#   undo      tools/m0_pn_undo.py: seconds of crush and postsolve on the 240, the 31 and the nine
#   trace     tools/m0_pn_trace.sh: the instrumented engine on the 31 and the nine
#   steps     tools/m0_pn_steps.sh: the step index of the batch run on the 240, the 31 and the nine
#   strength  tools/m0_pn_strength.sh: the strength notes of the instances whose hash differs
#   asserts   tools/m0_pn_asserts.sh: the assertion build with the switch off on the 240, the 31
#             and the four status instances
#   strength_light, asserts_light  the strength notes of the 31 and the 240, and the assertion
#             runs of the 240, the 31 and the status instances, without the lock at the lowest
#             priority (nothing in them is timed; asserts_light leaves the marker of asserts)
#   asserts9  the same on the nine, without the lock at the lowest priority
# Everything that is timed, builds or runs longer than a few seconds goes through the node
# lock (tools/with_node_lock.sh of the synced project tree), one short hold at a time with 20 s
# between two holds. No GPU is used.
# Source tree: $DEPS/src/m0_prototype-node. Results: $DEPS/results/gpu_s1_m0/prototype-node.

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_prototype-node
TOOLS=$SRC/gpu_presolve/tools
OUT=$DEPS/results/gpu_s1_m0/prototype-node
mkdir -p "$OUT/done" "$OUT/bin" "$OUT/logs"

say() { echo "$(date -u +%FT%TZ) $*"; }

stage() {
  local name=$1 code
  shift
  if [[ -f "$OUT/done/$name" ]]; then
    say "stage $name: done before"
    return 0
  fi
  say "stage $name: start on $(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
  "$@"
  code=$?
  say "stage $name: exit code $code, load $(cut -d' ' -f1-3 /proc/loadavg)"
  if [[ $code == 0 ]]; then
    git -C "$SRC" rev-parse HEAD > "$OUT/done/$name"
  fi
  return "$code"
}

split() {
  local from=$DEPS/build/m0_prototype/release to=$OUT/bin/gprs_presolve_split before after
  before="$(cat "$from.commit")"
  cp "$from/gprs_presolve" "$to.tmp" || return 1
  after="$(cat "$from.commit")"
  if [[ "$before" != "$after" ]]; then
    say "split: the build changed during the copy"
    return 1
  fi
  mv "$to.tmp" "$to"
  echo "$before" > "$to.commit"
  sha256sum "$to" | cut -d' ' -f1 >> "$to.commit"
  say "split: $(tr '\n' ' ' < "$to.commit")"
}

failed=0
for name in "$@"; do
  case "$name" in
    build) stage build bash "$TOOLS/m0_pn_build.sh" ;;
    split) stage split split ;;
    time240) stage time240 python3 "$TOOLS/m0_pn_time.py" drive --set bench240 ;;
    time31)
      stage time31 python3 "$TOOLS/m0_pn_time.py" drive --set dev31 &&
        stage time_status4 python3 "$TOOLS/m0_pn_time.py" drive --set status4
      ;;
    retry240) stage retry240 python3 "$TOOLS/m0_pn_time.py" drive --set bench240 --retry-errors ;;
    time240x) stage time240x python3 "$TOOLS/m0_pn_time.py" drive --set bench240x ;;
    time9) stage time9 python3 "$TOOLS/m0_pn_time.py" drive --set large9 --no-highs ;;
    highs9) stage highs9 python3 "$TOOLS/m0_pn_time.py" drive --set large9 ;;
    wait_time9)
      # A second driver that is to follow the first one: waits for the stage time9.
      until [[ -f "$OUT/done/time9" ]]; do sleep 30; done
      ;;
    undo) stage undo python3 "$TOOLS/m0_pn_undo.py" drive ;;
    trace) stage trace bash "$TOOLS/m0_pn_trace.sh" ;;
    steps) stage steps bash "$TOOLS/m0_pn_steps.sh" ;;
    strength) stage strength bash "$TOOLS/m0_pn_strength.sh" ;;
    strength_light) stage strength_light bash "$TOOLS/m0_pn_strength.sh" light ;;
    asserts_light) stage asserts bash "$TOOLS/m0_pn_asserts.sh" light ;;
    asserts) stage asserts bash "$TOOLS/m0_pn_asserts.sh" ;;
    asserts9) stage asserts9 bash "$TOOLS/m0_pn_asserts.sh" nine ;;
    *)
      say "unknown stage $name"
      false
      ;;
  esac || failed=1
done
say "end, failed $failed"
exit "$failed"
