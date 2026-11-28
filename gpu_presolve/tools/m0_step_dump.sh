#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Step files of the batch prototype for one or more dumps (milestone M0 of the Stage 1 GPU
# plan; gprs/step_dump.hpp). Two runs per dump: the first writes the index of every step, the
# second the files of the steps that tools/step_select.py picks from it (the first step of the
# first call and the steps closest to 1e2 ... 1e6 listed rows, per family). Each step file is
# then replayed by gprs_step, which compares every array of the step bit for bit and times the
# host step.
#
#   m0_step_dump.sh <build dir with gprs_presolve and gprs_step> <out dir> <dump.csr>...
#
# Environment: MODE (GPRS_BATCH of the runs, default 7), REPS (timed runs of a replay, default
# 5), SELECT (a value for GPRS_STEP_SELECT instead of the pick), KEEP_REPLAY=1 keeps the step
# files that the replays write.
# Restartable: a dump whose <out dir>/<name>.done exists is skipped. Output per dump:
# <name>.steps.csv, <name>.<rows|prop>.c<call>.s<step>.step, <name>.replay.txt and
# <name>.digests.txt (gprs_step digest: one hash per step file over everything a comparison
# looks at; equal digests on two machines mean equal step files).

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$1"
out="$2"
shift 2
mode="${MODE:-7}"
reps="${REPS:-5}"
mkdir -p "$out"

for dump in "$@"; do
  name="$(basename "$dump" .csr)"
  if [[ -f "$out/$name.done" ]]; then
    echo "$name: done before"
    continue
  fi
  rm -f "$out/$name".*.step "$out/$name.steps.csv" "$out/$name.replay.txt" \
    "$out/$name.digests.txt"
  select="${SELECT:-}"
  if [[ -z "$select" ]]; then
    GPRS_BATCH="$mode" GPRS_STEP_DUMP="$out" GPRS_STEP_SELECT=none \
      "$build/gprs_presolve" "$dump" > /dev/null
    select="$(python3 "$here/step_select.py" "$out/$name.steps.csv")"
  fi
  GPRS_BATCH="$mode" GPRS_STEP_DUMP="$out" GPRS_STEP_SELECT="$select" \
    "$build/gprs_presolve" "$dump" > /dev/null
  failed=0
  mkdir -p "$out/replay"
  : > "$out/$name.digests.txt"
  for step in "$out/$name".*.step; do
    [[ -f "$step" ]] || continue
    "$build/gprs_step" replay "$step" --reps "$reps" --out "$out/replay" \
      >> "$out/$name.replay.txt" || failed=1
    "$build/gprs_step" digest "$step" >> "$out/$name.digests.txt" || failed=1
  done
  if [[ "${KEEP_REPLAY:-0}" != 1 ]]; then
    rm -f "$out/replay/$name".*
  fi
  if [[ "$failed" != 0 ]]; then
    echo "$name: a replay FAILED, see $out/$name.replay.txt"
    exit 1
  fi
  echo "$name: steps $select"
  touch "$out/$name.done"
done
