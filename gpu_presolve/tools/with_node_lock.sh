#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Runs a command on a node while it holds the lock of the timing runs, the one that
# tools/stage1c_engine_runs.sh takes ($DEPS/results/stage1c/engine_runs/lock: a directory with
# the files owner and heartbeat). Timed runs of different works then never overlap, on one
# node or on two nodes that share the scratch.
#
#   with_node_lock.sh <name> <command> [arguments...]
#
# Waits until the lock is free (a lock whose heartbeat is older than 300 s is stale and is
# taken over), holds it with a heartbeat every 60 s, runs the command, releases the lock and
# returns the command's exit code. One line per event goes to
# $DEPS/results/stage1c/engine_runs.log with the tag [lock:<name>].
#
# Environment:
#   LOCK_WAIT_MINUTES  how long to wait for the lock (default 360); exit code 75 when it ends
#
# Builds do not need the lock; take it only around runs whose seconds are reported.

set -u -o pipefail

if (($# < 2)); then
  echo "usage: with_node_lock.sh <name> <command> [arguments...]" >&2
  exit 2
fi
NAME=$1
shift

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
LOCK=$DEPS/results/stage1c/engine_runs/lock
LOG=$DEPS/results/stage1c/engine_runs.log
WAIT=${LOCK_WAIT_MINUTES:-360}
ME="$(hostname) $$"

say() { echo "$(date +%F\ %T) $(hostname) [lock:$NAME] $*" >> "$LOG"; }

mkdir -p "$(dirname "$LOCK")"
start=$(date +%s)
waited=0
while ! mkdir "$LOCK" 2> /dev/null; do
  age=$(($(date +%s) - $(stat -c %Y "$LOCK/heartbeat" 2> /dev/null || echo 0)))
  if [ "$age" -ge 300 ]; then
    say "taking over a stale lock ($(cat "$LOCK/owner" 2> /dev/null), heartbeat ${age}s old)"
    break
  fi
  if [ "$waited" -eq 0 ]; then
    say "waiting for the lock ($(cat "$LOCK/owner" 2> /dev/null))"
    waited=1
  fi
  if (($(date +%s) - start > WAIT * 60)); then
    say "gave up after $WAIT minutes"
    exit 75
  fi
  sleep 30
done
echo "$ME" > "$LOCK/owner"
touch "$LOCK/heartbeat"
(while [ -d "$LOCK" ] && [ "$(cat "$LOCK/owner" 2> /dev/null)" = "$ME" ]; do
  touch "$LOCK/heartbeat"
  sleep 60
done) &
HEARTBEAT=$!
release() {
  kill "$HEARTBEAT" 2> /dev/null
  if [ "$(cat "$LOCK/owner" 2> /dev/null)" = "$ME" ]; then rm -rf "$LOCK"; fi
}
trap release EXIT

say "start: $*, load $(cut -d' ' -f1-3 /proc/loadavg)"
"$@"
code=$?
say "end, exit $code"
exit "$code"
