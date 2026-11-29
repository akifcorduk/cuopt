#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build check of engine versions on a node: for each <tag>:<commit> the source tree as
# stage1c_engine_runs.sh makes it ($DEPS/src/<tag>, a worktree of the clone $DEPS/src/v4), the
# release build and the assertion build ($DEPS/build/<tag>/release and assert) and the unit
# tests of both. No instance run and no timing: it shows that a version compiles with the
# node's compiler and that its tests pass there before a chain is started for it.
#
# Start it detached inside the dev container (any directory):
#   setsid nohup bash node_build_check.sh <name> <tag>:<commit> [<tag>:<commit> ...] \
#     > /dev/null 2>&1 < /dev/null &
# <commit> is the full hash of a commit on the fork.
#
# Environment:
#   BUILD_JOBS  jobs of a build (default 16)
#
# Log: $DEPS/results/build_check/<name>.log. Its last line starts with ENDED and lists the
# failed steps (none: "ENDED failed: none").

set -u -o pipefail

NAME=${1:?usage: node_build_check.sh <name> <tag>:<commit> [...]}
shift
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
REPO=$DEPS/src/v4
OUT=$DEPS/results/build_check
JOBS=${BUILD_JOBS:-16}
mkdir -p "$OUT"
LOG=$OUT/$NAME.log

say() { echo "$(date '+%F %T') $*" >> "$LOG"; }

say "start, pid $$, host $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg)," \
  "$(c++ --version | head -1), $(cmake --version | head -1), jobs $JOBS"

failed=""
for pair in "$@"; do
  tag=${pair%%:*}
  commit=${pair##*:}
  src=$DEPS/src/$tag
  build=$DEPS/build/$tag
  mkdir -p "$build"
  if ! git -C "$REPO" fetch -q origin "$commit" >> "$LOG" 2>&1; then
    say "$tag: fetch of $commit failed"
    failed="$failed $tag:fetch"
    continue
  fi
  if [ ! -e "$src/.git" ]; then
    if ! git -C "$REPO" worktree add -q --detach "$src" "$commit" >> "$LOG" 2>&1; then
      say "$tag: no source tree"
      failed="$failed $tag:source"
      continue
    fi
  fi
  if [ "$(git -C "$src" rev-parse HEAD)" != "$commit" ]; then
    if ! git -C "$src" checkout -q --detach "$commit" >> "$LOG" 2>&1; then
      say "$tag: checkout of $commit failed"
      failed="$failed $tag:source"
      continue
    fi
  fi
  say "$tag: source $(git -C "$src" log -1 --format='%H %s')"
  for kind in release assert; do
    flags=()
    [ "$kind" = assert ] && flags=(-DGPRS_ASSERT=ON)
    start=$(date +%s)
    if ! cmake -S "$src/gpu_presolve" -B "$build/$kind" -G Ninja ${flags[@]+"${flags[@]}"} \
      > "$build/$kind.configure.log" 2>&1; then
      say "$tag $kind: configure failed"
      tail -20 "$build/$kind.configure.log" >> "$LOG"
      failed="$failed $tag:$kind:configure"
      continue
    fi
    if ! cmake --build "$build/$kind" -j "$JOBS" > "$build/$kind.build.log" 2>&1; then
      say "$tag $kind: build failed"
      grep -m 30 -B 2 -A 6 -E "error" "$build/$kind.build.log" >> "$LOG"
      failed="$failed $tag:$kind:build"
      continue
    fi
    "$build/$kind/gprs_tests" > "$build/$kind.tests.log" 2>&1
    code=$?
    say "$tag $kind: tests exit $code after $(($(date +%s) - start)) s:" \
      "$(tail -1 "$build/$kind.tests.log")"
    if [ $code -ne 0 ]; then
      grep -m 60 -E "FAIL|failed|Assertion|abort" "$build/$kind.tests.log" >> "$LOG"
      failed="$failed $tag:$kind:tests"
    fi
  done
done
say "ENDED failed:${failed:- none}"
