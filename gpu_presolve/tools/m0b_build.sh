#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The timing run after M0 of the Stage 1 GPU plan (branch m0b/batch-time): builds every engine
# side on the node, from the fork, with the CMake project of each commit (release: -O2
# -ffp-contract=off -mfma, C++17, no extensions; the assertion build adds -DGPRS_ASSERT=1).
#
#   m0b_build.sh [name ...]         (inside the container; default: every name)
#
#   name    commit                                     what it is
#   P       aa757b81f2c1a05e6bd080a2a7206d25fc6448b3   the engine M0 measured (tag s1c_m1sw)
#   probe   6c685e571e5151b9d5e464062439322810bb53c0   the family-probe build (sides O and B)
#   T       1913c9b88a9061802893a6fb0751915f25757fa3   today's engine (tag s1c_m2c)
#   proto   aec7746f6afc4ae196028d836dfd232d6683d325   the batch prototype (side B7)
#   cap     the commit of the tree this script is in   the family-probe build with the switch
#                                                      GPRS_STEP_CAP, and gprs_strength
# Source trees: $DEPS/src/m0b_<name>, detached worktrees of the clone $DEPS/src/v4 (the tree
# of cap is the one this script runs from and is not touched). Builds:
# $DEPS/build/m0b_<name>/<release|assert>, target gprs_presolve only (the tests are not built
# and not run: the check pass compares every side with the stored results instead).
# <kind>.commit holds the commit, <kind>.flags the compile line of src/presolve.cpp,
# <kind>.sha256 the checksum of the binary.
# Environment: BUILD_JOBS (default 44).

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
REPO=$DEPS/src/v4
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
JOBS=${BUILD_JOBS:-44}

declare -A COMMIT=(
  [P]=aa757b81f2c1a05e6bd080a2a7206d25fc6448b3
  [probe]=6c685e571e5151b9d5e464062439322810bb53c0
  [T]=1913c9b88a9061802893a6fb0751915f25757fa3
  [proto]=aec7746f6afc4ae196028d836dfd232d6683d325
)
declare -A KINDS=([P]="release" [probe]="release assert" [T]="release" [proto]="release"
  [cap]="release")
declare -A TARGETS=([cap]="gprs_presolve gprs_strength")

say() { echo "$(date -u +%FT%TZ) $*"; }

names=("$@")
if ((${#names[@]} == 0)); then names=(P probe T proto cap); fi
say "start on $(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg), $JOBS jobs, $(g++ --version | head -1)"
failed=0
for name in "${names[@]}"; do
  if [[ "$name" == cap ]]; then
    src=$HERE
    commit=$(git -C "$src" rev-parse HEAD)
  else
    src=$DEPS/src/m0b_$name
    commit=${COMMIT[$name]:-}
    if [[ -z "$commit" ]]; then
      say "$name: unknown name"
      failed=1
      continue
    fi
    if ! git -C "$REPO" cat-file -e "$commit^{commit}" 2> /dev/null; then
      git -C "$REPO" fetch -q origin "$commit" || {
        say "$name: fetch of $commit failed"
        failed=1
        continue
      }
    fi
    if [[ ! -e "$src/.git" ]]; then
      git -C "$REPO" worktree add -q --detach "$src" "$commit" || {
        say "$name: worktree failed"
        failed=1
        continue
      }
    fi
    if [[ "$(git -C "$src" rev-parse HEAD)" != "$commit" ]]; then
      git -C "$src" checkout -q --detach "$commit" || {
        failed=1
        continue
      }
    fi
    if [[ -n "$(git -C "$src" status --porcelain --untracked-files=no)" ]]; then
      say "$name: the source tree $src has changes"
      failed=1
      continue
    fi
  fi
  build=$DEPS/build/m0b_$name
  mkdir -p "$build"
  for kind in ${KINDS[$name]}; do
    if [[ "$(cat "$build/$kind.commit" 2> /dev/null)" == "$commit" && -x "$build/$kind/gprs_presolve" ]]; then
      say "$name $kind: built before at $commit"
      continue
    fi
    flags=()
    [[ "$kind" == assert ]] && flags=(-DGPRS_ASSERT=ON)
    begin=$(date +%s)
    # shellcheck disable=SC2086
    if ! (cmake -S "$src/gpu_presolve" -B "$build/$kind" -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
      ${flags[@]+"${flags[@]}"} > "$build/$kind.configure.log" 2>&1 &&
      cmake --build "$build/$kind" -j "$JOBS" --target ${TARGETS[$name]:-gprs_presolve} \
        > "$build/$kind.build.log" 2>&1); then
      say "$name $kind: build FAILED, see $build/$kind.build.log"
      grep -m5 -B2 -A6 "error" "$build/$kind.build.log"
      failed=1
      continue
    fi
    echo "$commit" > "$build/$kind.commit"
    python3 - "$build/$kind/compile_commands.json" > "$build/$kind.flags" << 'EOF'
import json
import sys

for entry in json.load(open(sys.argv[1])):
    if entry["file"].endswith("src/presolve.cpp"):
        print(entry["command"])
EOF
    sha256sum "$build/$kind/gprs_presolve" | cut -d' ' -f1 > "$build/$kind.sha256"
    say "$name $kind: built $commit in $(($(date +%s) - begin)) s, binary $(cut -c1-12 "$build/$kind.sha256")"
  done
done
say "end, failed $failed, load $(cut -d' ' -f1-3 /proc/loadavg)"
exit "$failed"
