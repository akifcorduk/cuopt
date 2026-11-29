#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Builds one commit of the fork on the node for milestone M2 of the Stage 1 GPU plan (the device
# state build): the host project, the device project against the host library of the same
# commit, and their tests. Neither the synced tree nor the build of another name is touched.
#
#   m2_build.sh <name> <commit> [<part> ...]        (inside the dev container)
#
# <commit> is the full hash of a commit on the fork. With <tag> = m2_<name> (a name that is "m2"
# or starts with "m2_" is its own tag):
#   $DEPS/src/<tag>             the source tree at <commit>: a detached worktree of the clone
#                               $DEPS/src/v4, which fetches the commit from the fork
#   $DEPS/build/<tag>/<part>    one build directory per part, with <part>.configure.log,
#                               <part>.build.log and <part>.tests.log beside it
#   $OUT/<tag>.txt              per part: the commit, the seconds, the test summary, the
#                               checksum of every library and tool, and for a device part the
#                               compile line of every source (from compile_commands.json)
#   $OUT/<tag>.ended            the failed parts when the script has ended (empty: none)
# OUT is $DEPS/results/gpu_s1_m2/<name> unless M2_OUT is set.
#
# Parts, in the order in which they are built:
#   release         host project (libgprs_host.a, gprs_tests, the tools); gprs_tests is run
#   assert          the same with -DGPRS_ASSERT=ON
#   device          device project against release/libgprs_host.a with the CCCL of the CUDA
#                   toolkit; every target; CTest
#   device_assert   device project with -DGPRS_ASSERT=ON against assert/libgprs_host.a; CTest
#   device_cccl3    as device with the CCCL of RAPIDS (-DCCCL_DIR); CTest
#   flags_faults    the proof of the flags check on wrong builds: the device project is
#                   configured (not built) once per planted fault of GPRS_FLAGS_FAULT, and the
#                   CTest flags_check of that directory must fail with the finding of the fault
# A device part needs the host part of its library, from this run or an earlier one.
# Default parts by name:
#   base     release assert, targets gprs_presolve gprs_ident gprs_tests (the base engine B)
#   baseh    release, target gprs_presolve, with the patch tools/m2_base_flags.patch of the
#            source tree $DEPS/src/m2 applied (B with the flag --phase-hashes)
#   pre15    release, target gprs_presolve (the commit before T15)
#   m2       release assert device device_assert device_cccl3 flags_faults (the M2 commit)
#   other    release assert device device_assert
#
# A part that was built and tested before from the same commit and patch, with the same targets
# (a host part) or the same arguments of ctest (a device part), is skipped; any other build
# directory of the part is removed first, so every build starts from a clean directory. Builds take no node lock. The script does not depend on where it lies, so a commit
# can be built with its own copy:
#   git -C $DEPS/src/v4 fetch -q origin <commit> &&
#     git -C $DEPS/src/v4 show <commit>:gpu_presolve/tools/m2_build.sh | bash -s -- <name> <commit>
#
# Environment:
#   M2_JOBS        parallel compile jobs (default 12)
#   M2_PARTS       the parts, when none is given as an argument
#   M2_TARGETS     targets of the host parts (default by name; empty: all)
#   M2_PATCH       a patch that is applied to the source tree, which is then this script's alone
#                  and is reset to the commit at every start
#   M2_CTEST_ARGS  more arguments of ctest; "-LE device_alone" leaves out the two tests that
#                  need the GPU for themselves (state_build_test --memory holds its memory)
#   M2_FORCE       1: build also what was built before
#   M2_OUT         the result directory
#   M2_DEPS        the scratch (default /home/scratch.acoerduek_sw/gpu_presolve_deps)

set -u -o pipefail

usage() {
  echo "usage: m2_build.sh <name> <commit> [<part> ...]" >&2
  exit 2
}

NAME=${1:-}
COMMIT=${2:-}
[[ "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || usage
if ! [[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  echo "m2_build.sh: <commit> must be a full hash" >&2
  usage
fi
shift 2

DEPS=${M2_DEPS:-/home/scratch.acoerduek_sw/gpu_presolve_deps}
REPO=$DEPS/src/v4
if [[ "$NAME" == m2 || "$NAME" == m2_* ]]; then TAG=$NAME; else TAG=m2_$NAME; fi
SRC=$DEPS/src/$TAG
BUILD=$DEPS/build/$TAG
OUT=${M2_OUT:-$DEPS/results/gpu_s1_m2/${TAG#m2_}}
REPORT=$OUT/$TAG.txt
JOBS=${M2_JOBS:-12}
FORCE=${M2_FORCE:-0}

default_targets=""
default_patch=""
case "${TAG#m2_}" in
  base)
    default_parts="release assert"
    default_targets="gprs_presolve gprs_ident gprs_tests"
    ;;
  baseh)
    default_parts="release"
    default_targets="gprs_presolve"
    default_patch=$DEPS/src/m2/gpu_presolve/tools/m2_base_flags.patch
    ;;
  pre15)
    default_parts="release"
    default_targets="gprs_presolve"
    ;;
  m2) default_parts="release assert device device_assert device_cccl3 flags_faults" ;;
  *) default_parts="release assert device device_assert" ;;
esac
if (($# > 0)); then
  PARTS=("$@")
else
  read -r -a PARTS <<< "${M2_PARTS:-$default_parts}"
fi
for part in "${PARTS[@]}"; do
  case "$part" in
    release | assert | device | device_assert | device_cccl3 | flags_faults) ;;
    *)
      echo "m2_build.sh: unknown part $part" >&2
      usage
      ;;
  esac
done
read -r -a TARGETS <<< "${M2_TARGETS-$default_targets}"
PATCH=${M2_PATCH-$default_patch}
read -r -a CTEST_ARGS <<< "${M2_CTEST_ARGS:-}"

# The wrong builds of the part flags_faults: "<fault>:<target>" of GPRS_FLAGS_FAULT, each with
# the finding that flags_check.py must print for it.
FLAGS_FAULTS=(no_fmad:gprs_device no_fp_contract:gprs_device no_fp_contract:fold_test
  no_mfma:state_build_bench fast_math:gprs_device fast_math:singletons_test)
FLAGS_FINDINGS=("fold.cu: lacks --fmad=false" "fold.cu: lacks -Xcompiler=-ffp-contract=off"
  "fold_test.cpp: lacks -ffp-contract=off" "state_build_bench.cpp: lacks -mfma"
  "fold.cu: has --use_fast_math" "singletons_test.cpp: has -ffast-math")

say() { echo "$(date -u +%FT%TZ) $*"; }

# step <part> <step> <command>...: the output goes to $BUILD/<part>.<step>.log; the seconds go
# to STEP_SECONDS; on failure the end of the log is shown.
step() {
  local part=$1 name=$2 begin code
  shift 2
  begin=$(date +%s)
  "$@" > "$BUILD/$part.$name.log" 2>&1
  code=$?
  STEP_SECONDS=$(($(date +%s) - begin))
  if ((code != 0)); then
    say "$TAG $part: $name FAILED (exit $code), the end of $BUILD/$part.$name.log:"
    tail -25 "$BUILD/$part.$name.log"
  fi
  return "$code"
}

source_tree() {
  if ! git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2> /dev/null; then
    git -C "$REPO" fetch -q origin "$COMMIT" || {
      say "$TAG: the fetch of $COMMIT from the fork failed"
      return 1
    }
  fi
  if [[ ! -e "$SRC/.git" ]]; then
    git -C "$REPO" worktree add -q --detach "$SRC" "$COMMIT" || return 1
  fi
  if [[ -n "$PATCH" ]]; then
    git -C "$SRC" reset -q --hard || return 1
  fi
  if [[ "$(git -C "$SRC" rev-parse HEAD)" != "$COMMIT" ]]; then
    git -C "$SRC" checkout -q --detach "$COMMIT" || return 1
  fi
  if [[ -n "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]]; then
    say "$TAG: the source tree $SRC has changes"
    return 1
  fi
  if [[ -n "$PATCH" ]]; then
    git -C "$SRC" apply "$PATCH" || {
      say "$TAG: the patch $PATCH does not apply"
      return 1
    }
  fi
}

# sums <part>: the checksum of every library and executable of the build directory.
sums() {
  local file
  for file in "$BUILD/$1"/*; do
    if [[ -f "$file" && (-x "$file" || "$file" == *.a) ]]; then
      echo "  sha256 $(sha256sum "$file" | cut -d' ' -f1) $(basename "$file")"
    fi
  done
}

compile_lines() {
  python3 - "$1" << 'EOF'
import json
import sys

for entry in sorted(json.load(open(sys.argv[1])), key=lambda e: (e["file"], e.get("output", ""))):
    command = entry.get("command") or " ".join(entry["arguments"])
    print("  compile %s: %s" % (entry["file"], command))
EOF
}

# host_part <part>
host_part() {
  local part=$1 flags=() targets=() seconds
  [[ "$part" == assert ]] && flags=(-DGPRS_ASSERT=ON)
  ((${#TARGETS[@]} > 0)) && targets=(--target "${TARGETS[@]}")
  step "$part" configure cmake -S "$SRC/gpu_presolve" -B "$BUILD/$part" -G Ninja \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ${flags[@]+"${flags[@]}"} || return 1
  seconds="configure $STEP_SECONDS s"
  step "$part" build cmake --build "$BUILD/$part" -j "$JOBS" ${targets[@]+"${targets[@]}"} ||
    return 1
  seconds="$seconds, build $STEP_SECONDS s"
  TESTS="gprs_tests not built"
  if [[ -x "$BUILD/$part/gprs_tests" ]]; then
    step "$part" tests "$BUILD/$part/gprs_tests" || return 1
    seconds="$seconds, tests $STEP_SECONDS s"
    TESTS="gprs_tests: $(tail -1 "$BUILD/$part.tests.log")"
  fi
  SECONDS_LINE=$seconds
}

# device_part <part>
device_part() {
  local part=$1 library=$BUILD/release/libgprs_host.a flags=() seconds
  case "$part" in
    device_assert)
      library=$BUILD/assert/libgprs_host.a
      flags=(-DGPRS_ASSERT=ON)
      ;;
    device_cccl3) flags=("-DCCCL_DIR=$CCCL3_DIR") ;;
  esac
  if [[ ! -f "$library" ]]; then
    say "$TAG $part: no host library $library: build its host part first"
    return 1
  fi
  step "$part" configure cmake -S "$SRC/gpu_presolve/device" -B "$BUILD/$part" -G Ninja \
    "-DGPRS_HOST_LIBRARY=$library" ${flags[@]+"${flags[@]}"} || return 1
  seconds="configure $STEP_SECONDS s"
  step "$part" build cmake --build "$BUILD/$part" -j "$JOBS" || return 1
  seconds="$seconds, build $STEP_SECONDS s"
  step "$part" tests ctest --test-dir "$BUILD/$part" --output-on-failure \
    ${CTEST_ARGS[@]+"${CTEST_ARGS[@]}"} || return 1
  seconds="$seconds, tests $STEP_SECONDS s"
  TESTS="ctest ${CTEST_ARGS[*]-}: $(grep -E 'tests (passed|failed)' "$BUILD/$part.tests.log" | tail -1)"
  if grep -q 'Not Run\|Skipped' "$BUILD/$part.tests.log"; then
    TESTS="$TESTS; skipped: $(grep -E '\*\*\*(Skipped|Not Run)' "$BUILD/$part.tests.log" |
      sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: ([A-Za-z0-9_]+) .*/\1/' | tr '\n' ' ')"
  fi
  SECONDS_LINE=$seconds
}

# flags_faults_part: in the directory of every wrong build the CTest flags_check must fail and
# print the finding of the fault; the directory is removed again.
flags_faults_part() {
  local part=flags_faults fault finding dir code refused=0 begin k
  begin=$(date +%s)
  mkdir -p "$BUILD/$part"
  : > "$BUILD/$part.tests.log"
  for k in "${!FLAGS_FAULTS[@]}"; do
    fault=${FLAGS_FAULTS[$k]}
    finding=${FLAGS_FINDINGS[$k]}
    dir=$BUILD/$part/${fault/:/.}
    if ! cmake -S "$SRC/gpu_presolve/device" -B "$dir" -G Ninja \
      "-DGPRS_HOST_LIBRARY=$BUILD/release/libgprs_host.a" "-DGPRS_FLAGS_FAULT=$fault" \
      > "$BUILD/$part.configure.log" 2>&1; then
      say "$TAG $part: the configuration with $fault failed, see $BUILD/$part.configure.log"
      return 1
    fi
    ctest --test-dir "$dir" -R '^flags_check$' --output-on-failure > "$dir.check.log" 2>&1
    code=$?
    {
      echo "== $fault: ctest -R '^flags_check\$' exit $code, expected finding \"$finding\""
      grep -E '^FAIL |^flags_check: |Test +#|tests (passed|failed)' "$dir.check.log"
    } >> "$BUILD/$part.tests.log"
    if ((code != 0)) && grep -qF -- "$finding" "$dir.check.log"; then
      refused=$((refused + 1))
    else
      say "$TAG $part: flags_check did not refuse $fault with \"$finding\" (ctest exit $code)"
    fi
    rm -rf "$dir" "$dir.check.log"
  done
  SECONDS_LINE="$(($(date +%s) - begin)) s"
  TESTS="the CTest flags_check failed with the expected finding in $refused of ${#FLAGS_FAULTS[@]} wrong builds (${FLAGS_FAULTS[*]})"
  ((refused == ${#FLAGS_FAULTS[@]}))
}

mkdir -p "$BUILD" "$OUT"
rm -f "$OUT/$TAG.ended"
PREFIX=$(dirname "$(dirname "$(command -v nvcc)")")
CCCL3_DIR=${M2_CCCL3_DIR:-$PREFIX/lib/rapids/cmake/cccl}
say "start: $TAG at $COMMIT, parts ${PARTS[*]}, $JOBS jobs, on $(hostname) ($(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg))"
say "tools: $(nvcc --version | tail -2 | head -1), $(cmake --version | head -1), $(g++ --version | head -1), ninja $(ninja --version)"

if ! source_tree; then
  echo "source" > "$OUT/$TAG.ended"
  say "end: the source tree failed"
  exit 1
fi
BUILD_ID=$COMMIT
[[ -n "$PATCH" ]] && BUILD_ID="$COMMIT patch $(sha256sum "$PATCH" | cut -d' ' -f1)"
say "source: $SRC, $(git -C "$SRC" log -1 --format='%h %s')${PATCH:+, patch $PATCH}"

# part_id <part>: what a finished part is the build of: the commit, the patch, and what was
# asked of it (the targets of a host part, the arguments of ctest of a device part).
part_id() {
  case "$1" in
    release | assert) echo "$BUILD_ID, targets ${TARGETS[*]-}" ;;
    device*) echo "$BUILD_ID, ctest ${CTEST_ARGS[*]-}" ;;
    *) echo "$BUILD_ID" ;;
  esac
}

FAILED=""
for part in "${PARTS[@]}"; do
  if [[ "$FORCE" != 1 && "$(cat "$BUILD/$part.done" 2> /dev/null)" == "$(part_id "$part")" ]]; then
    say "$TAG $part: built and tested before from this commit"
    continue
  fi
  rm -rf "${BUILD:?}/$part" "$BUILD/$part.done"
  SECONDS_LINE=""
  TESTS=""
  code=0
  case "$part" in
    release | assert) host_part "$part" || code=1 ;;
    device | device_assert | device_cccl3) device_part "$part" || code=1 ;;
    flags_faults) flags_faults_part || code=1 ;;
  esac
  if ((code != 0)); then
    FAILED="$FAILED $part"
    say "$TAG $part: FAILED"
    continue
  fi
  part_id "$part" > "$BUILD/$part.done"
  {
    echo "== $TAG $part, $(date -u +%FT%TZ)"
    echo "  commit $(part_id "$part")"
    echo "  host $(hostname), GPU $(nvidia-smi --query-gpu=name,uuid --format=csv,noheader 2> /dev/null | head -1)"
    echo "  tools $(nvcc --version | tail -2 | head -1); $(cmake --version | head -1); $(g++ --version | head -1)"
    echo "  seconds $SECONDS_LINE"
    echo "  tests $TESTS"
    if [[ -f "$BUILD/$part/CMakeCache.txt" ]]; then
      grep -h '^gprs_device: \|^-- gprs_device: ' "$BUILD/$part.configure.log" | sed 's/^-- /  /'
      echo "  size $(du -sh "$BUILD/$part" | cut -f1)"
      sums "$part"
    fi
    case "$part" in
      device*) compile_lines "$BUILD/$part/compile_commands.json" ;;
      flags_faults) sed 's/^/  /' "$BUILD/$part.tests.log" ;;
    esac
  } >> "$REPORT"
  say "$TAG $part: $SECONDS_LINE; $TESTS"
done

echo "$FAILED" > "$OUT/$TAG.ended"
say "end: failed parts:${FAILED:- none}; report $REPORT"
[[ -z "$FAILED" ]]
