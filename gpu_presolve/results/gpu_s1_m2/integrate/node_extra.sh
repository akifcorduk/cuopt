#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Further checks of the merged M2 branch gpu-m2/a on the node, beyond what its task names:
#   big      fold_test --big (the fold above 2^31 nonzeros) in the release device build
#   baseh    the base engine's tool with tools/m2_base_flags.patch, built against the host
#            library of the base's sources ($DEPS/build/m2_build/release)
#   dryrun   tools/m2_dry_run.sh in mode host with the merged host tool
#   hashes   hash, build hash and phase hashes of the merged host tool (release, assertion)
#            against the patched base tool, with tools/m2_hashes.py: the 240 and the 35
#   asan     gprs_tests of the merged tree under the address sanitizer (GCC, assertions)
#   node_extra.sh <result dir> [step ...]
set -u -o pipefail
D=/home/scratch.acoerduek_sw/gpu_presolve_deps
B=$D/build/m2_a
S=$D/src/m2_a/gpu_presolve
R=$1
shift
mkdir -p "$R"
say() { echo "$(date -u +%FT%TZ) $*"; }

step() { # <name> <command...>
  local name=$1 code
  shift
  if [[ -e $R/$name.done ]]; then
    say "$name: done before"
    return 0
  fi
  say "$name: start"
  "$@" > "$R/$name.log" 2>&1
  code=$?
  say "$name: exit $code"
  ((code == 0)) && : > "$R/$name.done"
  return "$code"
}

big() {
  "$B/device/fold_test" --big
}

baseh() {
  local base=$D/src/m2_build/gpu_presolve
  rm -rf "$B/baseh"
  mkdir -p "$B/baseh/gpu_presolve/tools"
  cp "$base/tools/gprs_presolve.cpp" "$base"/tools/*.hpp "$B/baseh/gpu_presolve/tools/" ||
    return 1
  (cd "$B/baseh" && patch -p1 < "$S/tools/m2_base_flags.patch") || return 1
  g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -mfma "-I$base/include" \
    "$B/baseh/gpu_presolve/tools/gprs_presolve.cpp" "$D/build/m2_build/release/libgprs_host.a" \
    -o "$B/baseh/gprs_presolve" || return 1
  sha256sum "$B/baseh/gprs_presolve"
}

dryrun() {
  M2_BASE=$D/build/m2_build/release/gprs_presolve M2_BASEH=$B/baseh/gprs_presolve \
    M2_HOST=$B/release/gprs_presolve bash "$S/tools/m2_dry_run.sh" "$R/dry_run" host
  local code=$?
  rm -rf "$R/dry_run/handmade_dumps"
  return $code
}

hashes() {
  local code=0 side tool reps set
  run() { # <side> <tool> <reps> <set> <args...>
    local side=$1 tool=$2 reps=$3 name=$4
    shift 4
    mkdir -p "$R/hashes/$side"
    python3 "$S/tools/run_engine.py" --tool "$tool" --reps "$reps" --jobs 8 \
      --out "$R/hashes/$side/$name" --tool-arg=--phase-hashes "$@" \
      > "$R/hashes/$side.$name.log" 2>&1
    echo "$side $name: exit $?"
  }
  for side in baseh merged merged_assert; do
    case $side in
      baseh) tool=$B/baseh/gprs_presolve reps=1 ;;
      merged) tool=$B/release/gprs_presolve reps=2 ;;
      merged_assert) tool=$B/assert/gprs_presolve reps=1 ;;
    esac
    run $side "$tool" $reps b240_default --dumps $D/csr_dumps_bench \
      --testbed "$S/testbed/benchmark240.json" --set all
    run $side "$tool" $reps b240_primal --dumps $D/csr_dumps_bench \
      --testbed "$S/testbed/benchmark240.json" --set all --tool-arg=--primal-only
    run $side "$tool" $reps dev_default --dumps $D/csr_dumps_dev --set dev
    run $side "$tool" $reps dev_primal --dumps $D/csr_dumps_dev --set dev --tool-arg=--primal-only
    run $side "$tool" $reps status_default --dumps $D/csr_dumps_dev --set status
    run $side "$tool" $reps status_primal --dumps $D/csr_dumps_dev --set status \
      --tool-arg=--primal-only
  done
  for set in b240_default b240_primal dev_default dev_primal status_default status_primal; do
    echo "== m2_hashes.py $set"
    python3 "$S/tools/m2_hashes.py" "$R/hashes/baseh/$set" "$R/hashes/merged/$set" \
      "$R/hashes/merged_assert/$set" | sed "s#$R/##g"
    [[ ${PIPESTATUS[0]} -ne 0 ]] && code=1 && echo "m2_hashes.py $set: exit 1"
  done
  return $code
}

asan() {
  local status
  rm -rf "$B/asan"
  cmake -S "$S" -B "$B/asan" -G Ninja -DGPRS_ASSERT=ON \
    "-DCMAKE_CXX_FLAGS=-fsanitize=address -fno-omit-frame-pointer -g1" \
    > "$R/asan.configure.log" 2>&1 || return 1
  cmake --build "$B/asan" -j 12 --target gprs_tests > "$R/asan.build.log" 2>&1 || {
    tail -20 "$R/asan.build.log"
    return 1
  }
  ASAN_OPTIONS=allocator_may_return_null=1:detect_leaks=1 "$B/asan/gprs_tests" \
    > "$R/asan.tests.log" 2>&1
  status=$?
  echo "gprs_tests under the address sanitizer: exit $status; $(grep -E '^[0-9]+ tests' "$R/asan.tests.log" | tail -1)"
  echo "reports of the sanitizer: $(grep -c 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer' "$R/asan.tests.log")"
  grep -n 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer\|SUMMARY' "$R/asan.tests.log" | head -10
  grep -n '^fail\|^FAIL' "$R/asan.tests.log" | head -10
  rm -rf "$B/asan"
  return $status
}

say "start on $(hostname): source $(git -C $D/src/m2_a rev-parse HEAD), results in $R"
steps=("$@")
((${#steps[@]} == 0)) && steps=(big baseh dryrun hashes asan)
for s in "${steps[@]}"; do
  case $s in
    big | baseh | dryrun | hashes | asan) step "$s" "$s" ;;
    *) say "unknown step $s" ;;
  esac
done
say "end"
