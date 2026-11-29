#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A partial check for cuOpt's build, which takes gpu_presolve/src/*.cpp by pattern: every host
# source of the merged tree compiled by g++ as cuOpt compiles its C++ sources (C++20, -Werror
# -Wno-error=deprecated-declarations, -march=x86-64-v3 -fno-math-errno -fno-trapping-math,
# -ffp-contract=off; cpp/CMakeLists.txt), once without and once with -DGPRS_ASSERT=1 -UNDEBUG,
# and once more with -Wall -Wextra on top. This is not cuOpt's build: no adapter, no cuOpt
# header, no link.
#   node_cxx20.sh <result dir>
set -u -o pipefail
D=/home/scratch.acoerduek_sw/gpu_presolve_deps
B=$D/build/m2_a
S=$D/src/m2_a/gpu_presolve
R=$1
mkdir -p "$R" "$B/cxx20"
flags=(-std=gnu++20 -O3 -DNDEBUG -fPIC -Werror -Wno-error=deprecated-declarations -march=x86-64-v3
  -fno-math-errno -ffp-contract=off "-I$S/include")
pass() { # <name> <more flags...>
  local name=$1 failed=0 src pids=() pid
  shift
  for src in "$S"/src/*.cpp; do
    g++ "${flags[@]}" "$@" -c "$src" -o "$B/cxx20/$name.$(basename "$src" .cpp).o" \
      > "$R/cxx20.$name.$(basename "$src" .cpp).log" 2>&1 &
    pids+=($!)
    if ((${#pids[@]} >= 4)); then
      for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
      pids=()
    fi
  done
  for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || failed=$((failed + 1)); done
  echo "$name ($*): $(ls "$S"/src/*.cpp | wc -l) sources, $failed failed, $(cat "$R"/cxx20.$name.*.log | grep -c 'warning:') warnings"
  cat "$R"/cxx20.$name.*.log | grep 'error:\|warning:' | sed "s#$S/##" | sort | uniq -c | head -12
  find "$R" -name "cxx20.$name.*.log" -size 0 -delete
  return $failed
}
echo "$(date -u +%FT%TZ) $(g++ --version | head -1), source $(git -C $D/src/m2_a rev-parse HEAD)"
code=0
pass release -fno-trapping-math || code=1
pass assert -DGPRS_ASSERT=1 -UNDEBUG || code=1
pass release_wall -fno-trapping-math -Wall -Wextra || code=1
pass assert_wall -DGPRS_ASSERT=1 -UNDEBUG -Wall -Wextra || code=1
rm -rf "$B/cxx20"
# The two tests of the gate scripts, which need no engine and no device.
python3 "$S/tools/m2_selftest.py" > "$R/selftest.log" 2>&1
echo "m2_selftest.py: exit $?; $(tail -1 "$R/selftest.log")"
python3 "$S/tools/m2_review_test.py" > "$R/review_test.log" 2>&1
echo "m2_review_test.py: exit $?; $(tail -1 "$R/review_test.log")"
echo "$(date -u +%FT%TZ) end, exit $code"
exit $code
