#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# mk.sh <gpu_presolve source root> <out dir> [extra compiler flags...]
# Builds <out dir>/attack_trace from that root: the engine with a hook after every step
# (hook_patch.py), assertions on, linked with attack_trace.cpp and the root's oracle.
set -euo pipefail
root="$1"
out="$2"
shift 2
# FUZZ_ROOT: the tree whose tools/gprs_fuzz.cpp gives the profiles (default: the engine's).
fuzz_root="${FUZZ_ROOT:-$root}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$out/obj"
python3 -I "$here/hook_patch.py" "$root/src/presolve.cpp" "$out/presolve_hooked.cpp"
flags=(-std=c++17 -O1 -Wall -Wextra -ffp-contract=off "-I$root/include" -DGPRS_ASSERT=1 "$@")
pids=()
for src in "$root"/src/*.cpp; do
  name="$(basename "$src" .cpp)"
  [[ "$name" == presolve ]] && continue
  c++ "${flags[@]}" -c "$src" -o "$out/obj/src_$name.o" &
  pids+=("$!")
  if ((${#pids[@]} >= ${JOBS:-3})); then
    for p in "${pids[@]}"; do wait "$p"; done
    pids=()
  fi
done
if ((${#pids[@]} > 0)); then
  for p in "${pids[@]}"; do wait "$p"; done
fi
c++ "${flags[@]}" "-I$root/src" -c "$out/presolve_hooked.cpp" -o "$out/obj/src_presolve.o"
c++ "${flags[@]}" -c "$root/tests/oracle.cpp" -o "$out/obj/oracle.o"
c++ "${flags[@]}" "-DFUZZ_SOURCE=\"$fuzz_root/tools/gprs_fuzz.cpp\"" "-I$fuzz_root/tools" "-I$fuzz_root" \
  -Wno-unused-function -Wno-unused-variable -c "$here/attack_trace.cpp" -o "$out/obj/attack_trace.o"
c++ "${flags[@]}" "$out"/obj/*.o -o "$out/attack_trace"
echo "built $out/attack_trace"
