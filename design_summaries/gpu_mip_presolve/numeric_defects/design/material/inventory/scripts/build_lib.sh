#!/usr/bin/env bash
# build_lib.sh <tree root gpu_presolve> <out dir>: the engine of the tree with the hook, assertions on, 2 compile jobs at a time.
set -euo pipefail
root="$1"; out="$2"
flags=(-std=c++17 -O1 -Wall -Wextra -ffp-contract=off "-I$root/include" -DGPRS_ASSERT=1)
pids=()
for src in "$root"/src/*.cpp; do
  name="$(basename "$src" .cpp)"
  [[ "$name" == presolve ]] && continue
  c++ "${flags[@]}" -c "$src" -o "$out/obj/src_$name.o" &
  pids+=("$!")
  if ((${#pids[@]} >= 2)); then for p in "${pids[@]}"; do wait "$p"; done; pids=(); fi
done
if ((${#pids[@]} > 0)); then for p in "${pids[@]}"; do wait "$p"; done; fi
c++ "${flags[@]}" "-I$root/src" -c "$out/presolve_hooked.cpp" -o "$out/obj/src_presolve.o"
ar rcs "$out/libgprs_hooked.a" "$out"/obj/src_*.o
echo "built $out/libgprs_hooked.a"
