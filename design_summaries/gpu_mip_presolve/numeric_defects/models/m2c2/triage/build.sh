#!/usr/bin/env bash
# build.sh <engine tree (gpu_presolve dir)> <out dir> [extra compiler flag ...]
# Library of src/*.cpp, tests/oracle.cpp and tools/gprs_fuzz.cpp with the flags of
# build_host_local.sh (release: no GPRS_ASSERT unless given), at most 3 compilers at a time.
set -euo pipefail
tree="$1"; out="$2"; shift 2
flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include" "$@")
mkdir -p "$out/obj"
pids=()
for src in "$tree"/src/*.cpp "$tree/tests/oracle.cpp" "$tree/tools/gprs_fuzz.cpp"; do
  obj="$out/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
  c++ "${flags[@]}" -c "$src" -o "$obj" &
  pids+=("$!")
  if ((${#pids[@]} >= 3)); then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
rm -f "$out/libgprs_host.a"
ar rcs "$out/libgprs_host.a" "$out"/obj/src_*.o
c++ "${flags[@]}" "$out/obj/tools_gprs_fuzz.o" "$out/obj/tests_oracle.o" "$out/libgprs_host.a" -o "$out/gprs_fuzz"
echo "built $out/libgprs_host.a and $out/gprs_fuzz"
