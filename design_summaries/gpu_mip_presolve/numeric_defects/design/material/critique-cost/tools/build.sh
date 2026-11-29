#!/usr/bin/env bash
# build.sh <tree with src include tools> <out dir>: library + gprs_presolve, release flags of build_host_local.sh, 2 jobs
set -euo pipefail
tree="$1"; out="$2"
mkdir -p "$out/obj"
flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include")
pids=()
for src in "$tree"/src/*.cpp "$tree"/tools/gprs_presolve.cpp; do
  obj="$out/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
  c++ "${flags[@]}" -c "$src" -o "$obj" &
  pids+=("$!")
  if ((${#pids[@]} >= 2)); then for p in "${pids[@]}"; do wait "$p"; done; pids=(); fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
rm -f "$out/libgprs_host.a"
ar rcs "$out/libgprs_host.a" "$out"/obj/src_*.o
c++ "${flags[@]}" "$out/obj/tools_gprs_presolve.o" "$out/libgprs_host.a" -o "$out/gprs_presolve"
echo built "$out"
