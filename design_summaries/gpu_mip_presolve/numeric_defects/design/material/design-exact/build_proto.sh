#!/usr/bin/env bash
# build_proto.sh <tree/gpu_presolve> <out dir> [define]
# Library, gprs_presolve and tests/oracle.o of a tree, release flags of build_host_local.sh, 2 jobs.
set -euo pipefail
tree="$1"; out="$2"; define="${3:-}"
mkdir -p "$out/obj"
flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include")
if [[ "$(uname -m)" == "x86_64" ]]; then flags+=(-mfma); fi
pids=()
for src in "$tree"/src/*.cpp "$tree"/tools/gprs_presolve.cpp "$tree"/tests/oracle.cpp; do
  obj="$out/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
  c++ "${flags[@]}" ${define:+"$define"} -c "$src" -o "$obj" &
  pids+=("$!")
  if ((${#pids[@]} >= 2)); then for p in "${pids[@]}"; do wait "$p"; done; pids=(); fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
rm -f "$out/libgprs_host.a"
ar rcs "$out/libgprs_host.a" "$out"/obj/src_*.o
c++ "${flags[@]}" "$out/obj/tools_gprs_presolve.o" "$out/libgprs_host.a" -o "$out/gprs_presolve"
echo built "$out"
