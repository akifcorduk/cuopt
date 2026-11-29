#!/usr/bin/env bash
# build_instr.sh <instrumented gpu_presolve tree> <build dir>: the library and gprs_presolve, release flags of
# build_host_local.sh (without -Werror), 2 jobs.
set -euo pipefail
tree="$1"; build="$2"
mkdir -p "$build/obj"
flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include")
ls "$tree"/src/*.cpp "$tree/tools/gprs_presolve.cpp" | xargs -P 2 -I{} sh -c 'f="$1"; shift; o="$(basename "$(dirname "$f")")_$(basename "$f" .cpp).o"; c++ "$@" -c "$f" -o "'"$build"'/obj/$o"' _ {} "${flags[@]}"
ar rcs "$build/libgprs_host.a" "$build"/obj/src_*.o
c++ "${flags[@]}" "$build/obj/tools_gprs_presolve.o" "$build/libgprs_host.a" -o "$build/gprs_presolve"
echo built "$build/gprs_presolve"
