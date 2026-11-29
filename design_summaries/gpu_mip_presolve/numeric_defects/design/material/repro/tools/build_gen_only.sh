#!/usr/bin/env bash
# build_gen_only.sh <engine tree (gpu_presolve dir)> <build dir> <out binary> [extra flags]
# The library and the oracle of an engine tree in release, then rp_driver with gen mode only
# (for the model of a campaign seed as an older tree's generator draws it). 2 jobs.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="$1"; build="$2"; out="$3"; shift 3
mkdir -p "$build/obj"
flags=(-std=c++17 -O2 -ffp-contract=off "-I$tree/include")
ls "$tree"/src/*.cpp "$tree/tests/oracle.cpp" | xargs -P 2 -I{} sh -c 'f="$1"; shift; o="$(basename "$(dirname "$f")")_$(basename "$f" .cpp).o"; c++ "$@" -c "$f" -o "'"$build"'/obj/$o"' _ {} "${flags[@]}"
ar rcs "$build/libgprs_host.a" "$build"/obj/src_*.o
c++ "${flags[@]}" -I"$tree/check" -I"$tree/tests" -DFUZZ_SOURCE="\"$tree/tools/gprs_fuzz.cpp\"" -DRP_GEN_ONLY "$@" \
  "$here/rp_driver.cpp" "$build/obj/tests_oracle.o" "$build/libgprs_host.a" -o "$out"
