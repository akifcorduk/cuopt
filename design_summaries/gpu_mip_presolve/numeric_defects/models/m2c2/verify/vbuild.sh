#!/usr/bin/env bash
# vbuild.sh <engine tree (gpu_presolve dir)> <out dir> [extra flags]
# Own build script: library of src/*.cpp, tests/oracle.o, gprs_fuzz; at most 3 compilers at a time
# (xargs -P 3). Release flags of the campaign (-O2 -ffp-contract=off, no assertions).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="$1"; out="$2"; shift 2
mkdir -p "$out/obj"
export TREE="$tree" OUT="$out" EXTRA="$*"
ls "$tree"/src/*.cpp "$tree/tests/oracle.cpp" "$tree/tools/gprs_fuzz.cpp" | xargs -P 3 -n 1 "$here/vcc.sh"
rm -f "$out/libgprs_host.a"
ar rcs "$out/libgprs_host.a" "$out"/obj/src_*.o
c++ -std=c++17 -O2 -ffp-contract=off "$out/obj/tools_gprs_fuzz.o" "$out/obj/tests_oracle.o" "$out/libgprs_host.a" -o "$out/gprs_fuzz"
echo "built $out"
