#!/usr/bin/env bash
# build_driver.sh <tree (gpu_presolve dir)> <build dir of build.sh> <out binary> [extra flags]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="$1"; build="$2"; out="$3"; shift 3
c++ -std=c++17 -O2 -ffp-contract=off -I"$tree/include" -I"$tree/tools" \
  -DFUZZ_SOURCE="\"$tree/tools/gprs_fuzz.cpp\"" "$@" \
  "$here/tri_driver.cpp" "$build/obj/tests_oracle.o" "$build/libgprs_host.a" -o "$out"
echo "built $out"
