#!/usr/bin/env bash
# build_driver.sh <engine tree> <build dir of build.sh> <out binary> [extra flags]
# tri_driver.cpp against a tree that build.sh has built.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="$1"; build="$2"; out="$3"; shift 3
c++ -std=c++17 -O2 -ffp-contract=off -I"$tree/include" -DFUZZ_SOURCE="\"$tree/tools/gprs_fuzz.cpp\"" "$@" \
  "$here/tri_driver.cpp" "$build/obj/tests_oracle.o" "$build/libgprs_host.a" -o "$out"
echo "built $out"
