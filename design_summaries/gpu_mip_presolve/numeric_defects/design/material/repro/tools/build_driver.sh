#!/usr/bin/env bash
# build_driver.sh <engine tree (gpu_presolve dir)> <build dir with obj/ and libgprs_host.a> <out binary> [extra flags]
# Builds tools/rp_driver.cpp against an engine tree that build_host_local.sh has built.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="$1"; build="$2"; out="$3"; shift 3
c++ -std=c++17 -O2 -ffp-contract=off -I"$tree/include" -I"$tree/check" -I"$tree/tests" \
  -DFUZZ_SOURCE="\"$tree/tools/gprs_fuzz.cpp\"" "$@" \
  "$here/rp_driver.cpp" "$build/obj/tests_oracle.o" "$build/libgprs_host.a" -o "$out"
