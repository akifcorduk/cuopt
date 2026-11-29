#!/usr/bin/env bash
# vbuild_drv.sh <source .cpp> <engine tree> <build dir of vbuild.sh> <out binary>
set -euo pipefail
src="$1"; tree="$2"; build="$3"; out="$4"
c++ -std=c++17 -O2 -ffp-contract=off -I"$tree/include" -I"$tree" -DFUZZ_SOURCE="\"$tree/tools/gprs_fuzz.cpp\"" \
  "$src" "$build/obj/tests_oracle.o" "$build/libgprs_host.a" -o "$out"
echo "built $out"
