#!/usr/bin/env bash
# build_driver.sh <name of a build of the earlier triage (release, trace, proto_exact, proto_m6)> : b10_driver.cpp
# against that build's library and oracle object (read-only use), into build/<name>/b10_driver. One compiler.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/tri_m2c1_columns/infeasible_reduced/triage
name="$1"
case "$name" in
  release) tree="$T/src/gpu_presolve" ;;
  trace) tree="$T/trace/gpu_presolve" ;;
  proto_exact) tree="$T/proto/exact/gpu_presolve" ;;
  proto_m6) tree="$T/proto/m6_sketch/gpu_presolve" ;;
  *) echo "unknown build $name"; exit 2 ;;
esac
mkdir -p "$here/build/$name"
c++ -std=c++17 -O2 -ffp-contract=off -I"$tree/include" -DFUZZ_SOURCE="\"$tree/tools/gprs_fuzz.cpp\"" \
  "$here/b10_driver.cpp" "$T/build/$name/obj/tests_oracle.o" "$T/build/$name/libgprs_host.a" -o "$here/build/$name/b10_driver"
echo "built $here/build/$name/b10_driver"
