#!/usr/bin/env bash
# build.sh <name> [define]: library, gprs_presolve, gprs_tests objects of the scratch tree, 2 jobs.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="$here/tree/gpu_presolve"
name="$1"; define="${2:-}"
out="$here/build/$name"; mkdir -p "$out/obj"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$tree/include")
list=("$tree"/src/*.cpp "$tree/tools/gprs_presolve.cpp" "$tree/tests/oracle.cpp" "$tree/tools/gprs_fuzz.cpp")
if [[ "${TESTS:-0}" == 1 ]]; then list+=("$tree"/tests/*.cpp); fi
printf '%s\n' "${list[@]}" | sort -u | xargs -P 2 -I{} bash -c '
  src="$1"; out="$2"; shift 2
  obj="$out/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
  c++ "$@" -c "$src" -o "$obj" || exit 255
' _ {} "$out" "${flags[@]}" ${define:+"$define"}
rm -f "$out/libgprs_host.a"
ar rcs "$out/libgprs_host.a" "$out"/obj/src_*.o
c++ "${flags[@]}" "$out/obj/tools_gprs_presolve.o" "$out/libgprs_host.a" -o "$out/gprs_presolve"
c++ "${flags[@]}" "$out/obj/tools_gprs_fuzz.o" "$out/obj/tests_oracle.o" "$out/libgprs_host.a" -o "$out/gprs_fuzz"
if [[ "${TESTS:-0}" == 1 ]]; then
  c++ "${flags[@]}" "$out"/obj/tests_*.o "$out/libgprs_host.a" -o "$out/gprs_tests"
fi
echo "built $out"
