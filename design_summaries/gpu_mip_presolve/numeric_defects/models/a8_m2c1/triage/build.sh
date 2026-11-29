#!/usr/bin/env bash
# build.sh <tree (gpu_presolve dir)> <out dir> [define]: library, oracle object, gprs_fuzz; 3 jobs.
set -euo pipefail
tree="$1"; out="$2"; define="${3:-}"
mkdir -p "$out/obj"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$tree/include")
list=("$tree"/src/*.cpp "$tree/tests/oracle.cpp" "$tree/tools/gprs_fuzz.cpp")
printf '%s\n' "${list[@]}" | sort -u | xargs -P 3 -I{} bash -c '
  src="$1"; out="$2"; shift 2
  obj="$out/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
  c++ "$@" -c "$src" -o "$obj" || exit 255
' _ {} "$out" "${flags[@]}" ${define:+"$define"}
rm -f "$out/libgprs_host.a"
ar rcs "$out/libgprs_host.a" "$out"/obj/src_*.o
c++ "${flags[@]}" "$out/obj/tools_gprs_fuzz.o" "$out/obj/tests_oracle.o" "$out/libgprs_host.a" -o "$out/gprs_fuzz"
echo "built $out"
