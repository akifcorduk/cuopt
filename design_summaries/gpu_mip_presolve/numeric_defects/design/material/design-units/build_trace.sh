#!/usr/bin/env bash
# The trace tool of the inventory step against the prototype library.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="$here/tree/gpu_presolve"; out="$here/build/trace"; mkdir -p "$out"
python3 "$here/../inventory/scripts/hook_patch.py" "$tree/src/presolve.cpp" "$out/presolve_hooked.cpp"
flags=(-std=c++17 -O1 -ffp-contract=off "-I$tree/include" "-I$tree/src")
c++ "${flags[@]}" -c "$out/presolve_hooked.cpp" -o "$out/presolve_hooked.o"
objs=$(ls "$here"/build/release/obj/src_*.o | grep -v src_presolve.o)
c++ "${flags[@]}" "$here/../inventory/scripts/inv_trace.cpp" "$out/presolve_hooked.o" $objs -o "$out/inv_trace"
echo built
