#!/usr/bin/env bash
# Unit tests of the 897 tree compiled against the design-exact prototype tree (release flags), 2 jobs.
set -euo pipefail
ND=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_design
tree=$ND/design-exact/tree/gpu_presolve
out=$ND/critique-gpu-and-way/exact_tests
flags=(-std=c++17 -O2 -ffp-contract=off "-I$tree/include")
pids=()
for src in "$tree"/tests/*.cpp; do
  obj="$out/obj/tests_$(basename "$src" .cpp).o"
  c++ "${flags[@]}" -c "$src" -o "$obj" 2> "$obj.err" &
  pids+=("$!")
  if ((${#pids[@]} >= 2)); then for p in "${pids[@]}"; do wait "$p" || echo "FAILED compile"; done; pids=(); fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || echo "FAILED compile"; done
c++ "${flags[@]}" "$out"/obj/tests_*.o "$ND/design-exact/build/libgprs_host.a" -o "$out/gprs_tests"
echo built "$out/gprs_tests"
