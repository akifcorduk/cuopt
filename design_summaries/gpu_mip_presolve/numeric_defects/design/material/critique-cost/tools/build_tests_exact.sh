#!/bin/bash
# gprs_tests of the exact prototype tree, 2 jobs, release flags
cd /private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_design/critique-cost
T=../design-exact/tree/gpu_presolve
mkdir -p tests_exact/obj
ls $T/tests/*.cpp | xargs -P 2 -I{} bash -c 'src="$1"; c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -I'$T'/include -c "$src" -o tests_exact/obj/tests_$(basename "$src" .cpp).o || exit 255' _ {}
c++ -std=c++17 -O2 tests_exact/obj/tests_*.o ../design-exact/build/libgprs_host.a -o tests_exact/gprs_tests && echo TESTS_BUILT
