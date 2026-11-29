#!/bin/zsh
# usage: build_driver.sh <gpu_presolve dir> <lib build dir> <out exe> [extra flags]
S=$1; B=$2; OUT=$3; shift 3
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/tri_m2c1_columns/lost_optimum/verify
cp $V/vdriver.cpp $S/tools/vdriver_tmp.cpp
c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -I$S/include -I$S/tools "$@" $S/tools/vdriver_tmp.cpp $B/obj_oracle.o $B/libgprs_host.a -o $OUT; rc=$?
rm -f $S/tools/vdriver_tmp.cpp
exit $rc
