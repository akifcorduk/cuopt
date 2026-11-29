#!/bin/zsh
# usage: build.sh <gpu_presolve dir> <out dir> [extra flags]
S=$1; O=$2; shift 2
mkdir -p $O/obj
FLAGS="-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -I$S/include $*"
export S O FLAGS
ls $S/src/*.cpp | xargs -P 3 -n 1 sh -c 'c++ $FLAGS -c "$0" -o "$O/obj/$(basename "$0" .cpp).o"' || exit 1
rm -f $O/libgprs_host.a
ar rcs $O/libgprs_host.a $O/obj/*.o || exit 1
c++ ${=FLAGS} -c $S/tests/oracle.cpp -o $O/obj_oracle.o || exit 1
c++ ${=FLAGS} $S/tools/gprs_fuzz.cpp $O/obj_oracle.o $O/libgprs_host.a -o $O/gprs_fuzz || exit 1
echo built $O
