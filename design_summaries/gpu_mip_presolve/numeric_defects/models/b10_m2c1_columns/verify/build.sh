#!/bin/zsh
# build.sh <source tree (gpu_presolve)> <out dir> [extra define]
# Library of src/*.cpp + tests/oracle.cpp, at most 3 compilers at a time.
set -e
here=${0:a:h}
src=$1; out=$2; def=${3:--}
mkdir -p $out/obj
ls $src/src/*.cpp $src/tests/oracle.cpp | xargs -P ${JOBS:-3} -n 1 $here/cc1.sh $out/obj $src/include $def
rm -f $out/libgprs.a
ar rcs $out/libgprs.a $out/obj/*.o
echo built $out/libgprs.a
