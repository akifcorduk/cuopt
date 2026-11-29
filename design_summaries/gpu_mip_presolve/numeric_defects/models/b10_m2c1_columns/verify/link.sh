#!/bin/zsh
# link.sh <source tree (gpu_presolve)> <build dir> [define]: builds <build dir>/vdriver from vdriver.cpp
set -e
here=${0:a:h}
src=$1; out=$2; def=$3
c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -I$src/include -I$src/tools ${def:+$def} $here/vdriver.cpp $out/libgprs.a -o $out/vdriver
echo linked $out/vdriver
