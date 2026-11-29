#!/bin/sh
# cc1.sh <out obj dir> <include dir> <define or -> <source>
out=$1; inc=$2; def=$3; f=$4
[ "$def" = "-" ] && def=""
exec c++ -std=c++17 -O2 -Wall -Wextra ${WERROR--Werror} -ffp-contract=off -I"$inc" $def -c "$f" -o "$out/$(basename "$f" .cpp).o"
