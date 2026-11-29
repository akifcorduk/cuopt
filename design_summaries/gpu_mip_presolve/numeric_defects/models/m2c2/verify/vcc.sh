#!/usr/bin/env bash
# one compile: vcc.sh <source>; TREE, OUT, EXTRA from the environment
src="$1"; obj="$OUT/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
exec c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -I"$TREE/include" $EXTRA -c "$src" -o "$obj"
