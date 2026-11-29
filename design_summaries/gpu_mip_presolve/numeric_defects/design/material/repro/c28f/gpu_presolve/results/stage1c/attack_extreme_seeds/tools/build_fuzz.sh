#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# build_fuzz.sh <gpu_presolve root with the new tools/gprs_fuzz.cpp> <engine build dir> <out dir>
# Links <out dir>/{release,assert}/gprs_fuzz: the fuzz tool of <root> with the library and the
# oracle object of <engine build dir> (a build_host_local.sh build of the same engine sources).
set -euo pipefail
root="$1"
build="$2"
out="$3"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$root/include")
for b in release assert; do
  mkdir -p "$out/$b"
  define=-DGPRS_ASSERT=0
  [[ "$b" == assert ]] && define=-DGPRS_ASSERT=1
  c++ "${flags[@]}" $define -c "$root/tools/gprs_fuzz.cpp" -o "$out/$b/gprs_fuzz.o" &
done
wait
for b in release assert; do
  c++ "${flags[@]}" "$out/$b/gprs_fuzz.o" "$build/$b/obj/tests_oracle.o" "$build/$b/libgprs_host.a" \
    -o "$out/$b/gprs_fuzz"
done
echo "built $out/release/gprs_fuzz and $out/assert/gprs_fuzz"
