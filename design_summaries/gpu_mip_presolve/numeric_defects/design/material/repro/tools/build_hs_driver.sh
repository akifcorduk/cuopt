#!/usr/bin/env bash
# build_hs_driver.sh <dir with libhighs.a and inc/flags.txt> <out binary>: links tools/hs_driver.cpp
# against a HiGHS library that an earlier work built (HiGHS itself is not built here).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lib="$1"; out="$2"
# shellcheck disable=SC2046
c++ -std=c++17 -O2 $(cat "$lib/inc/flags.txt") "$here/hs_driver.cpp" "$lib/libhighs.a" -o "$out"
