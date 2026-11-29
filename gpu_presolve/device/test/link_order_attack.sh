#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The link-order attack of the review of the M2 kernels (section 12 of the M2 spec, PLAN:521):
# an object that includes gprs/numerics.hpp and was compiled without the options of the engine
# is linked first, so that its out-of-line copies of the inline functions are the ones the
# linker keeps. What it shows:
#   1. probe: the bits of the functions of numerics.hpp called out of line (through volatile
#      pointers), with and without the wrong object in front;
#   2. which objects of the host library, of the device library and of the tests hold an
#      out-of-line copy of a function of numerics.hpp at all (nm);
#   3. gprs_tests of the host project and the review driver kernels_attack, each linked with
#      the wrong object first.
# Wrong objects: "plain" (-O2 only: no -ffp-contract=off, no -mfma), "fma" (-O2 -mfma, with the
# default contraction of the compiler) and "fast" (-O2 -mfma -ffast-math, the option the flags
# check forbids; it shows that the attack can see a changed function).
#
#   link_order_attack.sh <m2 build root> <source tree> <work dir> [<attack executable .o>]
# <m2 build root> has release/ (host project) and device/ (device project) of m2_build.sh.

set -uo pipefail
ROOT=$(cd "$1" && pwd)
TREE=$(cd "$2" && pwd)
mkdir -p "$3"
WORK=$(cd "$3" && pwd)
ATTACK_OBJECT=${4:-}
CXX=$(python3 -c "
import json, shlex, sys
e = json.load(open('$ROOT/release/compile_commands.json'))[0]
print((shlex.split(e['command']) if 'command' in e else e['arguments'])[0])")
INCLUDE=$TREE/gpu_presolve/include
ENGINE_OPTIONS="-O2 -std=c++17 -ffp-contract=off -mfma"

cat > "$WORK/evil.cpp" << 'EOF'
// Out-of-line copies of the inline functions of numerics.hpp, compiled with wrong options.
#include <gprs/numerics.hpp>
void* gprs_link_order_copies[] = {
  (void*)&gprs::two_sum,          (void*)&gprs::two_prod,          (void*)&gprs::dd_value,
  (void*)&gprs::dd_low,           (void*)&gprs::dd_add_product,    (void*)&gprs::dd_sub_product,
  (void*)&gprs::dd_add,           (void*)&gprs::dd_residual,       (void*)&gprs::is_infinite_term,
  (void*)&gprs::min_activity_bound, (void*)&gprs::max_activity_bound, (void*)&gprs::activity_error,
  (void*)&gprs::round_lower_integer, (void*)&gprs::round_upper_integer, (void*)&gprs::activity_lanes};
EOF

cat > "$WORK/probe.cpp" << 'EOF'
// The functions of numerics.hpp called out of line on a grid of values; prints one hash.
#include <gprs/numerics.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace gprs;

double (*volatile p_two_sum)(double, double, double&)             = &two_sum;
double (*volatile p_two_prod)(double, double, double&)            = &two_prod;
double (*volatile p_dd_value)(dd_t)                               = &dd_value;
double (*volatile p_dd_low)(dd_t)                                 = &dd_low;
void (*volatile p_dd_add_product)(dd_t&, double, double)          = &dd_add_product;
void (*volatile p_dd_sub_product)(dd_t&, double, double)          = &dd_sub_product;
dd_t (*volatile p_dd_add)(dd_t, dd_t)                             = &dd_add;
double (*volatile p_dd_residual)(double, dd_t)                    = &dd_residual;
bool (*volatile p_infinite)(double, double, const tolerances_t&)  = &is_infinite_term;
double (*volatile p_activity_error)(uint32_t, double)             = &activity_error;
double (*volatile p_round_lower)(double, const tolerances_t&)     = &round_lower_integer;
double (*volatile p_round_upper)(double, const tolerances_t&)     = &round_upper_integer;

uint64_t hash = 1469598103934665603ull;
void mix(double v)
{
  // Every NaN counts as one value: its sign and payload are no part of any identity.
  if (v != v) { v = 12345.; }
  uint64_t bits;
  memcpy(&bits, &v, 8);
  hash = (hash ^ bits) * 1099511628211ull;
}

void point(double a, double b, double c)
{
  tolerances_t tol;
  double e;
  mix(p_two_sum(a, b, e));
  mix(e);
  mix(p_two_prod(a, b, e));
  mix(e);
  dd_t s{a, c * 0x1p-60};
  p_dd_add_product(s, b, c);
  mix(s.hi);
  mix(s.lo);
  p_dd_sub_product(s, a, c);
  mix(s.hi);
  mix(s.lo);
  dd_t t = p_dd_add(dd_t{a, c * 0x1p-55}, dd_t{b, -c * 0x1p-57});
  mix(t.hi);
  mix(t.lo);
  mix(p_dd_value(t));
  mix(p_dd_low(t));
  mix(p_dd_residual(a, dd_t{b, c * 0x1p-56}));
  mix((double)p_infinite(a, b, tol));
  mix(p_activity_error(7, a));
  mix(p_round_lower(a, tol));
  mix(p_round_upper(b, tol));
}

int main()
{
  const double grid[] = {0.,     -0.,   1.,     -1.,    1. / 3., -1. / 3., 1e300,  -1e300, 1e-300,
                         1e-160, 5e-324, 3.141592653589793, 0x1p-53, 1. + 0x1p-52, 1e20,   50.,
                         1e19,   -7.25, 0.1,    1e150,  -1e-200, 123456789.125};
  for (double a : grid) {
    for (double b : grid) {
      for (double c : grid) {
        point(a, b, c);
      }
    }
  }
  uint64_t state = 88172645463325252ull;
  for (int k = 0; k < 2000000; ++k) {
    double v[3];
    for (double& x : v) {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      double mantissa = (double)(state >> 11) * 0x1p-52 - 1.;
      int exponent    = (int)((state >> 3) % 80) - 40;
      x               = std::ldexp(mantissa, exponent);
    }
    point(v[0], v[1], v[2]);
  }
  printf("%016llx\n", (unsigned long long)hash);
  return 0;
}
EOF

say() { echo "$*"; }
cd "$WORK" || exit 2
say "compiler $CXX; engine options: $ENGINE_OPTIONS"
$CXX $ENGINE_OPTIONS -I"$INCLUDE" -c probe.cpp -o probe.o || exit 2
$CXX -O2 -I"$INCLUDE" -c evil.cpp -o evil_plain.o || exit 2
$CXX -O2 -mfma -I"$INCLUDE" -c evil.cpp -o evil_fma.o || exit 2
$CXX -O2 -mfma -ffast-math -I"$INCLUDE" -c evil.cpp -o evil_fast.o || exit 2
$CXX $ENGINE_OPTIONS -I"$INCLUDE" -c evil.cpp -o evil_engine.o || exit 2
say "== 1. probe: hash of the out-of-line functions"
$CXX probe.o -o probe_alone && say "  probe alone:                 $(./probe_alone)"
for kind in engine plain fma fast; do
  $CXX evil_$kind.o probe.o -o probe_$kind && say "  $kind object linked first:  $(./probe_$kind)"
done
say "  text bytes of the copies per object (objdump -d, without addresses):"
for kind in engine plain fma fast; do
  say "    evil_$kind.o $(objdump -d --no-show-raw-insn evil_$kind.o | sed -E 's/^ *[0-9a-f]+:\s*//' | grep -v '^$' | sha256sum | cut -c1-16)"
done

say "== 2. out-of-line copies of functions of numerics.hpp in the built objects (nm -C, weak)"
PATTERN=' [WwTt] gprs::(two_sum|two_prod|dd_value|dd_low|dd_add_product|dd_sub_product|dd_add|dd_residual|is_infinite_term|min_activity_bound|max_activity_bound|activity_error|round_lower_integer|round_upper_integer|activity_lanes)\('
for lib in "$ROOT/release/libgprs_host.a" "$ROOT/assert/libgprs_host.a" "$ROOT/device/libgprs_device.a" \
  "$ROOT/device_assert/libgprs_device.a"; do
  [[ -f "$lib" ]] || continue
  say "  $lib: $(nm -C "$lib" 2> /dev/null | grep -cE "$PATTERN") copies"
  nm -C -A "$lib" 2> /dev/null | grep -E "$PATTERN" | sed -E 's/^[^:]*:([^:]*):[0-9a-f]* /    \1 /' | sort | uniq -c | head -40
done
for dir in "$ROOT/release" "$ROOT/assert" "$ROOT/device" "$ROOT/device_assert"; do
  [[ -d "$dir" ]] || continue
  count=0
  while read -r object; do
    n=$(nm -C "$object" 2> /dev/null | grep -cE "$PATTERN")
    if ((n > 0)); then
      count=$((count + 1))
      say "    $(basename "$object"): $n"
    fi
  done < <(find "$dir" -name '*.o')
  say "  $dir: $count objects with a copy"
done

say "== 3. gprs_tests of the host project with the wrong object first"
LINK=$(cd "$ROOT/release" && ninja -t commands gprs_tests | tail -1)
FIRST=$(echo "$LINK" | grep -oE 'CMakeFiles/gprs_tests\.dir/[^ ]+\.o' | head -1)
for kind in engine plain fma fast; do
  line=${LINK/ $FIRST/ $WORK/evil_$kind.o $FIRST}
  line=${line/-o gprs_tests /-o $WORK/gprs_tests_$kind }
  (cd "$ROOT/release" && bash -c "$line") > "$WORK/link_tests_$kind.log" 2>&1 || {
    say "  $kind: the link failed, see $WORK/link_tests_$kind.log"
    continue
  }
  "$WORK/gprs_tests_$kind" > "$WORK/gprs_tests_$kind.log" 2>&1
  say "  $kind first: exit $?: $(tail -1 "$WORK/gprs_tests_$kind.log"); the copy in the executable: $(nm -C "$WORK/gprs_tests_$kind" | grep -cE "$PATTERN") symbols"
  rm -f "$WORK/gprs_tests_$kind"
done

if [[ -n "$ATTACK_OBJECT" ]]; then
  say "== 4. kernels_attack with the wrong object first (host state against the device arrays)"
  LINK=$(cd "$ROOT/device" && ninja -t commands fold_test | tail -1)
  for kind in engine plain fma fast; do
    line=${LINK/CMakeFiles\/fold_test.dir\/test\/fold_test.cpp.o -o fold_test /$WORK/evil_$kind.o $ATTACK_OBJECT -o $WORK/attack_$kind }
    (cd "$ROOT/device" && bash -c "$line") > "$WORK/link_attack_$kind.log" 2>&1 || {
      say "  $kind: the link failed, see $WORK/link_attack_$kind.log"
      continue
    }
    for group in cancel lengths/finite heavy; do
      "$WORK/attack_$kind" models --only $group > "$WORK/attack_${kind}_${group/\//_}.log" 2>&1
      say "  $kind first, models $group: exit $?: $(grep '^models:' "$WORK/attack_${kind}_${group/\//_}.log" | cut -c1-200)"
    done
    rm -f "$WORK/attack_$kind"
  done
fi
say "done"
