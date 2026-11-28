/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The bit test of the shared arithmetic: every value function of the engine's headers gives the
// same bits on the device as on the host.
//
//   value_bits_test [--random <inputs per case>] [--seed <n>] [--json <file>] [--skip-fold]
//                   [--time-self-test]
//
// 1. The self-test of src/arithmetic_self_test.hpp on both sides.
// 2. Every case of bits_cases.hpp on special inputs (signed zeros, subnormal numbers,
//    infinities, NaN, the 1e20 limit of a term, 2^52 and 2^53, the tolerances, each with its
//    neighbours) and on random inputs (default 10,485,760 per case), compared word by word.
// 3. The activity fold as one device thread per row and as one thread per lane, against the
//    engine's fold on the host, on rows of 0 to 100,000 entries with 0 to 70,000 infinite terms.
//
// A result is counted as `nan` when both sides give a NaN with different bits, and as `value`
// when the bits differ otherwise. The exit code is 0 when no case, no fold and no self-test has
// a `value` difference. The build links this file once with a device library compiled with
// nvcc's default contraction (value_bits_test_fmad): that binary must end with 1.

#include "bits_cases.hpp"
#include "bits_sides.hpp"

#include "../../src/arithmetic_self_test.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace gprs;
using namespace gprs::bits;

namespace {

// --- random numbers ---------------------------------------------------------------------------

struct rng_t {
  uint64_t state;

  uint64_t next()
  {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); }
  int range(int low, int high) { return low + (int)below((uint32_t)(high - low + 1)); }
  bool coin() { return (next() >> 63) != 0; }
};

const double power_of_ten[7] = {1., 10., 100., 1000., 1e4, 1e5, 1e6};

// The values that the plan names and the tolerances of the engine, each with both signs.
std::vector<double> special_values()
{
  const double nan        = std::numeric_limits<double>::quiet_NaN();
  const double positive[] = {0.,
                             0x1p-1074,                // the smallest subnormal number
                             0x0.fffffffffffffp-1022,  // the largest subnormal number
                             0x1p-1022,                // the smallest normal number
                             0x1.0000000000001p-1022,
                             1e-20,
                             1e-14,
                             1e-12,
                             1e-9,
                             1e-7,
                             1e-6,
                             1e-5,
                             0x1p-53,
                             0.1,
                             1. / 3.,
                             0.49999999999999994,
                             0.5,
                             0x1.fffffffffffffp-1,
                             1.,
                             0x1.0000000000001p+0,
                             1.5,
                             2.5,
                             3.,
                             1e6,
                             1e10,
                             1e15,
                             0x1p+52 - 0.5,
                             0x1p+52,
                             0x1p+52 + 1.,
                             0x1p+53,
                             0x1p+53 + 2.,
                             0x1.5af1d78b58c3fp+66,  // the largest double below 1e20
                             1e20,
                             0x1.5af1d78b58c41p+66,  // the smallest double above 1e20
                             1e30,
                             0x1p+1023,
                             DBL_MAX,
                             inf};
  std::vector<double> values;
  for (double v : positive) {
    values.push_back(v);
    values.push_back(-v);
  }
  values.push_back(nan);
  return values;
}

// Values that results are compared against in the engine: products and sums are drawn next to
// them.
const double thresholds[]  = {1e20, 1e-9, 1e-6, 1e-5, 1e-7,    1e-12,   1e-14,   1e-13,     0.5, 1.,
                              1.5,  2.5,  1e6,  1e15, 0x1p+52, 0x1p+53, 0x1p-53, 0x1p-1022, 2.,  3.};
constexpr int n_thresholds = sizeof(thresholds) / sizeof(thresholds[0]);

// x moved by up to four units in the last place.
double near(rng_t& rng, double x)
{
  if (!std::isfinite(x)) { return x; }
  uint64_t u         = to_bits(x);
  int step           = rng.range(-4, 4);
  uint64_t magnitude = u & 0x7fffffffffffffffull;
  if (step < 0 && magnitude < (uint64_t)(-step)) { return x; }
  magnitude += (uint64_t)(int64_t)step;
  if (magnitude >= 0x7ff0000000000000ull) { return x; }
  return from_bits((u & 0x8000000000000000ull) | magnitude);
}

double with_exponent(rng_t& rng, int low, int high)
{
  uint64_t fraction = rng.next() >> 12;
  // One in four has a short mantissa: its products with another short one are exact.
  if (rng.below(4) == 0) { fraction &= ~((1ull << rng.range(30, 51)) - 1); }
  double mantissa = 1. + (double)fraction * 0x1p-52;
  return (rng.coin() ? -1. : 1.) * std::ldexp(mantissa, rng.range(low, high));
}

double engine_like(rng_t& rng) { return with_exponent(rng, -40, 40); }

// Any bit pattern. A signalling NaN is made quiet: no result of an operation is one, and the
// engine refuses a model with a NaN.
double raw(rng_t& rng)
{
  uint64_t u = rng.next();
  if ((u & 0x7ff0000000000000ull) == 0x7ff0000000000000ull) { u |= 0x0008000000000000ull; }
  return from_bits(u);
}

double decimal(rng_t& rng)
{
  int digits = rng.range(0, 6);
  int scale  = rng.below(4) == 0 ? 1000000 : 1000;
  return (double)rng.range(-scale, scale) / power_of_ten[digits];
}

double integer(rng_t& rng)
{
  if (rng.coin()) { return (double)rng.range(-100, 100); }
  int64_t value = (int64_t)(rng.next() >> rng.range(11, 60));
  return rng.coin() ? (double)value : -(double)value;
}

double any_class(rng_t& rng, const std::vector<double>& special)
{
  switch (rng.below(7)) {
    case 0: return engine_like(rng);
    case 1: return decimal(rng);
    case 2: return integer(rng);
    case 3: return special[rng.below((uint32_t)special.size())];
    case 4: return with_exponent(rng, -1074, 1023);
    case 5: return raw(rng);
    default: return (rng.coin() ? -1. : 1.) * near(rng, thresholds[rng.below(n_thresholds)]);
  }
}

// One input of n components.
void random_input(rng_t& rng, const std::vector<double>& special, int n, double* c)
{
  uint32_t mode = rng.below(100);
  if (mode < 20) {
    for (int i = 0; i < n; ++i) {
      c[i] = engine_like(rng);
    }
  } else if (mode < 35) {
    for (int i = 0; i < n; ++i) {
      c[i] = rng.below(4) == 0 ? integer(rng) : decimal(rng);
    }
  } else if (mode < 60) {
    // Components that depend on earlier ones: neighbours, multiples, products and quotients, so
    // that sums cancel and products meet sums of their size.
    c[0] = rng.coin() ? engine_like(rng) : decimal(rng);
    for (int i = 1; i < n; ++i) {
      int j       = rng.range(0, i - 1);
      int k       = rng.range(0, i - 1);
      double sign = rng.coin() ? -1. : 1.;
      switch (rng.below(8)) {
        case 0: c[i] = sign * near(rng, c[j]); break;
        case 1: c[i] = c[j] * (double)rng.range(-20, 20); break;
        case 2: c[i] = sign * std::ldexp(c[j], rng.range(-60, 60)); break;
        case 3: c[i] = sign * near(rng, c[j] * c[k]); break;
        case 4: c[i] = sign * near(rng, c[j] / c[k]); break;
        case 5: c[i] = sign * c[j] * 0x1p-53 * (double)rng.range(1, 64); break;
        case 6: c[i] = engine_like(rng); break;
        default: c[i] = decimal(rng); break;
      }
    }
  } else if (mode < 65) {
    for (int i = 0; i < n; ++i) {
      c[i] = raw(rng);
    }
  } else if (mode < 70) {
    for (int i = 0; i < n; ++i) {
      c[i] = special[rng.below((uint32_t)special.size())];
    }
  } else if (mode < 75) {
    for (int i = 0; i < n; ++i) {
      c[i] = with_exponent(rng, -1074, 1023);
    }
  } else if (mode < 85) {
    // Next to a threshold, or with a product next to one.
    for (int i = 0; i < n; ++i) {
      double t    = thresholds[rng.below(n_thresholds)];
      double sign = rng.coin() ? -1. : 1.;
      if (i > 0 && rng.coin()) {
        c[i] = sign * near(rng, t / c[i - 1]);
      } else if (i > 0 && rng.below(4) == 0) {
        c[i] = sign * near(rng, (double)rng.range(-8, 8) + t);
      } else {
        c[i] = sign * near(rng, t);
      }
    }
  } else {
    for (int i = 0; i < n; ++i) {
      c[i] = any_class(rng, special);
    }
  }
}

// The special inputs of a case with n components.
std::vector<double> special_inputs(rng_t& rng, const std::vector<double>& special, int n)
{
  std::vector<double> in;
  size_t s = special.size();
  if (n == 1) {
    for (double v : special) {
      in.push_back(v);
    }
    for (double t : thresholds) {
      for (int step = -4; step <= 4; ++step) {
        uint64_t u = to_bits(t) + (uint64_t)(int64_t)step;
        in.push_back(from_bits(u));
        in.push_back(-from_bits(u));
      }
    }
    // Integers and halves with a tolerance added or taken off, where a rounding to an integer
    // changes its result.
    const double shifts[] = {0., 1e-6, -1e-6, 1e-5, -1e-5, 1e-9, -1e-9, 0.5, -0.5};
    for (int k = -6; k <= 6; ++k) {
      for (double shift : shifts) {
        double x = (double)k + shift;
        for (int step = -3; step <= 3; ++step) {
          in.push_back(from_bits(to_bits(x) + (uint64_t)(int64_t)step));
        }
      }
    }
    for (double base : {0x1p+52, 0x1p+53, 0x1p+51}) {
      for (int step = -6; step <= 6; ++step) {
        in.push_back(base + 0.5 * step);
        in.push_back(-(base + 0.5 * step));
      }
    }
    // The first 2^18 bit patterns: subnormal numbers, and every small count and length.
    for (uint64_t u = 0; u < (1ull << 18); ++u) {
      in.push_back(from_bits(u));
    }
  } else if (n == 2) {
    for (size_t a = 0; a < s; ++a) {
      for (size_t b = 0; b < s; ++b) {
        in.push_back(special[a]);
        in.push_back(special[b]);
      }
    }
    // Pairs whose product is a threshold or its neighbour.
    for (double t : thresholds) {
      for (int repeat = 0; repeat < 2000; ++repeat) {
        double a = rng.coin() ? engine_like(rng) : (double)rng.range(1, 1000);
        in.push_back(a);
        in.push_back(near(rng, t / a));
      }
    }
  } else if (n == 3) {
    for (size_t a = 0; a < s; ++a) {
      for (size_t b = 0; b < s; ++b) {
        for (size_t c = 0; c < s; ++c) {
          in.push_back(special[a]);
          in.push_back(special[b]);
          in.push_back(special[c]);
        }
      }
    }
  } else {
    for (int repeat = 0; repeat < 2000000; ++repeat) {
      for (int i = 0; i < n; ++i) {
        in.push_back(special[rng.below((uint32_t)s)]);
      }
    }
  }
  return in;
}

// --- text --------------------------------------------------------------------------------------

#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
std::string
fmt(const char* format, ...)
{
  va_list args, copy;
  va_start(args, format);
  va_copy(copy, args);
  int length = std::vsnprintf(nullptr, 0, format, copy);
  va_end(copy);
  std::string text(length > 0 ? (size_t)length : 0, ' ');
  if (length > 0) { std::vsnprintf(&text[0], (size_t)length + 1, format, args); }
  va_end(args);
  return text;
}

// --- comparison -------------------------------------------------------------------------------

bool is_nan_image(uint64_t u)
{
  return (u & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (u & 0x000fffffffffffffull) != 0;
}

// One word into a checksum. Every bit of the word reaches every bit of the sum: with a product
// by an odd number alone, a difference in the sign bit of a word stays in the top bit of the
// sum, and two such differences cancel (seen on fmax of two zeros).
uint64_t chain(uint64_t sum, uint64_t word)
{
  uint64_t z = (sum ^ word) + 0x9e3779b97f4a7c15ull;
  z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

struct example_t {
  std::vector<uint64_t> in;
  std::vector<uint64_t> host;
  std::vector<uint64_t> device;
};

struct tally_t {
  int64_t inputs       = 0;
  int64_t value_inputs = 0;  // inputs with a result word that differs and is not NaN on both sides
  int64_t nan_inputs   = 0;  // inputs whose only differences are NaNs with other bits
  int64_t value_words  = 0;
  int64_t nan_words    = 0;
  int64_t host_nan_words = 0;  // result words that are NaN on the host
  // Checksums of all result words of a side, to compare two builds on the same inputs; in the
  // second pair every NaN counts as one value.
  uint64_t host_checksum       = 0xcbf29ce484222325ull;
  uint64_t device_checksum     = 0xcbf29ce484222325ull;
  uint64_t host_checksum_nan   = 0xcbf29ce484222325ull;
  uint64_t device_checksum_nan = 0xcbf29ce484222325ull;
  std::vector<example_t> value_examples;
  std::vector<example_t> nan_examples;
};

void compare(const case_info_t& c,
             const double* in,
             const uint64_t* host,
             const uint64_t* device,
             int64_t n,
             tally_t& t)
{
  for (int64_t i = 0; i < n; ++i) {
    int value = 0, nan = 0;
    for (int o = 0; o < c.n_out; ++o) {
      uint64_t h = host[i * c.n_out + o], d = device[i * c.n_out + o];
      bool is_double        = (c.double_outputs >> o) & 1;
      const uint64_t one    = 0x7ff8000000000000ull;
      t.host_checksum       = chain(t.host_checksum, h);
      t.device_checksum     = chain(t.device_checksum, d);
      t.host_checksum_nan   = chain(t.host_checksum_nan, is_double && is_nan_image(h) ? one : h);
      t.device_checksum_nan = chain(t.device_checksum_nan, is_double && is_nan_image(d) ? one : d);
      if (is_double && is_nan_image(h)) { ++t.host_nan_words; }
      if (h == d) { continue; }
      if (is_double && is_nan_image(h) && is_nan_image(d)) {
        ++nan;
      } else {
        ++value;
      }
    }
    t.value_words += value;
    t.nan_words += nan;
    t.value_inputs += value > 0;
    t.nan_inputs += value == 0 && nan > 0;
    std::vector<example_t>* examples =
      value > 0 ? &t.value_examples : (nan > 0 ? &t.nan_examples : nullptr);
    if (examples != nullptr && examples->size() < 4) {
      example_t e;
      for (int k = 0; k < c.n_in; ++k) {
        e.in.push_back(to_bits(in[i * c.n_in + k]));
      }
      e.host.assign(host + i * c.n_out, host + (i + 1) * c.n_out);
      e.device.assign(device + i * c.n_out, device + (i + 1) * c.n_out);
      examples->push_back(e);
    }
  }
  t.inputs += n;
}

void run_inputs(int fn,
                const tolerances_t& tol,
                const std::vector<double>& in,
                std::vector<uint64_t>& host,
                std::vector<uint64_t>& device,
                tally_t& t)
{
  const case_info_t& c = info(fn);
  int64_t n            = (int64_t)in.size() / c.n_in;
  host.resize((size_t)n * c.n_out);
  device.resize((size_t)n * c.n_out);
  host_eval(fn, tol, in.data(), n, host.data());
  device_eval(fn, tol, in.data(), n, device.data());
  compare(c, in.data(), host.data(), device.data(), n, t);
}

std::string hex_list(const std::vector<uint64_t>& words)
{
  std::string text = "[";
  for (size_t i = 0; i < words.size(); ++i) {
    text += fmt("%s\"%016" PRIx64 "\"", i > 0 ? ", " : "", words[i]);
  }
  return text + "]";
}

std::string examples_json(const std::vector<example_t>& examples)
{
  std::string text = "[";
  for (size_t i = 0; i < examples.size(); ++i) {
    text += (i > 0 ? ", " : "");
    text += "{\"in\": " + hex_list(examples[i].in) + ", \"host\": " + hex_list(examples[i].host) +
            ", \"device\": " + hex_list(examples[i].device) + "}";
  }
  return text + "]";
}

// --- the fold ---------------------------------------------------------------------------------

enum row_mode_t : int {
  generic = 0,  // coefficients and bounds over 20 binary orders
  mip,          // small integers and decimals, binary and integer ranges
  cancelling,   // fixed columns whose terms cancel inside a lane and in the merge
  wide_range,   // 260 binary orders, terms up to and beyond the 1e20 limit
  zeros,        // signed zeros and subnormal numbers
  row_mode_count
};

const char* row_mode_name(int mode)
{
  const char* names[row_mode_count] = {"generic", "mip", "cancelling", "wide_range", "zeros"};
  return names[mode];
}

struct row_plan_t {
  int32_t n;
  int32_t infinite;  // infinite terms planted on one side
  int mode;
  bool on_max_side;  // the planted terms are infinite in the maximum activity
  int repeat;
};

struct fold_data_t {
  std::vector<int64_t> start{0};
  std::vector<double> value, lower, upper;
  std::vector<row_plan_t> plan;
};

void add_row(rng_t& rng, const row_plan_t& p, fold_data_t& d)
{
  int32_t n     = p.n;
  int32_t lanes = activity_lanes(n);
  size_t base   = d.value.size();
  d.value.resize(base + n);
  d.lower.resize(base + n);
  d.upper.resize(base + n);
  double* a  = d.value.data() + base;
  double* lo = d.lower.data() + base;
  double* up = d.upper.data() + base;
  for (int32_t k = 0; k < n; ++k) {
    switch (p.mode) {
      case generic: {
        a[k]  = with_exponent(rng, -10, 10);
        lo[k] = with_exponent(rng, -10, 10);
        up[k] = lo[k] + std::fabs(with_exponent(rng, -10, 10));
        break;
      }
      case mip: {
        int value = rng.range(1, 50);
        a[k]      = rng.below(4) == 0 ? decimal(rng) : (double)(rng.coin() ? value : -value);
        if (a[k] == 0.) { a[k] = 1.; }
        switch (rng.below(4)) {
          case 0: lo[k] = 0., up[k] = 1.; break;
          case 1: lo[k] = 0., up[k] = (double)rng.range(1, 1000); break;
          case 2: lo[k] = -(double)rng.range(0, 100), up[k] = (double)rng.range(0, 100); break;
          default: lo[k] = up[k] = (double)rng.range(-20, 20); break;
        }
        break;
      }
      case cancelling: {
        // A fixed column; one in two takes the negated coefficient of an earlier entry of its
        // lane, of the lane it is merged with first, or of its neighbour, with the same bound.
        int32_t back = 0;
        switch (rng.below(6)) {
          case 0:
          case 1: back = lanes; break;
          case 2: back = lanes / 2; break;
          case 3: back = 1; break;
          default: break;
        }
        if (back > 0 && k >= back) {
          a[k]  = -a[k - back];
          lo[k] = lo[k - back];
          if (rng.below(4) == 0) { a[k] = near(rng, a[k]); }
          if (rng.below(4) == 0) { lo[k] = near(rng, lo[k]); }
        } else {
          a[k]  = with_exponent(rng, -5, 5);
          lo[k] = with_exponent(rng, -5, 5);
        }
        up[k] = lo[k];
        break;
      }
      case wide_range: {
        a[k]  = with_exponent(rng, -200, 60);
        lo[k] = with_exponent(rng, -200, 60);
        up[k] = lo[k] + std::fabs(with_exponent(rng, -200, 60));
        if (rng.below(16) == 0) {
          // A term on the limit, or next to it.
          a[k]         = rng.coin() ? 1. : -1.;
          double limit = rng.coin() ? 1e20 : -1e20;
          lo[k] = up[k] = rng.below(3) == 0 ? limit : near(rng, limit);
        }
        break;
      }
      default: {
        const double small[] = {0x1p-1074,
                                0x0.fffffffffffffp-1022,
                                0x1p-1022,
                                0x1p-600,
                                1e-200,
                                1.,
                                3.,
                                0x1p-537,
                                0x1.8p-1000};
        constexpr int count  = sizeof(small) / sizeof(small[0]);
        a[k]                 = (rng.coin() ? -1. : 1.) * near(rng, small[rng.below(count)]);
        if (a[k] == 0.) { a[k] = 0x1p-1074; }
        switch (rng.below(5)) {
          case 0: lo[k] = -0., up[k] = 0.; break;
          case 1: lo[k] = 0., up[k] = 0.; break;
          case 2: lo[k] = -0., up[k] = -0.; break;
          case 3: lo[k] = -small[rng.below(count)], up[k] = small[rng.below(count)]; break;
          default: lo[k] = up[k] = (rng.coin() ? -1. : 1.) * small[rng.below(count)]; break;
        }
        break;
      }
    }
  }
  // The planted infinite terms: the bound that the side reads is infinite; one in two has the
  // other bound infinite as well.
  std::vector<int32_t> where;
  if (p.infinite == 1) {
    where.push_back(p.repeat % 3 == 0 ? 0 : (p.repeat % 3 == 1 ? n - 1 : rng.range(0, n - 1)));
  } else if (p.infinite == 2) {
    if (p.repeat % 3 == 0) {
      where = {0, lanes < n ? lanes : n - 1};  // the same lane
    } else if (p.repeat % 3 == 1) {
      where = {0, 1};
    } else {
      int32_t first  = rng.range(0, n - 1);
      int32_t second = rng.range(0, n - 2);
      where          = {first, second >= first ? second + 1 : second};
    }
  } else if (p.infinite > 2) {
    std::vector<int32_t> order(n);
    for (int32_t k = 0; k < n; ++k) {
      order[k] = k;
    }
    for (int32_t k = 0; k < p.infinite; ++k) {
      std::swap(order[k], order[rng.range(k, n - 1)]);
    }
    where.assign(order.begin(), order.begin() + p.infinite);
  }
  for (int32_t k : where) {
    bool lower_read = (a[k] > 0) != p.on_max_side;
    bool both       = rng.coin();
    if (lower_read || both) { lo[k] = -inf; }
    if (!lower_read || both) { up[k] = inf; }
  }
  d.start.push_back((int64_t)d.value.size());
  d.plan.push_back(p);
}

fold_data_t fold_rows(uint64_t seed)
{
  rng_t rng{seed ^ 0xf01dull};
  const int32_t lengths[] = {0,   1,   2,    3,    4,    5,    8,     9,     16,    17,    32,
                             33,  63,  64,   65,   66,   127,  128,   255,   256,   257,   511,
                             512, 513, 1000, 8191, 8192, 8193, 65535, 65536, 65537, 100000};
  fold_data_t d;
  for (int32_t n : lengths) {
    std::vector<int32_t> counts = {0, 1, 2, n};
    if (n >= 70000) {
      const int32_t more[] = {65535, 65536, 65537, 70000};
      counts.insert(counts.end(), more, more + 4);
    }
    std::sort(counts.begin(), counts.end());
    counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
    int repeats = n <= 513 ? 6 : (n <= 8193 ? 3 : 1);
    for (int32_t infinite : counts) {
      if (infinite > n) { continue; }
      for (int mode = 0; mode < row_mode_count; ++mode) {
        for (int repeat = 0; repeat < repeats; ++repeat) {
          bool on_max_side = n > 8193 ? mode % 2 == 1 : repeat % 2 == 1;
          add_row(rng, row_plan_t{n, infinite, mode, on_max_side, repeat}, d);
        }
      }
    }
  }
  return d;
}

bool same(const fold_out_t& a, const fold_out_t& b)
{
  return a.hi == b.hi && a.lo == b.lo && a.max_term == b.max_term && a.inf_rank == b.inf_rank &&
         a.inf_count == b.inf_count && a.terms == b.terms;
}

struct fold_tally_t {
  int64_t rows                 = 0;
  int64_t function_differs     = 0;  // fold_row_one_thread on the host against the engine
  int64_t one_thread_differs   = 0;  // the device, one thread per row, against the engine
  int64_t thread_group_differs = 0;  // the device, one thread per lane, against the engine
  int64_t sum_differs          = 0;  // of them: rows where hi or lo differ on the device
};

}  // namespace

int main(int argc, char** argv)
{
  int64_t n_random = 10 * (1 << 20);
  uint64_t seed    = 20261128;
  std::string json;
  bool skip_fold = false, time_self_test = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--random" && i + 1 < argc) {
      n_random = std::atoll(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--json" && i + 1 < argc) {
      json = argv[++i];
    } else if (arg == "--skip-fold") {
      skip_fold = true;
    } else if (arg == "--time-self-test") {
      time_self_test = true;
    } else {
      std::fprintf(stderr,
                   "usage: value_bits_test [--random <n>] [--seed <n>] [--json <file>] "
                   "[--skip-fold] [--time-self-test]\n");
      return 2;
    }
  }

  tolerances_t tol;
  std::string description = device_description();
  std::printf("host: %s\ndevice: %s (%s)\n", host_variant(), device_variant(), description.c_str());
  std::string out = "{\n";
  out += "  \"host\": \"" + std::string(host_variant()) + "\",\n";
  out += "  \"device\": \"" + std::string(device_variant()) + "\",\n";
  out += "  \"gpu\": \"" + description + "\",\n";
  out += "  \"seed\": " + std::to_string(seed) + ",\n";
  out += "  \"random_inputs_per_case\": " + std::to_string(n_random) + ",\n";
  bool failed = false;

  // 1. The self-test.
  {
    std::vector<uint64_t> host(self_test_results), device(self_test_results);
    uint32_t host_failed   = host_self_test(host.data());
    uint32_t device_failed = device_self_test(device.data());
    int words              = 0;
    for (int i = 0; i < self_test_results; ++i) {
      words += host[i] != device[i];
    }
    std::printf("self-test: host 0x%x, device 0x%x, %d of %d result words differ\n",
                host_failed,
                device_failed,
                words,
                self_test_results);
    std::string text;
    text = fmt(
      "  \"self_test\": {\"host\": %u, \"device\": %u, \"words\": %d, "
      "\"words_differ\": %d},\n",
      host_failed,
      device_failed,
      self_test_results,
      words);
    out += text;
    failed = failed || host_failed != 0 || device_failed != 0 || words != 0;
  }

  // What the self-test costs where it would run: one host call, and one device call with its
  // three small allocations, three copies and one launch. Seconds of this machine under its
  // load of the moment; the smallest and the median of the repeats.
  if (time_self_test) {
    using steady_t = std::chrono::steady_clock;
    auto seconds   = [](steady_t::time_point a, steady_t::time_point b) {
      return std::chrono::duration<double>(b - a).count();
    };
    const int batches = 7, calls = 100000, device_calls = 50;
    std::vector<double> host_ns, device_us;
    volatile uint32_t sink = 0;
    for (int b = 0; b < batches; ++b) {
      auto start = steady_t::now();
      for (int i = 0; i < calls; ++i) {
        sink = sink | run_arithmetic_self_test();
      }
      host_ns.push_back(1e9 * seconds(start, steady_t::now()) / calls);
    }
    std::vector<uint64_t> words(self_test_results);
    for (int i = 0; i < device_calls; ++i) {
      auto start = steady_t::now();
      sink       = sink | device_self_test(words.data());
      device_us.push_back(1e6 * seconds(start, steady_t::now()));
    }
    std::sort(host_ns.begin(), host_ns.end());
    std::sort(device_us.begin(), device_us.end());
    std::string text = fmt(
      "  \"self_test_time\": {\"host_ns_per_call\": {\"smallest\": %.1f, \"median\": %.1f, "
      "\"largest\": %.1f, \"batches\": %d, \"calls_per_batch\": %d},\n"
      "    \"device_us_per_call\": {\"smallest\": %.1f, \"median\": %.1f, \"largest\": %.1f, "
      "\"calls\": %d}, \"failed\": %u},\n",
      host_ns.front(),
      host_ns[batches / 2],
      host_ns.back(),
      batches,
      calls,
      device_us.front(),
      device_us[device_calls / 2],
      device_us.back(),
      device_calls,
      (uint32_t)sink);
    out += text;
    std::printf(
      "self-test time: host %.1f ns per call (smallest of %d batches, median %.1f, "
      "largest %.1f); device %.1f us per call (smallest of %d, median %.1f, largest "
      "%.1f)\n",
      host_ns.front(),
      batches,
      host_ns[batches / 2],
      host_ns.back(),
      device_us.front(),
      device_calls,
      device_us[device_calls / 2],
      device_us.back());
  }

  // 2. The cases.
  std::vector<double> special = special_values();
  out += "  \"special_values\": " + std::to_string(special.size()) + ",\n  \"cases\": [\n";
  int64_t total_inputs = 0, total_value = 0, total_nan = 0, informative_value = 0;
  int cases_with_value = 0, header_cases_with_value = 0, informative_with_value = 0;
  const int64_t chunk = 1 << 20;
  std::vector<uint64_t> host, device;
  for (int fn = 0; fn < case_count; ++fn) {
    const case_info_t& c = info(fn);
    rng_t rng{seed + 1000003ull * (uint64_t)fn};
    tally_t special_tally, random_tally;
    run_inputs(fn, tol, special_inputs(rng, special, c.n_in), host, device, special_tally);
    std::vector<double> in;
    for (int64_t done = 0; done < n_random; done += chunk) {
      int64_t n = std::min(chunk, n_random - done);
      in.resize((size_t)n * c.n_in);
      for (int64_t i = 0; i < n; ++i) {
        random_input(rng, special, c.n_in, in.data() + i * c.n_in);
      }
      run_inputs(fn, tol, in, host, device, random_tally);
    }
    int64_t value = special_tally.value_inputs + random_tally.value_inputs;
    int64_t nan   = special_tally.nan_inputs + random_tally.nan_inputs;
    total_inputs += special_tally.inputs + random_tally.inputs;
    total_value += c.informative ? 0 : value;
    informative_value += c.informative ? value : 0;
    total_nan += nan;
    cases_with_value += value > 0 && !c.informative;
    header_cases_with_value += value > 0 && c.header_function;
    informative_with_value += value > 0 && c.informative;
    failed = failed || (value > 0 && !c.informative);
    std::printf("%-20s special %9" PRId64 " value %8" PRId64 " nan %8" PRId64 " | random %9" PRId64
                " value %8" PRId64 " nan %8" PRId64 "  %s\n",
                c.name,
                special_tally.inputs,
                special_tally.value_inputs,
                special_tally.nan_inputs,
                random_tally.inputs,
                random_tally.value_inputs,
                random_tally.nan_inputs,
                value == 0 ? "equal" : (c.informative ? "differs (informative)" : "DIFFERS"));
    std::fflush(stdout);
    std::string text;
    text = fmt(
      "    {\"case\": \"%s\", \"calls\": \"%s\", \"header_function\": %s, \"informative\": %s, "
      "\"n_in\": %d, "
      "\"n_out\": %d,\n",
      c.name,
      c.calls,
      c.header_function ? "true" : "false",
      c.informative ? "true" : "false",
      c.n_in,
      c.n_out);
    out += text;
    for (int part = 0; part < 2; ++part) {
      const tally_t& t = part == 0 ? special_tally : random_tally;
      text =
        fmt("     \"%s\": {\"inputs\": %" PRId64 ", \"value_inputs\": %" PRId64
            ", \"nan_inputs\": %" PRId64 ", \"value_words\": %" PRId64 ", \"nan_words\": %" PRId64
            ", \"host_nan_words\": %" PRId64 ", \"host_checksum\": \"%016" PRIx64
            "\", \"device_checksum\": \"%016" PRIx64 "\", \"host_checksum_one_nan\": \"%016" PRIx64
            "\", \"device_checksum_one_nan\": \"%016" PRIx64 "\"},\n",
            part == 0 ? "special" : "random",
            t.inputs,
            t.value_inputs,
            t.nan_inputs,
            t.value_words,
            t.nan_words,
            t.host_nan_words,
            t.host_checksum,
            t.device_checksum,
            t.host_checksum_nan,
            t.device_checksum_nan);
      out += text;
    }
    std::vector<example_t> value_examples = special_tally.value_examples;
    value_examples.insert(
      value_examples.end(), random_tally.value_examples.begin(), random_tally.value_examples.end());
    std::vector<example_t> nan_examples = special_tally.nan_examples;
    nan_examples.insert(
      nan_examples.end(), random_tally.nan_examples.begin(), random_tally.nan_examples.end());
    if (nan_examples.size() > 2) { nan_examples.resize(2); }
    out += "     \"value_examples\": " + examples_json(value_examples) + ",\n";
    out += "     \"nan_examples\": " + examples_json(nan_examples) + "}";
    out += fn + 1 < case_count ? ",\n" : "\n";
  }
  out += "  ],\n";
  std::printf("cases: %d, inputs %" PRId64 ", with a value difference %" PRId64
              " (in %d cases, %d of them header functions), NaN bits only %" PRId64
              "; informative cases: %" PRId64 " inputs differ in %d cases\n",
              (int)case_count,
              total_inputs,
              total_value,
              cases_with_value,
              header_cases_with_value,
              total_nan,
              informative_value,
              informative_with_value);
  {
    std::string text;
    text =
      fmt("  \"total\": {\"cases\": %d, \"inputs\": %" PRId64 ", \"value_inputs\": %" PRId64
          ", \"nan_inputs\": %" PRId64
          ", \"cases_with_value\": %d, \"header_cases_with_value\": %d"
          ", \"informative_value_inputs\": %" PRId64 ", \"informative_cases_with_value\": %d},\n",
          (int)case_count,
          total_inputs,
          total_value,
          total_nan,
          cases_with_value,
          header_cases_with_value,
          informative_value,
          informative_with_value);
    out += text;
  }

  // 3. The fold.
  out += "  \"fold\": {";
  if (!skip_fold) {
    fold_data_t d = fold_rows(seed);
    fold_rows_t rows;
    rows.nrows     = (int32_t)d.plan.size();
    rows.row_start = d.start.data();
    rows.value     = d.value.data();
    rows.col_lower = d.lower.data();
    rows.col_upper = d.upper.data();
    size_t nrows   = d.plan.size();
    std::vector<fold_out_t> engine_min(nrows), engine_max(nrows), function_min(nrows),
      function_max(nrows), thread_min(nrows), thread_max(nrows), group_min(nrows), group_max(nrows);
    bool engine_ok = host_fold_engine(rows, tol, engine_min.data(), engine_max.data());
    host_fold_function(rows, tol, function_min.data(), function_max.data());
    device_fold(fold_form_t::one_thread, rows, tol, thread_min.data(), thread_max.data());
    device_fold(fold_form_t::thread_group, rows, tol, group_min.data(), group_max.data());

    // Per length and per number of planted infinite terms.
    std::vector<int32_t> lengths, counts;
    for (const row_plan_t& p : d.plan) {
      lengths.push_back(p.n);
      counts.push_back(p.infinite);
    }
    std::sort(lengths.begin(), lengths.end());
    lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
    std::sort(counts.begin(), counts.end());
    counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
    std::vector<fold_tally_t> by_length(lengths.size()), by_count(counts.size());
    fold_tally_t total;
    int64_t planted_wrong = 0, max_infinite = 0;
    for (size_t r = 0; r < nrows; ++r) {
      const row_plan_t& p = d.plan[r];
      bool function =
        !same(engine_min[r], function_min[r]) || !same(engine_max[r], function_max[r]);
      bool thread = !same(engine_min[r], thread_min[r]) || !same(engine_max[r], thread_max[r]);
      bool group  = !same(engine_min[r], group_min[r]) || !same(engine_max[r], group_max[r]);
      bool sum    = engine_min[r].hi != thread_min[r].hi || engine_min[r].lo != thread_min[r].lo ||
                 engine_max[r].hi != thread_max[r].hi || engine_max[r].lo != thread_max[r].lo ||
                 engine_min[r].hi != group_min[r].hi || engine_min[r].lo != group_min[r].lo ||
                 engine_max[r].hi != group_max[r].hi || engine_max[r].lo != group_max[r].lo;
      size_t li = std::lower_bound(lengths.begin(), lengths.end(), p.n) - lengths.begin();
      size_t ci = std::lower_bound(counts.begin(), counts.end(), p.infinite) - counts.begin();
      for (fold_tally_t* t : {&total, &by_length[li], &by_count[ci]}) {
        ++t->rows;
        t->function_differs += function;
        t->one_thread_differs += thread;
        t->thread_group_differs += group;
        t->sum_differs += sum;
      }
      // The generator planted what it says, on the side it says (outside wide_range, where
      // large terms count as infinite too).
      const fold_out_t& planted_side = p.on_max_side ? engine_max[r] : engine_min[r];
      if (p.mode != wide_range && planted_side.inf_count != p.infinite) { ++planted_wrong; }
      max_infinite =
        std::max<int64_t>(max_infinite, std::max(engine_min[r].inf_count, engine_max[r].inf_count));
    }
    std::printf("fold: %" PRId64 " rows, %" PRId64
                " entries; engine fold agrees with its stored "
                "activities: %s; planted counts wrong: %" PRId64
                "; most infinite terms on a side: "
                "%" PRId64 "\n",
                total.rows,
                (int64_t)d.value.size(),
                engine_ok ? "yes" : "NO",
                planted_wrong,
                max_infinite);
    std::printf("fold: rows that differ from the engine: host function %" PRId64
                ", device one thread %" PRId64 ", device thread group %" PRId64 "\n",
                total.function_differs,
                total.one_thread_differs,
                total.thread_group_differs);
    failed = failed || !engine_ok || planted_wrong != 0 || total.function_differs != 0 ||
             total.one_thread_differs != 0 || total.thread_group_differs != 0;
    std::string text;
    text =
      fmt("\"rows\": %" PRId64 ", \"entries\": %" PRId64
          ", \"engine_fold_equals_stored\": %s, \"planted_counts_wrong\": %" PRId64
          ", \"most_infinite_terms\": %" PRId64 ", \"host_function_differs\": %" PRId64
          ", \"device_one_thread_differs\": %" PRId64 ", \"device_thread_group_differs\": %" PRId64
          ", \"device_sum_differs\": %" PRId64 ",\n",
          total.rows,
          (int64_t)d.value.size(),
          engine_ok ? "true" : "false",
          planted_wrong,
          max_infinite,
          total.function_differs,
          total.one_thread_differs,
          total.thread_group_differs,
          total.sum_differs);
    out += text;
    out += "    \"modes\": [";
    for (int mode = 0; mode < row_mode_count; ++mode) {
      out += std::string(mode > 0 ? ", " : "") + "\"" + row_mode_name(mode) + "\"";
    }
    out += "],\n";
    for (int pass = 0; pass < 2; ++pass) {
      const std::vector<int32_t>& keys       = pass == 0 ? lengths : counts;
      const std::vector<fold_tally_t>& tally = pass == 0 ? by_length : by_count;
      out += pass == 0 ? "    \"by_length\": [\n" : "    \"by_planted_infinite_terms\": [\n";
      for (size_t i = 0; i < keys.size(); ++i) {
        text = fmt("      {\"%s\": %d, \"rows\": %" PRId64 ", \"host_function_differs\": %" PRId64
                   ", \"device_one_thread_differs\": %" PRId64
                   ", \"device_thread_group_differs\": %" PRId64
                   ", \"device_sum_differs\": %" PRId64 "}%s\n",
                   pass == 0 ? "entries" : "infinite_terms",
                   keys[i],
                   tally[i].rows,
                   tally[i].function_differs,
                   tally[i].one_thread_differs,
                   tally[i].thread_group_differs,
                   tally[i].sum_differs,
                   i + 1 < keys.size() ? "," : "");
        out += text;
        if (pass == 0 && (tally[i].one_thread_differs > 0 || tally[i].thread_group_differs > 0)) {
          std::printf("fold: %d entries: %" PRId64 " rows, one thread differs %" PRId64
                      ", thread group differs %" PRId64 "\n",
                      keys[i],
                      tally[i].rows,
                      tally[i].one_thread_differs,
                      tally[i].thread_group_differs);
        }
      }
      out += pass == 0 ? "    ],\n" : "    ]\n";
    }
  } else {
    out += "\"skipped\": true\n";
  }
  out += "  },\n";
  out += std::string("  \"result\": \"") + (failed ? "differs" : "equal") + "\"\n}\n";

  if (!json.empty()) {
    std::FILE* file = std::fopen(json.c_str(), "w");
    if (file == nullptr) {
      std::fprintf(stderr, "cannot write %s\n", json.c_str());
      return 2;
    }
    std::fputs(out.c_str(), file);
    std::fclose(file);
  }
  std::printf("result: %s\n", failed ? "DIFFERS" : "equal");
  return failed ? 1 : 0;
}
