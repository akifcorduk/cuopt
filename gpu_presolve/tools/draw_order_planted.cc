/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Planted places for tools/draw_order_scan.py --expect: the scan has to report every line that
// ends with "expect <CLASS>" with that class and no other line of this file. No part of a
// build (the name does not end in .cpp); it only has to parse.
//   python3 tools/draw_order_scan.py --expect tools/draw_order_planted.cc

#include "../tests/oracle.hpp"

#include <algorithm>
#include <functional>
#include <vector>

namespace gprs {
namespace planted {

using oracle::rng_t;

struct pair_t {
  int a;
  int b;
  pair_t(int x, int y) : a(x), b(y) {}
};

struct plain_t {
  int a;
  int b;
};

struct drawer_t {
  rng_t rng{1};
  int draw() { return rng.uniform(0, 9); }
};

inline int two(rng_t& rng) { return rng.uniform(0, 1); }

inline int take(int a, int b) { return a - b; }

inline int cases(uint64_t seed)
{
  rng_t rng(seed);
  std::vector<int> v(10);
  int sum = 0;
  // Two operands of one operator, two arguments of one call or of a constructor in parentheses.
  sum += rng.uniform(0, 3) - rng.uniform(0, 3);  // expect UNSEQUENCED
  sum += take(rng.uniform(0, 3), rng.uniform(0, 5));  // expect UNSEQUENCED
  sum += take(two(rng), 2 * two(rng));  // expect UNSEQUENCED
  pair_t p(rng.uniform(0, 3), rng.uniform(0, 5));  // expect UNSEQUENCED
  sum += v[rng.uniform(0, 4)] + v[5 + rng.uniform(0, 4)];  // expect UNSEQUENCED
  bool less = rng.uniform(0, 9) < rng.uniform(0, 9);  // expect UNSEQUENCED
  sum += std::max(rng.uniform(0, 3), rng.uniform(0, 3));  // expect UNSEQUENCED
  v.insert(v.begin() + rng.uniform(0, 3), rng.uniform(0, 3));  // expect UNSEQUENCED
  // Calls of drawing functions, lambdas and member functions count as draws.
  auto side = [&]() { return rng.uniform(0, 7); };
  sum += side() * side();  // expect UNSEQUENCED
  sum += take(side(), 1) + (rng.chance(0.3) ? 1 : 0);  // expect UNSEQUENCED
  drawer_t d;
  sum += d.draw() * 10 + d.draw();  // expect UNSEQUENCED
  // An order that C++17 fixed.
  v[rng.uniform(0, 9)] = rng.uniform(0, 5);  // expect SINCE_CXX17
  sum += rng.uniform(0, 1) << rng.uniform(0, 1);  // expect SINCE_CXX17
  // Sequenced in every C++.
  pair_t q{rng.uniform(0, 3), rng.uniform(0, 5)};  // expect SEQUENCED
  plain_t r = {rng.uniform(0, 3), rng.uniform(0, 5)};  // expect SEQUENCED
  sum += rng.chance(0.5) && rng.chance(0.5);  // expect SEQUENCED
  sum += rng.chance(0.5) ? rng.uniform(0, 1) : rng.uniform(2, 3);  // expect SEQUENCED
  // No place: one draw is the argument of the other; two declarators; two statements.
  sum += rng.uniform(rng.uniform(0, 1), 5);
  int first = rng.uniform(0, 3), second = rng.uniform(0, 3);
  sum += take(side(), 1);
  // A drawing function that is named and not called, and a drawing lambda that is handed on.
  std::function<int()> held = side;  // expect ESCAPE
  int (*pointer)(rng_t&) = two;  // expect ESCAPE
  std::sort(v.begin(), v.end(), [&](int a, int b) { return a + rng.uniform(0, 1) < b; });  // expect ESCAPE
  // A floating-point value that becomes an integer.
  sum += (int)(rng.uniform(0, 3) * 1.5);  // expect CONVERSION
  return sum + p.a + q.a + r.a + less + first + second + held() + pointer(rng);
}

}  // namespace planted
}  // namespace gprs
