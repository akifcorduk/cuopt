/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// draw_compare <first seed> <seeds> [<first seed> <seeds>]...
// draw_compare --seed <seed>...
// What a seed draws with --switches: the tool of commit 20f600536 (draw_old.cpp, the code of
// that commit) against tools/switch_values.hpp of this tree, seed by seed, without a model.
// Per range one line: the seeds, those whose draw from the first 17 values (--table 17) is not
// the old draw, those whose draw from the whole table differs from the old draw in one of the
// first 17 values, and how the seeds divide with the whole table. With --seed the three draws
// of each seed. Exit code 1 when a draw differs.

#include "../../../../../tools/switch_values.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

std::string old_draw(uint64_t seed);
int old_table_length();

namespace {

using gprs_tools::switch_count;
using gprs_tools::switch_values;

// The names that the seed draws from the first `length` values, those with an index below
// `shown` only.
std::string new_draw(uint64_t seed, int32_t length, int32_t shown)
{
  gprs::options_t o;
  std::vector<uint8_t> drawn;
  gprs_tools::draw_switches(seed, length, o, drawn);
  std::string names;
  for (int32_t k = 0; k < shown; ++k) {
    if (drawn[k]) { names += std::string(names.empty() ? "" : ",") + switch_values[k].name; }
  }
  return names;
}

}  // namespace

int main(int argc, char** argv)
{
  const int32_t old_length = old_table_length();
  if (argc >= 2 && !std::strcmp(argv[1], "--seed")) {
    int bad = 0;
    for (int i = 2; i < argc; ++i) {
      uint64_t seed       = std::strtoull(argv[i], nullptr, 10);
      std::string before  = old_draw(seed);
      std::string masked  = new_draw(seed, old_length, switch_count);
      std::string whole   = new_draw(seed, switch_count, switch_count);
      std::string of_them = new_draw(seed, switch_count, old_length);
      bad += before != masked || before != of_them;
      std::printf(
        "seed %llu\n  commit 20f600536: %s\n  --table %d:        %s\n  whole table:      %s\n",
        (unsigned long long)seed,
        before.empty() ? "(none)" : before.c_str(),
        old_length,
        masked.empty() ? "(none)" : masked.c_str(),
        whole.empty() ? "(none)" : whole.c_str());
    }
    return bad != 0;
  }
  if (argc < 3 || argc % 2 != 1) {
    std::fprintf(stderr, "usage: draw_compare <first seed> <seeds> [<first seed> <seeds>]...\n");
    return 2;
  }
  int64_t bad = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    uint64_t first        = std::strtoull(argv[i], nullptr, 10);
    uint64_t count        = std::strtoull(argv[i + 1], nullptr, 10);
    int64_t masked_differ = 0, first_differ = 0;
    // Seeds with one first value alone, with first values and later ones, with several first
    // values and no later one, with one later value alone, with several later values alone, and
    // without a value.
    int64_t one_first = 0, mixed = 0, several_first = 0, one_later = 0, several_later = 0, none = 0;
    std::vector<uint8_t> drawn;
    for (uint64_t seed = first; seed < first + count; ++seed) {
      std::string before = old_draw(seed);
      masked_differ += before != new_draw(seed, old_length, switch_count);
      first_differ += before != new_draw(seed, switch_count, old_length);
      gprs::options_t o;
      gprs_tools::draw_switches(seed, switch_count, o, drawn);
      int32_t firsts = 0, laters = 0;
      for (int32_t k = 0; k < switch_count; ++k) {
        (k < old_length ? firsts : laters) += drawn[k];
      }
      if (firsts > 0 && laters > 0) {
        ++mixed;
      } else if (firsts > 0) {
        ++(firsts == 1 ? one_first : several_first);
      } else if (laters > 0) {
        ++(laters == 1 ? one_later : several_later);
      } else {
        ++none;
      }
    }
    bad += masked_differ + first_differ;
    std::printf(
      "seeds %llu to %llu (%llu): draw with --table %d differs from commit 20f600536 on %lld, "
      "first %d values of the whole draw differ on %lld | whole table of %d: one first value "
      "alone %lld, several first values alone %lld, first and later values %lld, one later "
      "value alone %lld, several later values alone %lld, no value %lld\n",
      (unsigned long long)first,
      (unsigned long long)(first + count - 1),
      (unsigned long long)count,
      old_length,
      (long long)masked_differ,
      old_length,
      (long long)first_differ,
      switch_count,
      (long long)one_first,
      (long long)several_first,
      (long long)mixed,
      (long long)one_later,
      (long long)several_later,
      (long long)none);
  }
  return bad != 0;
}
