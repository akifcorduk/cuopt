/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// draw_check ranges <first seed> <count> [<first seed> <count> ...]
// draw_check stored <file>
// draw_check names
//
// The draw of gprs_fuzz --switches of commit 20f600536 against the draw of today, with the code
// of both in one program: OLD_FUZZ is tools/gprs_fuzz.cpp of commit 20f600536 (its main renamed),
// whose table, draw_switches and variant() are used as they are; tools/switch_values.hpp is the
// header of the tree. Own tool of the review of the appended table (it shares no code with the
// comparison of the implementer).
//   ranges  per seed: the 17 old values that the old code draws, those that the new code draws
//           with --table 17, and the first 17 of what it draws with the whole table. Counts the
//           seeds on which they differ, and what the whole table adds.
//   stored  one line "<seed> <names with commas, or ->" per stored failure line of a campaign
//           that ran with --switches: the three draws must give exactly the names of the line
//           (the whole table: among its first 17). "?" in the place of the names, for a seed
//           of a campaign that ran without --switches: the three draws must agree.
//   names   --pin: every name of the old table is at its index in the new one, switch_index
//           finds it there, and its setter changes the options as the old one does, on the
//           default options and on those of variant() of 1,000 seeds.
// Exit code 1 when anything differs.

#define main old_fuzz_main
#include OLD_FUZZ
#undef main

#include "option_flags.hpp"
#include "switch_values.hpp"

#include <cinttypes>
#include <sstream>

namespace {

constexpr int32_t old_count = switch_count;  // of OLD_FUZZ: 17

std::string options_text(const options_t& o)
{
  char* text  = nullptr;
  size_t size = 0;
  FILE* out   = open_memstream(&text, &size);
  gprs_tools::write_options(out, o);
  std::fprintf(out,
               " rounds %d passes %d bucket %d rebuild %g %g lock %d budget %g %g %lld",
               o.max_rounds,
               o.max_cascade_passes,
               o.parallel_bucket_limit,
               o.rebuild_dead_fraction,
               o.rebuild_fixed_fraction,
               o.lock_alias_row_limit,
               o.budget[0].passes,
               o.budget[0].stall_passes,
               (long long)o.budget[0].floor);
  std::fclose(out);
  std::string result(text, size);
  std::free(text);
  return result;
}

struct draws_t {
  std::vector<uint8_t> old17, new17, whole;
  bool same_options = true;
};

draws_t draws(uint64_t seed)
{
  draws_t d;
  options_t a = variant(seed), b = a, c = a;
  draw_switches(seed, a, d.old17);
  gprs_tools::draw_switches(seed, old_count, b, d.new17);
  gprs_tools::draw_switches(seed, gprs_tools::switch_count, c, d.whole);
  d.same_options = options_text(a) == options_text(b);
  return d;
}

bool first_equal(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b)
{
  for (int32_t k = 0; k < old_count; ++k) {
    if ((a[k] != 0) != (b[k] != 0)) { return false; }
  }
  return true;
}

bool none_behind(const std::vector<uint8_t>& a)
{
  for (size_t k = old_count; k < a.size(); ++k) {
    if (a[k]) { return false; }
  }
  return true;
}

std::string names(const std::vector<uint8_t>& drawn, int32_t from, int32_t to)
{
  std::string text;
  for (int32_t k = from; k < to && k < (int32_t)drawn.size(); ++k) {
    if (drawn[k]) {
      text += std::string(text.empty() ? "" : ",") + gprs_tools::switch_value(k).name;
    }
  }
  return text.empty() ? "-" : text;
}

int ranges(int argc, char** argv)
{
  int64_t seeds = 0, differ17 = 0, differ_whole = 0, behind17 = 0, options_differ = 0;
  // Of the whole table: seeds by what they draw of the first 17 values and of the later ones.
  int64_t first_only = 0, both = 0, later_only = 0, none = 0, was_none = 0;
  int64_t per_value[64] = {}, alone[64] = {};
  for (int i = 2; i + 1 < argc; i += 2) {
    uint64_t first = std::strtoull(argv[i], nullptr, 10);
    uint64_t count = std::strtoull(argv[i + 1], nullptr, 10);
    for (uint64_t n = 0; n < count; ++n) {
      uint64_t seed = first + n;
      draws_t d     = draws(seed);
      ++seeds;
      bool bad17    = !first_equal(d.old17, d.new17);
      bool badwhole = !first_equal(d.old17, d.whole);
      differ17 += bad17;
      differ_whole += badwhole;
      behind17 += !none_behind(d.new17);
      options_differ += !d.same_options;
      if ((bad17 || badwhole || !d.same_options) && differ17 + differ_whole + options_differ <= 5) {
        std::printf("DIFFER seed %" PRIu64 ": old %s | table 17 %s | whole %s\n",
                    seed,
                    names(d.old17, 0, old_count).c_str(),
                    names(d.new17, 0, (int32_t)d.new17.size()).c_str(),
                    names(d.whole, 0, (int32_t)d.whole.size()).c_str());
      }
      int32_t early = 0, late = 0, last = -1;
      for (int32_t k = 0; k < gprs_tools::switch_count; ++k) {
        if (!d.whole[k]) { continue; }
        ++per_value[k];
        last = k;
        (k < old_count ? early : late) += 1;
      }
      if (early + late == 1) { ++alone[last]; }
      first_only += early > 0 && late == 0;
      both += early > 0 && late > 0;
      later_only += early == 0 && late > 0;
      none += early + late == 0;
      was_none += names(d.old17, 0, old_count) == "-";
    }
  }
  std::printf(
    "seeds %lld | old draw against --table 17: differ %lld, values behind 17 drawn %lld, "
    "options differ %lld | old draw against the first 17 of the whole table: differ "
    "%lld\n",
    (long long)seeds,
    (long long)differ17,
    (long long)behind17,
    (long long)options_differ,
    (long long)differ_whole);
  std::printf(
    "whole table: first values only %lld, first and later %lld, later only %lld, none "
    "%lld (none with the old table %lld)\n",
    (long long)first_only,
    (long long)both,
    (long long)later_only,
    (long long)none,
    (long long)was_none);
  for (int32_t k = 0; k < gprs_tools::switch_count; ++k) {
    std::printf("  %-32s drawn %lld alone %lld\n",
                gprs_tools::switch_value(k).name,
                (long long)per_value[k],
                (long long)alone[k]);
  }
  return differ17 + differ_whole + behind17 + options_differ != 0;
}

int stored(const char* path)
{
  FILE* in = std::fopen(path, "r");
  if (!in) {
    std::fprintf(stderr, "draw_check: cannot read %s\n", path);
    return 2;
  }
  char line[4096];
  int64_t lines = 0, bad = 0, added = 0;
  while (std::fgets(line, sizeof line, in)) {
    std::istringstream text(line);
    uint64_t seed;
    std::string want;
    if (!(text >> seed >> want)) { continue; }
    ++lines;
    draws_t d       = draws(seed);
    std::string a   = names(d.old17, 0, old_count);
    std::string b   = names(d.new17, 0, (int32_t)d.new17.size());
    std::string c   = names(d.whole, 0, old_count);
    std::string add = names(d.whole, old_count, (int32_t)d.whole.size());
    // "?": a seed of a campaign that ran without --switches has no stored draw.
    if (want == "?") { want = a; }
    bool ok = a == want && b == want && c == want && d.same_options;
    bad += !ok;
    added += add != "-";
    std::printf("%s seed %" PRIu64
                " stored %s | old code %s | --table 17 %s | whole table, "
                "first 17: %s, later: %s\n",
                ok ? "same  " : "DIFFER",
                seed,
                want.c_str(),
                a.c_str(),
                b.c_str(),
                c.c_str(),
                add.c_str());
  }
  std::fclose(in);
  std::printf("stored lines %lld, differ %lld, with later values added by the whole table %lld\n",
              (long long)lines,
              (long long)bad,
              (long long)added);
  return bad != 0;
}

int pin_names()
{
  int bad = 0;
  if (old_count != 17 || gprs_tools::switch_table_lengths[0] != old_count) {
    std::printf("DIFFER the old table has %d values, the first group %d\n",
                old_count,
                gprs_tools::switch_table_lengths[0]);
    ++bad;
  }
  for (int32_t k = 0; k < old_count; ++k) {
    const char* name = switch_values[k].name;
    bool same_name   = !std::strcmp(name, gprs_tools::switch_values[k].name);
    bool found       = gprs_tools::switch_index(name) == k;
    int64_t differ = 0, effect = 0;
    for (uint64_t n = 0; n <= 1000; ++n) {
      // n == 0: the default options; else those of a seed.
      options_t base = n == 0 ? options_t() : variant(360000000000ull + n * 7919);
      options_t a = base, b = base;
      switch_values[k].set(a);
      gprs_tools::switch_values[k].set(b);
      differ += options_text(a) != options_text(b);
      effect += options_text(a) != options_text(base);
    }
    bool ok = same_name && found && differ == 0 && effect == 1001;
    bad += !ok;
    std::printf(
      "%s %2d %-28s new name %-28s index by name %d, options differ on %lld of 1001, "
      "the value changes the options on %lld\n",
      ok ? "same  " : "DIFFER",
      k,
      name,
      gprs_tools::switch_values[k].name,
      gprs_tools::switch_index(name),
      (long long)differ,
      (long long)effect);
  }
  // No later name is one of the old ones, and no name is there twice.
  int32_t all = gprs_tools::switch_count + gprs_tools::pinned_only_count;
  for (int32_t k = 0; k < all; ++k) {
    for (int32_t j = k + 1; j < all; ++j) {
      if (!std::strcmp(gprs_tools::switch_value(k).name, gprs_tools::switch_value(j).name)) {
        std::printf("DIFFER the name %s is there twice\n", gprs_tools::switch_value(k).name);
        ++bad;
      }
    }
  }
  std::printf("names of the old table %d, differ %d\n", old_count, bad);
  return bad != 0;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc >= 4 && !std::strcmp(argv[1], "ranges")) { return ranges(argc, argv); }
  if (argc == 3 && !std::strcmp(argv[1], "stored")) { return stored(argv[2]); }
  if (argc == 2 && !std::strcmp(argv[1], "names")) { return pin_names(); }
  std::fprintf(stderr, "usage: draw_check ranges <first> <count>... | stored <file> | names\n");
  return 2;
}
