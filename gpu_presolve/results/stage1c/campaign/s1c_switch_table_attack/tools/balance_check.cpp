/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// balance_check <first seed> <seeds per profile> [--probing-wide] [--singletons] [--columns]
//
// probing_balance above 2 gives the results of 2 (tools/switch_values.hpp says so by reading
// the rule): run on generated models with probing rows. For every profile and seed, the model
// and the options of gprs_fuzz --probing (NEW_FUZZ is tools/gprs_fuzz.cpp of the tree with its
// main renamed), presolved with probing_balance 2, 10, 1e4 and inf: counts the results of the
// last three that differ from that of 2 (same_result of the campaign tool), and, so that the
// test is seen to bite, those of 2 that differ from the default 1 and from 0.
// Own tool of the review of the appended switch table.

#define main new_fuzz_main
#include NEW_FUZZ
#undef main

int main(int argc, char** argv)
{
  if (argc < 3) { return 2; }
  uint64_t first = std::strtoull(argv[1], nullptr, 10);
  uint64_t count = std::strtoull(argv[2], nullptr, 10);
  bool wide = false, singletons = false, columns = false;
  for (int i = 3; i < argc; ++i) {
    wide       = wide || !std::strcmp(argv[i], "--probing-wide");
    singletons = singletons || !std::strcmp(argv[i], "--singletons");
    columns    = columns || !std::strcmp(argv[i], "--columns");
  }
  const double values[] = {10., 1e4, inf, 1., 0.};
  int64_t models = 0, probing = 0, differ[5] = {};
  // Of the results that differ with 10, 1e4 or inf: by option variant of the seed (seed % 10),
  // those in which the family stopped on its budget or the presolve on its rounds with either
  // value, and those with a row that simple probing took with one value and not the other.
  int64_t by_variant[10] = {}, cut_short = 0, other_rows = 0, wrong = 0;
  for (const profile_t& profile : profiles()) {
    if (!std::strcmp(profile.name, scale_pair_profile) ||
        !std::strcmp(profile.name, scale_chain_profile)) {
      continue;
    }
    generator_options_t generator =
      with_probing(columns ? with_columns(profile.options) : profile.options, wide);
    for (uint64_t seed = first; seed < first + count; ++seed) {
      case_t c = oracle::generate(seed, generator);
      if (singletons) { c = add_singletons(c, seed, profile.options); }
      options_t options       = variant(seed);
      options.probing_balance = 2.;
      result_t two            = presolve(c.model, options);
      ++models;
      probing += two.columns.probing_rows > 0;
      for (int32_t k = 0; k < 5; ++k) {
        options.probing_balance = values[k];
        result_t other          = presolve(c.model, options);
        bool differs            = !same_result(two, other);
        differ[k] += differs;
        if (!differs || k > 2) { continue; }
        ++by_variant[seed % 10];
        cut_short += !two.fixed_point || !other.fixed_point;
        other_rows += two.columns.probing_rows != other.columns.probing_rows;
        // The result with the other value is judged as any result of the campaign.
        verdict_t v = oracle::check_result(c, options, other);
        bool bad    = !v.ok && v.message.find("outside the oracle class") == std::string::npos;
        wrong += bad;
        if (by_variant[seed % 10] <= 2) {
          std::printf(
            "DIFFER profile %s seed %llu variant %llu with %g: rounds %d and %d, "
            "fixed point %d and %d, probing rows %lld and %lld, work of the family "
            "%lld and %lld, oracle %s\n",
            profile.name,
            (unsigned long long)seed,
            (unsigned long long)(seed % 10),
            values[k],
            two.rounds,
            other.rounds,
            (int)two.fixed_point,
            (int)other.fixed_point,
            (long long)two.columns.probing_rows,
            (long long)other.columns.probing_rows,
            (long long)two.stats[rule::simple_probing].work,
            (long long)other.stats[rule::simple_probing].work,
            bad ? v.message.c_str() : "ok");
        }
      }
    }
  }
  std::printf("of the results that differ with 10, 1e4 or inf: by option variant");
  for (int32_t v = 0; v < 10; ++v) {
    std::printf(" %d: %lld", v, (long long)by_variant[v]);
  }
  std::printf(
    " | no fixed point with one of the two values: %lld | other probing rows: %lld | "
    "oracle failures: %lld\n",
    (long long)cut_short,
    (long long)other_rows,
    (long long)wrong);
  std::printf(
    "models %lld, with a probing row taken at 2: %lld | results that differ from those "
    "of probing_balance 2: with 10: %lld, with 1e4: %lld, with inf: %lld | with the "
    "default 1: %lld, with 0: %lld\n",
    (long long)models,
    (long long)probing,
    (long long)differ[0],
    (long long)differ[1],
    (long long)differ[2],
    (long long)differ[3],
    (long long)differ[4]);
  return differ[0] + differ[1] + differ[2] != 0;
}
