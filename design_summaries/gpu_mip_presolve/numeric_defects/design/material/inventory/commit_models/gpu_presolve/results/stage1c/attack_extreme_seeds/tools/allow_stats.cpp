/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// allow_stats <first seed> <seeds per profile> [--singletons] [--columns]
// What the three allowances of the oracle (tests/oracle.cpp of 6cfddea0e) reach on the
// generator's models: for every generated profile and seed, slack_in_objective of the model
// and offset_rounding of the reduced model of the presolve with the options of the seed, each
// against the old tolerance 1e-9 * max(1, |optimum|) of the base optimum where the base model
// has one. Prints counts by size and the largest values with their seeds. Own tool of the
// attack on the triage (part 4 b).

#define main gprs_fuzz_main
#include FUZZ_SOURCE
#undef main

int main(int argc, char** argv)
{
  if (argc < 3) { return 2; }
  uint64_t first  = std::strtoull(argv[1], nullptr, 10);
  uint64_t count  = std::strtoull(argv[2], nullptr, 10);
  bool singletons = false, columns = false;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--singletons")) { singletons = true; }
    if (!std::strcmp(argv[i], "--columns")) { columns = true; }
  }
  // Thresholds of an allowance relative to the old tolerance of the comparison.
  const double steps[] = {1e-3, 1., 10., 1e3, 1e6, 1e9};
  const int n_steps    = 6;
  int64_t models = 0, optimal = 0, carried = 0;
  int64_t slack_above[6] = {}, rounding_above[6] = {}, rounding_small_value[6] = {};
  double slack_max = 0., slack_ratio_max = 0., rounding_max = 0., rounding_ratio_max = 0.;
  std::string slack_where, rounding_where;
  for (const profile_t& profile : profiles()) {
    if (!std::strcmp(profile.name, scale_pair_profile) ||
        !std::strcmp(profile.name, scale_chain_profile)) {
      continue;
    }
    generator_options_t generator = columns ? with_columns(profile.options) : profile.options;
    for (uint64_t seed = first; seed < first + count; ++seed) {
      case_t c = oracle::generate(seed, generator);
      if (singletons) { c = add_singletons(c, seed, profile.options); }
      options_t options = variant(seed);
      ++models;
      std::vector<uint8_t> line;
      if (!oracle::classify_widest(c.base, oracle::check_max_assignments, line)) { continue; }
      oracle::solution_t base = oracle::solve(c.base, line, 0);
      bool has_optimum        = base.outcome == oracle::outcome_t::optimal;
      double old_tolerance    = 1e-9 * std::fmax(1., has_optimum ? std::fabs(base.objective) : 0.);
      result_t result         = presolve(c.model, options);
      char where[160];
      std::snprintf(
        where, sizeof(where), "profile %s seed %llu", profile.name, (unsigned long long)seed);
      if (has_optimum) {
        ++optimal;
        double slack = oracle::slack_in_objective(c.model, options.tol);
        for (int k = 0; k < n_steps; ++k) {
          slack_above[k] += slack > steps[k] * old_tolerance;
        }
        if (slack > slack_max) { slack_max = slack; }
        if (slack / old_tolerance > slack_ratio_max) {
          slack_ratio_max = slack / old_tolerance;
          slack_where     = where;
        }
      }
      if (!gprs_check::carries_model(result.status)) { continue; }
      ++carried;
      double rounding = oracle::offset_rounding(result.reduced);
      for (int k = 0; k < n_steps; ++k) {
        rounding_above[k] += rounding > steps[k] * old_tolerance;
        // The models where the allowance is what decides: the optimum is small next to the
        // offset (the terms cancel), so the old relative tolerance did not cover it.
        rounding_small_value[k] += has_optimum && rounding > steps[k] * old_tolerance;
      }
      if (rounding > rounding_max) { rounding_max = rounding; }
      if (has_optimum && rounding / old_tolerance > rounding_ratio_max) {
        rounding_ratio_max = rounding / old_tolerance;
        rounding_where     = where;
      }
    }
  }
  std::printf("models %lld base_optimal %lld with_reduced_model %lld\n",
              (long long)models,
              (long long)optimal,
              (long long)carried);
  std::printf("allowance over the old tolerance, above:");
  for (double s : steps) {
    std::printf(" %g", s);
  }
  std::printf("\nslack_in_objective (models with an optimum):");
  for (int k = 0; k < n_steps; ++k) {
    std::printf(" %lld", (long long)slack_above[k]);
  }
  std::printf(
    "\n  largest %g, largest ratio %g at %s\n", slack_max, slack_ratio_max, slack_where.c_str());
  std::printf("offset_rounding (results with a reduced model):");
  for (int k = 0; k < n_steps; ++k) {
    std::printf(" %lld", (long long)rounding_above[k]);
  }
  std::printf("\n  of them with an optimal base model:");
  for (int k = 0; k < n_steps; ++k) {
    std::printf(" %lld", (long long)rounding_small_value[k]);
  }
  std::printf("\n  largest %g, largest ratio with an optimum %g at %s\n",
              rounding_max,
              rounding_ratio_max,
              rounding_where.c_str());
  return 0;
}
