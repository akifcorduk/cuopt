// Verifier's search (own code): models of the project's generator with the knobs of profile
// binary + --columns, optionally with more huge bounds, through the engine at chosen options,
// judged by the project's oracle.
//   vsearch <first seed> <count> <opts: default|norow|norow_primal> <knobs: campaign|huge> [show]
#include "../tests/oracle.hpp"
#include <gprs/presolve.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
using namespace gprs;
int main(int argc, char** argv)
{
  if (argc < 5) { return 2; }
  uint64_t first = std::strtoull(argv[1], nullptr, 10), count = std::strtoull(argv[2], nullptr, 10);
  std::string om = argv[3], km = argv[4];
  int show = argc > 5 ? std::atoi(argv[5]) : 0;
  oracle::generator_options_t g;
  g.max_width = 1; g.max_side = 6; g.max_coefficient = 4; g.max_line_cols = 1;
  g.p_common_factor = 0.4; g.p_fixed_col = 0.05;                       // profile binary
  g.p_singleton_col = 0.5; g.p_singleton_line = 0.7; g.p_singleton_zero_cost = 0.5;
  g.max_singleton_cols = 4; g.max_row_singletons = 2; g.p_forcing_col = 0.5;  // --columns
  if (km == "huge") {
    g.p_huge_bound = 0.9; g.p_infinite_bound = 0.35; g.p_continuous = 0.9; g.max_line_cols = 2;
    g.p_equation = 0.4; g.p_singleton_col = 0.2; g.p_forcing_col = 0.1;
  }
  options_t o;
  if (om == "norow" || om == "norow_primal") { o.enabled[rule::row_rules] = false; }
  if (om == "norow_primal") { o.primal_only = true; }
  uint64_t models = 0, failures = 0, lost = 0;
  std::map<std::string, uint64_t> kinds;
  for (uint64_t seed = first; seed < first + count; ++seed) {
    oracle::case_t c = oracle::generate(seed, g);
    if (km == "huge") {
      // every huge finite bound of a continuous column goes to 3e19 (the window of this failure)
      bool scaled = false;
      for (double s : c.row_scale) { scaled = scaled || s != 1.; }
      for (double s : c.col_scale) { scaled = scaled || s != 1.; }
      if (scaled) { continue; }
      model_t m = c.base;
      for (int32_t j = 0; j < m.ncols; ++j) {
        if (m.col_type[j]) { continue; }
        if (std::isfinite(m.col_upper[j]) && m.col_upper[j] >= 1e7) { m.col_upper[j] = 3e19; }
        if (std::isfinite(m.col_lower[j]) && m.col_lower[j] <= -1e7) { m.col_lower[j] = -3e19; }
      }
      c = oracle::make_case(m, {}, {});
    }
    result_t r          = presolve(c.model, o);
    oracle::verdict_t v = oracle::check_result(c, o, r);
    ++models;
    if (v.ok) { continue; }
    ++failures;
    std::string kind = v.message.substr(0, 28);
    ++kinds[kind];
    bool is_lost = v.message.find("the reduced optimum") != std::string::npos;
    lost += is_lost;
    if ((int)failures <= show || (is_lost && (int)lost <= show)) {
      std::printf("FAIL seed %llu status %s: %s\n%s\n", (unsigned long long)seed, status_name(r.status),
                  v.message.c_str(), oracle::to_code(c).c_str());
    } else {
      std::printf("FAIL seed %llu status %s: %s\n", (unsigned long long)seed, status_name(r.status), v.message.c_str());
    }
  }
  std::printf("models %llu failures %llu lost_optimum_messages %llu\n", (unsigned long long)models,
              (unsigned long long)failures, (unsigned long long)lost);
  for (auto& k : kinds) std::printf("  %llu x %s...\n", (unsigned long long)k.second, k.first.c_str());
  return 0;
}
