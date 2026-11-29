// tri_driver: the engine on one model with the options of a campaign seed or edits of them.
// (Copied from the triage of seed 7000069906455, scratchpad/tri_m2c1/triage/tri_driver.cpp, and
// adapted to the campaign tool of commit afffe2113: the switch table of 23 values, more option edits.)
//
//   tri_driver gen <seed> <profile> [--singletons] [--columns] [--probing]
//       prints the base model of the campaign seed in the text form below, and its row scales
//   tri_driver run (--seed <seed> <profile> [--singletons] [--columns] [--probing] | --model <file>)
//                  [option edits, applied in order] [--row-scale <row> <factor>] [--quiet]
//                  [--write-reduced <file>] [--write-model <file>]
//       option edits:
//         --defaults              options_t()            (the start for --model)
//         --variant <seed>        variant(seed) of tools/gprs_fuzz.cpp (the start for --seed)
//         --draw <seed>           draw_switches(seed, ...) on top
//         --pin <name>            one value of the switch table
//         --on <family> / --off <family>          options_t::enabled
//         --sub-on <name> / --sub-off <name>      options_t::sub_enabled
//         --primal-only <0|1> --merge-integers <0|1|2> --dual-integer-pivots <0|1>
//         --alias-scale-limit <x> --probing-balance <x>
//         --max-rounds <n> --max-cascade-passes <n> --bucket-limit <n>
//         --pivot-growth-limit <x> --saved-row-factor <x> --early <0|1>
//         --table <n>             length of the switch table for the next --draw (default: all)
//         --budget <family> <passes> <stall passes> <floor>    options_t::budget of a family (added in the triage of seed 7100182910335)
//       --seed implies "--variant <seed>"; add "--draw <seed>" for --switches.
//
//   tri_driver rate <first seed> <count> <profile> [--singletons] [--columns] [--probing] [option edits]
//       the SAME options (the edits, from options_t(); start with --variant <seed> for those of a
//       seed) on every model of the seeds first .. first + count - 1 of the profile. One line
//       RATE-FAIL per oracle failure: the message, the status, whether the stack has a doubleton
//       alias with a scale or offset that is no integer, by how much the crushed base optimum misses
//       the reduced model, and whether the same options with max_rounds 20 pass. Then the counts.
//
// Model text: "nrows ncols offset", per row "lower upper n (col value)*", per column
// "lower upper cost type" (the form of numeric_defects/design/material, load_rows_first).
// The file holds the base model; --row-scale gives oracle::make_case its row factors.
//
// variant(), draw_switches(), profiles() and the generator options are those of the campaign
// tool: its source is included with main renamed.

#define main gprs_fuzz_main
#include FUZZ_SOURCE
#undef main

#include <fstream>
#include <sstream>

namespace {

double read_number(const std::string& t)
{
  if (t == "inf" || t == "+inf") { return inf; }
  if (t == "-inf") { return -inf; }
  return std::strtod(t.c_str(), nullptr);  // strtod reads hexadecimal doubles as well
}

bool read_model(const char* path, model_t& m)
{
  std::ifstream in(path);
  if (!in) { return false; }
  std::vector<std::string> w;
  std::string t;
  while (in >> t) {
    w.push_back(t);
  }
  size_t at          = 0;
  m.nrows            = std::atoi(w[at++].c_str());
  m.ncols            = std::atoi(w[at++].c_str());
  m.objective_offset = read_number(w[at++]);
  m.row_start.assign(1, 0);
  for (int32_t i = 0; i < m.nrows; ++i) {
    m.row_lower.push_back(read_number(w[at++]));
    m.row_upper.push_back(read_number(w[at++]));
    int32_t n = std::atoi(w[at++].c_str());
    for (int32_t k = 0; k < n; ++k) {
      m.col_index.push_back(std::atoi(w[at++].c_str()));
      m.value.push_back(read_number(w[at++]));
    }
    m.row_start.push_back(m.value.size());
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    m.col_lower.push_back(read_number(w[at++]));
    m.col_upper.push_back(read_number(w[at++]));
    m.cost.push_back(read_number(w[at++]));
    m.col_type.push_back(std::atoi(w[at++].c_str()));
  }
  return at == w.size();
}

std::string number(double v, bool hex)
{
  if (v == inf) { return "inf"; }
  if (v == -inf) { return "-inf"; }
  char buffer[64];
  if (hex && v != std::round(v)) {
    std::snprintf(buffer, sizeof buffer, "%a", v);
  } else {
    std::snprintf(buffer, sizeof buffer, "%.17g", v);
  }
  return buffer;
}

// The text form; numbers that are no integers as hexadecimal doubles when hex is set.
std::string model_text(const model_t& m, bool hex)
{
  std::ostringstream out;
  out << m.nrows << " " << m.ncols << " " << number(m.objective_offset, hex) << "\n";
  for (int32_t i = 0; i < m.nrows; ++i) {
    out << number(m.row_lower[i], hex) << " " << number(m.row_upper[i], hex) << " "
        << (m.row_start[i + 1] - m.row_start[i]);
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      out << " " << m.col_index[e] << " " << number(m.value[e], hex);
    }
    out << "\n";
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    out << number(m.col_lower[j], hex) << " " << number(m.col_upper[j], hex) << " "
        << number(m.cost[j], hex) << " " << (int)m.col_type[j] << "\n";
  }
  return out.str();
}

void print_model(const char* title, const model_t& m, const std::vector<int32_t>* row_origin,
                 const std::vector<int32_t>* col_origin)
{
  std::printf("%s: %d rows, %d columns, %lld nonzeros, offset %.17g (%a)\n", title, m.nrows,
              m.ncols, (long long)m.nnz(), m.objective_offset, m.objective_offset);
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::printf("  row %d", i);
    if (row_origin) { std::printf(" (model row %d)", (*row_origin)[i]); }
    std::printf(": %.17g (%a) <=", m.row_lower[i], m.row_lower[i]);
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      int32_t j = m.col_index[e];
      std::printf(" %+.17g (%a) y%d", m.value[e], m.value[e], j);
    }
    std::printf(" <= %.17g (%a)\n", m.row_upper[i], m.row_upper[i]);
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::printf("  col %d", j);
    if (col_origin) { std::printf(" (model x%d)", (*col_origin)[j]); }
    std::printf(" %s: [%.17g (%a), %.17g (%a)] cost %.17g (%a)\n", m.col_type[j] ? "int" : "cont",
                m.col_lower[j], m.col_lower[j], m.col_upper[j], m.col_upper[j], m.cost[j],
                m.cost[j]);
  }
}

void print_options(const options_t& o, const std::string& drawn)
{
  options_t d;
  std::printf("OPTIONS (differences from options_t() are marked *)\n  enabled:");
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s=%d%s", rule_name(r), (int)o.enabled[r], o.enabled[r] != d.enabled[r] ? "*" : "");
  }
  std::printf("\n  sub_enabled:");
  for (int32_t s = 0; s < sub_rule::count; ++s) {
    std::printf(" %s=%d%s", sub_rule_name(s), (int)o.sub_enabled[s],
                o.sub_enabled[s] != d.sub_enabled[s] ? "*" : "");
  }
  std::printf("\n  primal_only=%d%s merge_integers=%d%s dual_integer_pivots=%d%s primal_projections=%d%s\n",
              (int)o.primal_only, o.primal_only != d.primal_only ? "*" : "", (int)o.merge_integers,
              o.merge_integers != d.merge_integers ? "*" : "", (int)o.dual_integer_pivots,
              o.dual_integer_pivots != d.dual_integer_pivots ? "*" : "", (int)o.primal_projections,
              o.primal_projections != d.primal_projections ? "*" : "");
  std::printf("  alias_scale_limit=%g%s probing_balance=%g%s probing_slack=%g max_rounds=%d "
              "max_cascade_passes=%d parallel_bucket_limit=%d\n",
              o.alias_scale_limit, o.alias_scale_limit != d.alias_scale_limit ? "*" : "",
              o.probing_balance, o.probing_balance != d.probing_balance ? "*" : "", o.probing_slack,
              o.max_rounds, o.max_cascade_passes, o.parallel_bucket_limit);
  std::printf("  rebuild_dead_fraction=%g rebuild_fixed_fraction=%g pivot_growth_limit=%g "
              "saved_row_factor=%g growth_ratio=%d singleton_order=%d interval_start=%d "
              "interval_order=%d forcing_rounding_units=%g side_guard_scale=%g "
              "singleton_cols_early=%d zero_cost_one_sided=%d zero_cost_whole_row=%d\n",
              o.rebuild_dead_fraction, o.rebuild_fixed_fraction, o.pivot_growth_limit,
              o.saved_row_factor, (int)o.growth_ratio, (int)o.singleton_order, (int)o.interval_start,
              (int)o.interval_order, o.forcing_rounding_units, o.side_guard_scale,
              (int)o.singleton_cols_early, (int)o.zero_cost_one_sided, (int)o.zero_cost_whole_row);
  std::printf("  tol: feasibility=%g zero=%g cancellation=%g side_error=%g integrality=%g\n",
              o.tol.feasibility, o.tol.zero, o.tol.cancellation, o.tol.side_error, o.tol.integrality);
  std::printf("  budgets:");
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s={%g,%g,%lld}", rule_name(r), o.budget[r].passes, o.budget[r].stall_passes,
                (long long)o.budget[r].floor);
  }
  std::printf("\n  drawn switches:%s\n", drawn.empty() ? " none" : drawn.c_str());
}

void print_point(const char* title, const std::vector<double>& x)
{
  std::printf("%s:", title);
  for (size_t j = 0; j < x.size(); ++j) {
    std::printf(" %.17g", x[j]);
  }
  std::printf("\n");
}

int32_t family_index(const char* name)
{
  for (int32_t r = 0; r < rule::count; ++r) {
    if (!std::strcmp(name, rule_name(r))) { return r; }
  }
  std::fprintf(stderr, "tri_driver: %s is no rule family\n", name);
  std::exit(2);
}

int32_t sub_index(const char* name)
{
  for (int32_t s = 0; s < sub_rule::count; ++s) {
    if (!std::strcmp(name, sub_rule_name(s))) { return s; }
  }
  std::fprintf(stderr, "tri_driver: %s is no reduction\n", name);
  std::exit(2);
}

const char* outcome_name(oracle::outcome_t o)
{
  return o == oracle::outcome_t::optimal ? "optimal"
         : o == oracle::outcome_t::infeasible ? "infeasible" : "unbounded";
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::fprintf(stderr, "usage: see the head of tri_driver.cpp\n");
    return 2;
  }
  std::string mode = argv[1];
  bool singletons = false, columns = false, probing = false, quiet = false;
  bool has_seed = false;
  uint64_t seed = 0;
  const char* profile_name = nullptr;
  const char* model_path   = nullptr;
  const char* write_reduced = nullptr;
  const char* write_model   = nullptr;
  std::vector<std::pair<int32_t, double>> row_scales;
  int i = 2;
  uint64_t rate_count = 0;
  if (mode == "gen") {
    seed         = std::strtoull(argv[i++], nullptr, 10);
    profile_name = argv[i++];
    has_seed     = true;
  }
  if (mode == "rate") {
    seed         = std::strtoull(argv[i++], nullptr, 10);
    rate_count   = std::strtoull(argv[i++], nullptr, 10);
    profile_name = argv[i++];
    has_seed     = true;
  }
  // First pass: where the model comes from.
  for (int k = i; k < argc; ++k) {
    if (!std::strcmp(argv[k], "--singletons")) { singletons = true; }
    if (!std::strcmp(argv[k], "--columns")) { columns = true; }
    if (!std::strcmp(argv[k], "--probing")) { probing = true; }
    if (!std::strcmp(argv[k], "--quiet")) { quiet = true; }
    if (!std::strcmp(argv[k], "--seed") && k + 2 < argc) {
      seed         = std::strtoull(argv[k + 1], nullptr, 10);
      profile_name = argv[k + 2];
      has_seed     = true;
    }
    if (!std::strcmp(argv[k], "--model") && k + 1 < argc) { model_path = argv[k + 1]; }
    if (!std::strcmp(argv[k], "--write-reduced") && k + 1 < argc) { write_reduced = argv[k + 1]; }
    if (!std::strcmp(argv[k], "--write-model") && k + 1 < argc) { write_model = argv[k + 1]; }
    if (!std::strcmp(argv[k], "--row-scale") && k + 2 < argc) {
      row_scales.push_back({std::atoi(argv[k + 1]), std::atof(argv[k + 2])});
    }
  }
  case_t c;
  if (has_seed) {
    bool found = false;
    for (const profile_t& profile : profiles()) {
      if (std::strcmp(profile_name, profile.name)) { continue; }
      found = true;
      generator_options_t generator = columns ? with_columns(profile.options) : profile.options;
      if (probing) { generator = with_probing(generator, false); }
      c = oracle::generate(seed, generator);
      if (singletons) { c = add_singletons(c, seed, profile.options); }
    }
    if (!found) {
      std::fprintf(stderr, "tri_driver: %s is no profile (or one of the scale profiles)\n", profile_name);
      return 2;
    }
  } else if (model_path) {
    model_t base;
    if (!read_model(model_path, base) || !well_formed(base)) {
      std::fprintf(stderr, "tri_driver: cannot read %s as a well-formed model\n", model_path);
      return 2;
    }
    std::vector<double> rs(base.nrows, 1.), cs(base.ncols, 1.);
    for (auto& p : row_scales) {
      rs[p.first] = p.second;
    }
    c = oracle::make_case(base, rs, cs);
  } else {
    std::fprintf(stderr, "tri_driver: --seed or --model\n");
    return 2;
  }
  if (mode == "gen") {
    std::printf("%s", model_text(c.base, false).c_str());
    std::printf("# row scales:");
    for (double f : c.row_scale) {
      std::printf(" %.17g", f);
    }
    std::printf("\n# column scales:");
    for (double f : c.col_scale) {
      std::printf(" %.17g", f);
    }
    std::printf("\n");
    return 0;
  }

  // Second pass: the options, edits in order.
  options_t options = has_seed && mode != "rate" ? variant(seed) : options_t();
  std::vector<uint8_t> drawn(switch_count + gprs_tools::pinned_only_count, 0);
  int32_t table = switch_count;
  for (int k = i; k < argc; ++k) {
    const char* a = argv[k];
    auto next     = [&]() { return argv[++k]; };
    if (!std::strcmp(a, "--defaults")) {
      options = options_t();
      drawn.assign(switch_count + gprs_tools::pinned_only_count, 0);
    } else if (!std::strcmp(a, "--variant")) {
      options = variant(std::strtoull(next(), nullptr, 10));
      drawn.assign(switch_count + gprs_tools::pinned_only_count, 0);
    } else if (!std::strcmp(a, "--draw")) {
      gprs_tools::draw_switches(std::strtoull(next(), nullptr, 10), table, options, drawn);
    } else if (!std::strcmp(a, "--pin")) {
      const char* name = next();
      bool found       = false;
      int32_t s = gprs_tools::switch_index(name);
      if (s >= 0) {
        switch_value(s).set(options);
        drawn[s] = 1;
        found    = true;
      }
      if (!found) {
        std::fprintf(stderr, "tri_driver: %s is no switch value\n", name);
        return 2;
      }
    } else if (!std::strcmp(a, "--on")) {
      options.enabled[family_index(next())] = true;
    } else if (!std::strcmp(a, "--off")) {
      options.enabled[family_index(next())] = false;
    } else if (!std::strcmp(a, "--sub-on")) {
      options.sub_enabled[sub_index(next())] = true;
    } else if (!std::strcmp(a, "--sub-off")) {
      options.sub_enabled[sub_index(next())] = false;
    } else if (!std::strcmp(a, "--primal-only")) {
      options.primal_only = std::atoi(next()) != 0;
    } else if (!std::strcmp(a, "--merge-integers")) {
      options.merge_integers = (merge_integers_t)std::atoi(next());
    } else if (!std::strcmp(a, "--dual-integer-pivots")) {
      options.dual_integer_pivots = std::atoi(next()) != 0;
    } else if (!std::strcmp(a, "--alias-scale-limit")) {
      options.alias_scale_limit = std::atof(next());
    } else if (!std::strcmp(a, "--probing-balance")) {
      options.probing_balance = std::atof(next());
    } else if (!std::strcmp(a, "--max-rounds")) {
      options.max_rounds = std::atoi(next());
    } else if (!std::strcmp(a, "--max-cascade-passes")) {
      options.max_cascade_passes = std::atoi(next());
    } else if (!std::strcmp(a, "--bucket-limit")) {
      options.parallel_bucket_limit = std::atoi(next());
    } else if (!std::strcmp(a, "--pivot-growth-limit")) {
      options.pivot_growth_limit = std::atof(next());
    } else if (!std::strcmp(a, "--saved-row-factor")) {
      options.saved_row_factor = std::atof(next());
    } else if (!std::strcmp(a, "--early")) {
      options.singleton_cols_early = std::atoi(next()) != 0;
    } else if (!std::strcmp(a, "--budget")) {
      // (added for the triage of seed 7100182910335) --budget <family> <passes> <stall passes> <floor>
      int32_t f                     = family_index(next());
      options.budget[f].passes      = std::atof(next());
      options.budget[f].stall_passes = std::atof(next());
      options.budget[f].floor       = std::atoll(next());
    } else if (!std::strcmp(a, "--table")) {
      table = std::atoi(next());
    } else if (!std::strcmp(a, "--seed") || !std::strcmp(a, "--row-scale")) {
      k += 2;
    } else if (!std::strcmp(a, "--model") || !std::strcmp(a, "--write-reduced") ||
               !std::strcmp(a, "--write-model")) {
      k += 1;
    } else if (!std::strcmp(a, "--singletons") || !std::strcmp(a, "--columns") ||
               !std::strcmp(a, "--probing") || !std::strcmp(a, "--quiet")) {
    } else {
      std::fprintf(stderr, "tri_driver: unknown argument %s\n", a);
      return 2;
    }
  }
  std::string names;
  for (int32_t s = 0; s < switch_count + gprs_tools::pinned_only_count; ++s) {
    if (drawn[s]) { names += std::string(" ") + switch_value(s).name; }
  }

  options.phase_hashes = false;
  if (mode == "rate") {
    const char* kind_message = "the reduced model is infeasible, the base model is optimal";
    std::vector<profile_t> all = profiles();
    const profile_t* prof      = nullptr;
    for (const profile_t& p : all) {
      if (!std::strcmp(profile_name, p.name)) { prof = &p; }
    }
    generator_options_t generator = columns ? with_columns(prof->options) : prof->options;
    if (probing) { generator = with_probing(generator, false); }
    options_t more_rounds = options;
    more_rounds.max_rounds = 20;
    int64_t models = 0, failures = 0, with_message = 0, of_kind = 0, reduced_results = 0;
    int64_t findings[rule::count] = {};
    for (uint64_t s = seed; s < seed + rate_count; ++s) {
      case_t cc = oracle::generate(s, generator);
      if (singletons) { cc = add_singletons(cc, s, prof->options); }
      result_t r  = presolve(cc.model, options);
      verdict_t v = oracle::check_result(cc, options, r);
      ++models;
      reduced_results += r.status == status_t::reduced;
      for (int32_t f = 0; f < rule::count; ++f) {
        findings[f] += r.stats[f].findings;
      }
      if (v.ok) { continue; }
      ++failures;
      bool message = v.message == kind_message;
      with_message += message;
      bool fraction = false;
      for (const alias_record_t& a : r.postsolve.aliases) {
        if (a.origin == alias_origin_t::doubleton &&
            (a.scale != std::round(a.scale) || a.offset != std::round(a.offset))) {
          fraction = true;
        }
      }
      double miss = -1.;
      std::vector<uint8_t> line;
      if (gprs_check::carries_model(r.status) &&
          oracle::classify_widest(cc.base, oracle::check_max_assignments, line)) {
        oracle::solution_t base = oracle::solve(cc.base, line, oracle::checked_points);
        if (base.outcome == oracle::outcome_t::optimal) {
          std::vector<double> x(base.x.size()), y;
          for (size_t j = 0; j < x.size(); ++j) {
            x[j] = base.x[j] / cc.col_scale[j];
          }
          r.postsolve.crush(x, y);
          point_check_t in_reduced = check_point(r.reduced, y);
          miss = std::fmax(in_reduced.row_violation, in_reduced.bound_violation);
        }
      }
      result_t r2  = presolve(cc.model, more_rounds);
      verdict_t v2 = oracle::check_result(cc, more_rounds, r2);
      bool kind    = message && r.status == status_t::reduced && fraction && miss > 0. && miss < 1e-6 && v2.ok;
      of_kind += kind;
      std::printf("RATE-FAIL seed %llu: %s | status %s rounds %d | fractional doubleton alias %d | crushed "
                  "optimum misses the reduced model by %.17g | max_rounds 20: %s | %s | row scales",
                  (unsigned long long)s, v.message.c_str(), status_name(r.status), r.rounds, (int)fraction,
                  miss, v2.ok ? "ok" : v2.message.c_str(), kind ? "THIS KIND" : "other");
      for (double f : cc.row_scale) {
        std::printf(" %.17g", f);
      }
      std::printf("\n");
      std::fflush(stdout);
    }
    std::printf("rate: first %llu models %lld reduced %lld failures %lld with the message %lld of this kind %lld | findings",
                (unsigned long long)seed, (long long)models, (long long)reduced_results, (long long)failures,
                (long long)with_message, (long long)of_kind);
    for (int32_t f = 0; f < rule::count; ++f) {
      std::printf(" %s %lld", rule_name(f), (long long)findings[f]);
    }
    std::printf("\n");
    return failures ? 1 : 0;
  }
  result_t result      = presolve(c.model, options);
  verdict_t v          = oracle::check_result(c, options, result);

  if (write_model) {
    std::ofstream out(write_model);
    out << model_text(c.model, true);
  }
  if (write_reduced && gprs_check::carries_model(result.status)) {
    std::ofstream out(write_reduced);
    out << model_text(result.reduced, true);
  }

  if (quiet) {
    std::printf("status %s oracle %s%s%s | findings", status_name(result.status), v.ok ? "ok" : "FAIL",
                v.ok ? "" : ": ", v.ok ? "" : v.message.c_str());
    for (int32_t r = 0; r < rule::count; ++r) {
      std::printf(" %s %lld", rule_name(r), (long long)result.stats[r].findings);
    }
    std::printf(" | reduced %d x %d nnz %lld\n", result.reduced.nrows, result.reduced.ncols,
                (long long)result.reduced.nnz());
    return v.ok ? 0 : 1;
  }

  print_options(options, names);
  print_model("MODEL (what presolve() gets)", c.model, nullptr, nullptr);
  std::printf("  row scales:");
  for (double f : c.row_scale) {
    std::printf(" %.17g", f);
  }
  std::printf("\n");
  std::printf("RESULT: status %s, rounds %d, explicit rounds %d, rebuilds %d, fixed_point %d, "
              "dual_findings %lld, start findings %lld\n",
              status_name(result.status), result.rounds, result.explicit_rounds, result.rebuilds,
              (int)result.fixed_point, (long long)result.dual_findings,
              (long long)result.start.findings);
  std::printf("  findings (calls):");
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s %lld (%lld)", rule_name(r), (long long)result.stats[r].findings,
                (long long)result.stats[r].calls);
  }
  std::printf("\n");
  if (gprs_check::carries_model(result.status)) {
    print_model("REDUCED MODEL", result.reduced, &result.postsolve.row_origin,
                &result.postsolve.col_origin);
  }
  const postsolve_t& ps = result.postsolve;
  std::printf("RECORDS in order (%zu)\n", ps.order.size());
  size_t at[5] = {};
  for (size_t k = 0; k < ps.order.size(); ++k) {
    switch (ps.order[k]) {
      case record_kind_t::fixed_col: {
        const fixed_col_record_t& r = ps.fixed_cols[at[0]++];
        std::printf("  [%zu] fixed x%d = %.17g (%a)\n", k, r.col, r.value, r.value);
        break;
      }
      case record_kind_t::alias: {
        const alias_record_t& r = ps.aliases[at[1]++];
        std::printf("  [%zu] alias x%d = %.17g (%a) * x%d + %.17g (%a), row %d, origin %s\n", k,
                    r.col, r.scale, r.scale, r.rep, r.offset, r.offset, r.row,
                    r.origin == alias_origin_t::doubleton ? "doubleton"
                    : r.origin == alias_origin_t::probing ? "probing" : "lock");
        break;
      }
      case record_kind_t::parallel_row: {
        const parallel_row_record_t& r = ps.parallel_rows[at[2]++];
        std::printf("  [%zu] parallel row %d = %.17g (%a) * row %d\n", k, r.removed_row, r.ratio,
                    r.ratio, r.kept_row);
        break;
      }
      case record_kind_t::row_addition: {
        const row_addition_record_t& r = ps.row_additions[at[3]++];
        std::printf("  [%zu] row %d -= %.17g (%a) * row %d\n", k, r.row, r.factor, r.factor,
                    r.equation_row);
        break;
      }
      case record_kind_t::col_from_rows: {
        const col_from_rows_record_t& r = ps.col_from_rows[at[4]++];
        std::printf("  [%zu] col_from_rows kind %d dual %d: cols", k, (int)r.kind, (int)r.dual);
        for (int32_t q = r.cols_begin; q < r.cols_end; ++q) {
          std::printf(" x%d [%.17g, %.17g] prefer %.17g", ps.record_cols[q].col,
                      ps.record_cols[q].lower, ps.record_cols[q].upper, ps.record_cols[q].prefer);
        }
        for (int32_t q = r.rows_begin; q < r.rows_end; ++q) {
          const saved_row_t& s = ps.saved_rows[q];
          std::printf("; saved row %d: %.17g (%a) <=", s.row, s.lower, s.lower);
          for (int64_t e = s.begin; e < s.end; ++e) {
            std::printf(" %+.17g x%d", ps.saved_entries.value[e], ps.saved_entries.col[e]);
          }
          std::printf(" <= %.17g (%a)", s.upper, s.upper);
        }
        std::printf("; coefficients from %lld\n", (long long)r.coefficients);
        break;
      }
    }
  }

  std::printf("ORACLE: %s%s%s\n", v.ok ? "ok" : "FAIL", v.ok ? "" : ": ", v.message.c_str());
  std::vector<uint8_t> line;
  if (oracle::classify_widest(c.base, oracle::check_max_assignments, line)) {
    oracle::solution_t base = oracle::solve(c.base, line, oracle::checked_points);
    std::printf("  base model: %s", outcome_name(base.outcome));
    if (base.outcome == oracle::outcome_t::optimal) {
      std::printf(", objective %.17g\n", base.objective);
      print_point("  base optimal point (base columns)", base.x);
      std::vector<double> x(base.x.size()), y;
      for (size_t j = 0; j < x.size(); ++j) {
        x[j] = base.x[j] / c.col_scale[j];
      }
      point_check_t in_model = check_point(c.model, x);
      std::printf("  in the model: row violation %.17g, bound violation %.17g, objective %.17g\n",
                  in_model.row_violation, in_model.bound_violation, in_model.objective);
      if (gprs_check::carries_model(result.status)) {
        ps.crush(x, y);
        print_point("  crushed (reduced columns)", y);
        point_check_t in_reduced = check_point(result.reduced, y);
        std::printf("  in the reduced model: row violation %.17g, bound violation %.17g, "
                    "integrality %.17g, objective %.17g\n",
                    in_reduced.row_violation, in_reduced.bound_violation,
                    in_reduced.integrality_violation, in_reduced.objective);
        std::vector<double> back;
        ps.postsolve(y, back);
        print_point("  postsolved again (model columns)", back);
        point_check_t again = check_point(c.model, back);
        std::printf("  postsolved point in the model: row violation %.17g, bound violation %.17g, "
                    "integrality %.17g, objective %.17g\n",
                    again.row_violation, again.bound_violation, again.integrality_violation,
                    again.objective);
      }
    } else {
      std::printf("\n");
    }
  } else {
    std::printf("  base model: outside the oracle class\n");
  }
  if (gprs_check::carries_model(result.status)) {
    model_t in_class;
    std::vector<uint8_t> rline;
    if (well_formed(result.reduced) &&
        oracle::into_class(result.reduced, oracle::check_max_assignments, in_class, rline)) {
      oracle::solution_t red = oracle::solve(in_class, rline, oracle::checked_points);
      std::printf("  reduced model (oracle, solve_tolerance %g): %s", oracle::solve_tolerance,
                  outcome_name(red.outcome));
      if (red.outcome == oracle::outcome_t::optimal) {
        std::printf(", objective %.17g\n", red.objective);
        print_point("  reduced optimal point", red.x);
      } else {
        std::printf("\n");
      }
    } else {
      std::printf("  reduced model: outside the oracle class\n");
    }
  }
  return v.ok ? 0 : 1;
}
