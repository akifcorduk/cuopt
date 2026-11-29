// vdriver: the verifier's own driver (not the triage's).
//   vdriver (--seed S [--probing] [--columns] | --model FILE) [options] [--dump FILE] [--quiet]
// options:
//   --variant S        options_t of variant(S) of tools/gprs_fuzz.cpp (copied below)
//   --draw S           then the draw of the switch table (draw_switches) for seed S
//   --set name=value   max_rounds, max_cascade_passes, parallel_bucket_limit, pivot_growth_limit,
//                      saved_row_factor, early, primal_only, alias_scale_limit, feasibility
//   --off family       switch a rule family off
// Output: the case, the options, the result (all doubles as %.17g and %a), the records, the oracle
// verdict, the base optimum crushed and the reduced points postsolved.
// Model file: tokens
//   nrows ncols / row_start (nrows+1) / col_index / value / row_lower / row_upper / col_lower /
//   col_upper / cost / col_type / objective_offset / row_scale (nrows) / col_scale (ncols)

#include "switch_values.hpp"

#include "../tests/oracle.hpp" // via -I tools

#include <gprs/presolve.hpp>

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace gprs;
using oracle::case_t;
using oracle::generator_options_t;

namespace {

// Copied from tools/gprs_fuzz.cpp (archive of afffe2113), profile parallel_scale.
generator_options_t parallel_scale_profile()
{
  generator_options_t o;
  o.p_parallel_row   = 0.5;
  o.p_parallel_scale = 0.8;
  o.p_scaled         = 0.;
  o.p_equation       = 0.3;
  o.p_ranged_row     = 0.3;
  o.max_rows         = 7;
  return o;
}

generator_options_t with_columns(generator_options_t o)
{
  o.p_singleton_col       = std::fmax(o.p_singleton_col, 0.5);
  o.p_singleton_line      = 0.7;
  o.p_singleton_zero_cost = 0.5;
  o.max_singleton_cols    = 4;
  o.max_row_singletons    = 2;
  o.p_forcing_col         = 0.5;
  return o;
}

generator_options_t with_probing(generator_options_t o)
{
  o.p_probing_row    = 0.7;
  o.max_probing_rows = 3;
  o.probing_wide     = false;
  return o;
}

options_t variant(uint64_t seed)
{
  options_t o;
  uint64_t v = seed % 10, w = seed / 10;
  switch (v) {
    case 3: o.primal_only = true; break;
    case 4: {
      uint64_t pick = w % (rule::count + sub_rule::count);
      if (pick < rule::count) {
        o.enabled[pick] = false;
      } else {
        o.sub_enabled[pick - rule::count] = false;
      }
      break;
    }
    case 5: {
      oracle::rng_t rng(w);
      for (int32_t r = 0; r < rule::count; ++r) {
        o.enabled[r] = rng.chance(0.75);
      }
      for (int32_t s = 0; s < sub_rule::count; ++s) {
        o.sub_enabled[s] = rng.chance(0.75);
      }
      o.primal_only    = rng.chance(0.5);
      o.merge_integers = (merge_integers_t)rng.uniform(0, 2);
      break;
    }
    case 6:
      o.rebuild_dead_fraction  = 0.;
      o.rebuild_fixed_fraction = 0.;
      break;
    case 7:
      o.rebuild_dead_fraction  = 2.;
      o.rebuild_fixed_fraction = 2.;
      break;
    case 8:
      for (budget_t& b : o.budget) {
        b = (w & 1) ? budget_t{0.25, 0.125, 0} : budget_t{0., 0., 20};
      }
      break;
    case 9:
      o.max_rounds            = 1 + (w & 1);
      o.max_cascade_passes    = 1 + ((w >> 1) & 1);
      o.parallel_bucket_limit = 1;
      if ((w >> 2) & 1) {
        o.pivot_growth_limit = 1.;
        o.saved_row_factor   = 0.;
      }
      break;
    default: break;
  }
  uint64_t probing = (seed * 0xd6e8feb86659fd93ull) >> 61;
  if (probing == 0) { o.alias_scale_limit = 2.; }
  if (probing == 1) { o.alias_scale_limit = 1e8; }
  if (probing == 2) { o.probing_balance = 2.; }
  return o;
}

void num(const char* label, double v) { std::printf("%s%.17g (%a)", label, v, v); }

void print_model(const char* title, const model_t& m)
{
  std::printf("%s: %d rows, %d columns, %lld nonzeros, offset ", title, m.nrows, m.ncols,
              (long long)m.nnz());
  num("", m.objective_offset);
  std::printf("\n");
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::printf("  row %d: ", i);
    num("", m.row_lower[i]);
    std::printf(" <=");
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      std::printf(" [x%d * ", m.col_index[e]);
      num("", m.value[e]);
      std::printf("]");
    }
    std::printf(" <= ");
    num("", m.row_upper[i]);
    std::printf("\n");
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::printf("  col %d: %s ", j, m.col_type[j] ? "int" : "cont");
    num("[", m.col_lower[j]);
    num(", ", m.col_upper[j]);
    num("] cost ", m.cost[j]);
    std::printf("\n");
  }
}

void print_point(const char* title, const std::vector<double>& x)
{
  std::printf("%s (", title);
  for (size_t j = 0; j < x.size(); ++j) {
    std::printf("%s%.17g", j ? ", " : "", x[j]);
  }
  std::printf(")");
}

std::vector<double> read_numbers(std::ifstream& in, int64_t n)
{
  std::vector<double> v(n);
  for (int64_t k = 0; k < n; ++k) {
    std::string token;
    in >> token;
    v[k] = std::strtod(token.c_str(), nullptr);
  }
  return v;
}

case_t read_case(const char* path)
{
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", path);
    std::exit(2);
  }
  model_t b;
  in >> b.nrows >> b.ncols;
  b.row_start.resize(b.nrows + 1);
  for (int64_t& s : b.row_start) {
    in >> s;
  }
  int64_t nnz = b.row_start[b.nrows];
  b.col_index.resize(nnz);
  for (int32_t& j : b.col_index) {
    in >> j;
  }
  b.value     = read_numbers(in, nnz);
  b.row_lower = read_numbers(in, b.nrows);
  b.row_upper = read_numbers(in, b.nrows);
  b.col_lower = read_numbers(in, b.ncols);
  b.col_upper = read_numbers(in, b.ncols);
  b.cost      = read_numbers(in, b.ncols);
  b.col_type.resize(b.ncols);
  for (uint8_t& t : b.col_type) {
    int v;
    in >> v;
    t = v;
  }
  b.objective_offset           = read_numbers(in, 1)[0];
  std::vector<double> row_scale = read_numbers(in, b.nrows);
  std::vector<double> col_scale = read_numbers(in, b.ncols);
  if (!in) {
    std::fprintf(stderr, "short model file %s\n", path);
    std::exit(2);
  }
  return oracle::make_case(b, row_scale, col_scale);
}

void write_case(const char* path, const case_t& c)
{
  FILE* f          = std::fopen(path, "w");
  const model_t& b = c.base;
  std::fprintf(f, "%d %d\n", b.nrows, b.ncols);
  for (int64_t s : b.row_start) {
    std::fprintf(f, "%lld ", (long long)s);
  }
  std::fprintf(f, "\n");
  for (int32_t j : b.col_index) {
    std::fprintf(f, "%d ", j);
  }
  std::fprintf(f, "\n");
  auto line = [&](const std::vector<double>& v) {
    for (double x : v) {
      std::fprintf(f, "%.17g ", x);
    }
    std::fprintf(f, "\n");
  };
  line(b.value);
  line(b.row_lower);
  line(b.row_upper);
  line(b.col_lower);
  line(b.col_upper);
  line(b.cost);
  for (uint8_t t : b.col_type) {
    std::fprintf(f, "%d ", (int)t);
  }
  std::fprintf(f, "\n%.17g\n", b.objective_offset);
  line(c.row_scale);
  line(c.col_scale);
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv)
{
  bool has_seed = false, probing = false, columns = false, quiet = false;
  uint64_t seed       = 0;
  const char* path    = nullptr;
  const char* dump    = nullptr;
  options_t options;
  std::vector<std::string> drawn_names;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next     = [&]() -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--seed") {
      seed     = std::strtoull(next(), nullptr, 10);
      has_seed = true;
    } else if (a == "--probing") {
      probing = true;
    } else if (a == "--columns") {
      columns = true;
    } else if (a == "--model") {
      path = next();
    } else if (a == "--dump") {
      dump = next();
    } else if (a == "--quiet") {
      quiet = true;
    } else if (a == "--variant") {
      options = variant(std::strtoull(next(), nullptr, 10));
    } else if (a == "--draw") {
      std::vector<uint8_t> drawn;
      gprs_tools::draw_switches(
        std::strtoull(next(), nullptr, 10), gprs_tools::switch_count, options, drawn);
      for (int32_t k = 0; k < gprs_tools::switch_count; ++k) {
        if (drawn[k]) { drawn_names.push_back(gprs_tools::switch_values[k].name); }
      }
    } else if (a == "--off") {
      const char* name = next();
      bool found       = false;
      for (int32_t r = 0; r < rule::count; ++r) {
        if (!std::strcmp(name, rule_name(r))) {
          options.enabled[r] = false;
          found              = true;
        }
      }
      if (!found) {
        std::fprintf(stderr, "%s is no family\n", name);
        return 2;
      }
    } else if (a == "--set") {
      std::string kv = next();
      size_t eq      = kv.find('=');
      std::string k  = kv.substr(0, eq);
      double v       = std::strtod(kv.c_str() + eq + 1, nullptr);
      if (k == "max_rounds") {
        options.max_rounds = (int32_t)v;
      } else if (k == "max_cascade_passes") {
        options.max_cascade_passes = (int32_t)v;
      } else if (k == "parallel_bucket_limit") {
        options.parallel_bucket_limit = (int32_t)v;
      } else if (k == "pivot_growth_limit") {
        options.pivot_growth_limit = v;
      } else if (k == "saved_row_factor") {
        options.saved_row_factor = v;
      } else if (k == "early") {
        options.singleton_cols_early = v != 0.;
      } else if (k == "primal_only") {
        options.primal_only = v != 0.;
      } else if (k == "alias_scale_limit") {
        options.alias_scale_limit = v;
      } else if (k == "feasibility") {
        options.tol.feasibility = v;
      } else if (k == "rebuild") {
        options.rebuild_dead_fraction  = v;
        options.rebuild_fixed_fraction = v;
      } else {
        std::fprintf(stderr, "unknown setting %s\n", k.c_str());
        return 2;
      }
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  case_t c;
  if (path) {
    c = read_case(path);
  } else if (has_seed) {
    generator_options_t g = parallel_scale_profile();
    if (columns) { g = with_columns(g); }
    if (probing) { g = with_probing(g); }
    c = oracle::generate(seed, g);
  } else {
    std::fprintf(stderr, "no model\n");
    return 2;
  }
  if (dump) { write_case(dump, c); }
  if (!well_formed(c.model)) {
    std::printf("RESULT not_well_formed\n");
    return 3;
  }

  std::printf("OPTIONS max_rounds %d max_cascade_passes %d parallel_bucket_limit %d "
              "pivot_growth_limit %g saved_row_factor %g early %d primal_only %d "
              "alias_scale_limit %g probing_balance %g probing_slack %g merge_integers %d "
              "rebuild %g %g feas %g zero %g canc %g | enabled",
              options.max_rounds, options.max_cascade_passes, options.parallel_bucket_limit,
              options.pivot_growth_limit, options.saved_row_factor,
              (int)options.singleton_cols_early, (int)options.primal_only,
              options.alias_scale_limit, options.probing_balance, options.probing_slack,
              (int)options.merge_integers, options.rebuild_dead_fraction,
              options.rebuild_fixed_fraction, options.tol.feasibility, options.tol.zero,
              options.tol.cancellation);
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s=%d", rule_name(r), (int)options.enabled[r]);
  }
  std::printf(" | sub");
  for (int32_t s = 0; s < sub_rule::count; ++s) {
    std::printf(" %d", (int)options.sub_enabled[s]);
  }
  std::printf(" | drawn");
  for (const std::string& n : drawn_names) {
    std::printf(" %s", n.c_str());
  }
  std::printf("\n");
  if (!quiet) {
    print_model("BASE", c.base);
    std::printf("ROW_SCALE");
    for (double f : c.row_scale) {
      std::printf(" %.17g", f);
    }
    std::printf("\nCOL_SCALE");
    for (double f : c.col_scale) {
      std::printf(" %.17g", f);
    }
    std::printf("\n");
    print_model("MODEL", c.model);
  }

  result_t result = presolve(c.model, options);
  std::printf("STATUS %s rounds %d fixed_point %d dual_findings %lld | findings",
              status_name(result.status), result.rounds, (int)result.fixed_point,
              (long long)result.dual_findings);
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s %lld", rule_name(r), (long long)result.stats[r].findings);
  }
  std::printf("\n");
  const postsolve_t& ps = result.postsolve;
  bool carries          = result.status == status_t::reduced ||
                 result.status == status_t::reduced_to_empty ||
                 result.status == status_t::unchanged;
  if (carries && !quiet) {
    print_model("REDUCED", result.reduced);
    std::printf("ROW_ORIGIN");
    for (int32_t r : ps.row_origin) {
      std::printf(" %d", r);
    }
    std::printf("\nCOL_ORIGIN");
    for (int32_t r : ps.col_origin) {
      std::printf(" %d", r);
    }
    std::printf("\n");
    size_t nf = 0, na = 0, other = 0;
    for (record_kind_t kind : ps.order) {
      if (kind == record_kind_t::fixed_col) {
        const fixed_col_record_t& r = ps.fixed_cols[nf++];
        std::printf("RECORD fixed x%d = ", r.col);
        num("", r.value);
        std::printf("\n");
      } else if (kind == record_kind_t::alias) {
        const alias_record_t& r = ps.aliases[na++];
        std::printf("RECORD alias x%d = ", r.col);
        num("", r.scale);
        std::printf(" * x%d + ", r.rep);
        num("", r.offset);
        std::printf(" row %d origin %d\n", r.row, (int)r.origin);
      } else {
        ++other;
        std::printf("RECORD other kind %d\n", (int)kind);
      }
    }
  }

  oracle::verdict_t v = oracle::check_result(c, options, result);
  std::printf("ORACLE %s%s%s\n", v.ok ? "ok" : "FAIL", v.ok ? "" : ": ", v.message.c_str());

  // The base optimum, by the oracle's own solver, crushed and tested on the reduced model.
  std::vector<uint8_t> base_line;
  if (carries && oracle::classify_widest(c.base, oracle::check_max_assignments, base_line)) {
    oracle::solution_t base =
      oracle::solve(c.base, base_line, (int32_t)oracle::check_max_assignments);
    std::printf("BASE_OUTCOME %d objective %.17g feasible_assignments %zu\n", (int)base.outcome,
                base.objective, base.feasible.size());
    if (base.outcome == oracle::outcome_t::optimal) {
      std::vector<double> x_model(c.model.ncols), x_red, back;
      for (int32_t j = 0; j < c.model.ncols; ++j) {
        x_model[j] = base.x[j] / c.col_scale[j];
      }
      print_point("BASE_OPT", x_model);
      point_check_t in_model = check_point(c.model, x_model);
      std::printf(" in model: row %.17g bound %.17g int %.17g obj %.17g\n",
                  in_model.row_violation, in_model.bound_violation,
                  in_model.integrality_violation, in_model.objective);
      ps.crush(x_model, x_red);
      print_point("CRUSHED", x_red);
      point_check_t in_red = check_point(result.reduced, x_red);
      std::printf(" in reduced: row %.17g bound %.17g int %.17g obj %.17g\n",
                  in_red.row_violation, in_red.bound_violation, in_red.integrality_violation,
                  in_red.objective);
      ps.postsolve(x_red, back);
      print_point("BACK", back);
      point_check_t again = check_point(c.model, back);
      std::printf(" in model: row %.17g bound %.17g int %.17g obj %.17g\n", again.row_violation,
                  again.bound_violation, again.integrality_violation, again.objective);
    }
  }
  std::printf("RESULT %s %s\n", status_name(result.status), v.ok ? "ok" : "FAIL");
  return v.ok ? 0 : 1;
}
