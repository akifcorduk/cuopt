// Verifier's own driver. Uses the campaign tool's own functions (variant, draw_switches, profiles,
// add_singletons) by including its source with main renamed.
//
// vdrv seed <seed> <profile> [gen flags: --probing --singletons --columns] [run flags]
// vdrv file <model file>                                                    [run flags]
// run flags:
//   --defaults            options_t() instead of variant(seed)
//   --variant <seed>      options of variant(seed) (for file models)
//   --draw <seed>         draw_switches(seed) on top
//   --off <family> / --on <family>
//   --primal-only <0|1>
//   --max-rounds <n>
//   --rowscale <row> <f>  replace the row factor of one row (case rebuilt from the base model)
//   --perm a,b,c,...      new row order: new row k = old row perm[k]
//   --cperm a,b,c,...     new column order
//   --dump <file>         write the case (base model + scales) in the file format
//   --quiet
// file format: whitespace separated numbers:
//   nrows ncols nnz; row_start (nrows+1); col_index; value; row_lower; row_upper; col_lower;
//   col_upper; cost; col_type; objective_offset; row_scale (nrows); col_scale (ncols)

#define main gprs_fuzz_main
#include "src/gpu_presolve/tools/gprs_fuzz.cpp"
#undef main

#include <fstream>
#include <iostream>
#include <sstream>

namespace {

void print_model(const char* title, const model_t& m)
{
  std::printf("%s: %d rows, %d columns, %lld nonzeros, offset %.17g (%a)\n",
              title,
              m.nrows,
              m.ncols,
              (long long)m.nnz(),
              m.objective_offset,
              m.objective_offset);
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::printf("  row %d: %.17g (%a) <=", i, m.row_lower[i], m.row_lower[i]);
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      std::printf(" %+.17g (%a) x%d", m.value[e], m.value[e], m.col_index[e]);
    }
    std::printf(" <= %.17g (%a)\n", m.row_upper[i], m.row_upper[i]);
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::printf("  col %d: %s [%.17g, %.17g] cost %.17g\n",
                j,
                m.col_type[j] ? "int " : "cont",
                m.col_lower[j],
                m.col_upper[j],
                m.cost[j]);
  }
}

std::vector<double> read_numbers(std::istream& in, size_t n)
{
  std::vector<double> v(n);
  for (size_t k = 0; k < n; ++k) {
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
  long long nnz;
  in >> b.nrows >> b.ncols >> nnz;
  for (double v : read_numbers(in, b.nrows + 1)) {
    b.row_start.push_back((int64_t)v);
  }
  for (double v : read_numbers(in, nnz)) {
    b.col_index.push_back((int32_t)v);
  }
  b.value     = read_numbers(in, nnz);
  b.row_lower = read_numbers(in, b.nrows);
  b.row_upper = read_numbers(in, b.nrows);
  b.col_lower = read_numbers(in, b.ncols);
  b.col_upper = read_numbers(in, b.ncols);
  b.cost      = read_numbers(in, b.ncols);
  for (double v : read_numbers(in, b.ncols)) {
    b.col_type.push_back((uint8_t)v);
  }
  b.objective_offset     = read_numbers(in, 1)[0];
  std::vector<double> rs = read_numbers(in, b.nrows);
  std::vector<double> cs = read_numbers(in, b.ncols);
  if (!in || !well_formed(b)) {
    std::fprintf(stderr, "%s is no well formed case\n", path);
    std::exit(2);
  }
  return oracle::make_case(b, rs, cs);
}

void write_case(const char* path, const case_t& c)
{
  std::FILE* f     = std::fopen(path, "w");
  const model_t& b = c.base;
  std::fprintf(f, "%d %d %lld\n", b.nrows, b.ncols, (long long)b.nnz());
  for (int64_t v : b.row_start) {
    std::fprintf(f, "%lld ", (long long)v);
  }
  std::fprintf(f, "\n");
  for (int32_t v : b.col_index) {
    std::fprintf(f, "%d ", v);
  }
  std::fprintf(f, "\n");
  auto numbers = [&](const std::vector<double>& v) {
    for (double x : v) {
      std::fprintf(f, "%.17g ", x);
    }
    std::fprintf(f, "\n");
  };
  numbers(b.value);
  numbers(b.row_lower);
  numbers(b.row_upper);
  numbers(b.col_lower);
  numbers(b.col_upper);
  numbers(b.cost);
  for (uint8_t v : b.col_type) {
    std::fprintf(f, "%d ", (int)v);
  }
  std::fprintf(f, "\n%.17g\n", b.objective_offset);
  numbers(c.row_scale);
  numbers(c.col_scale);
  std::fclose(f);
}

std::vector<int32_t> parse_list(const char* text)
{
  std::vector<int32_t> v;
  std::stringstream s(text);
  std::string item;
  while (std::getline(s, item, ',')) {
    v.push_back(std::atoi(item.c_str()));
  }
  return v;
}

case_t permute_rows(const case_t& c, const std::vector<int32_t>& perm)
{
  const model_t& b = c.base;
  model_t m        = b;
  m.row_start.assign(1, 0);
  m.col_index.clear();
  m.value.clear();
  std::vector<double> rs;
  for (int32_t k = 0; k < b.nrows; ++k) {
    int32_t i = perm[k];
    for (int64_t e = b.row_start[i]; e < b.row_start[i + 1]; ++e) {
      m.col_index.push_back(b.col_index[e]);
      m.value.push_back(b.value[e]);
    }
    m.row_start.push_back(m.col_index.size());
    m.row_lower[k] = b.row_lower[i];
    m.row_upper[k] = b.row_upper[i];
    rs.push_back(c.row_scale[i]);
  }
  return oracle::make_case(m, rs, c.col_scale);
}

// new column k = old column perm[k]
case_t permute_cols(const case_t& c, const std::vector<int32_t>& perm)
{
  const model_t& b = c.base;
  model_t m        = b;
  std::vector<int32_t> new_of(b.ncols);
  std::vector<double> cs(b.ncols);
  for (int32_t k = 0; k < b.ncols; ++k) {
    int32_t j      = perm[k];
    new_of[j]      = k;
    m.col_lower[k] = b.col_lower[j];
    m.col_upper[k] = b.col_upper[j];
    m.cost[k]      = b.cost[j];
    m.col_type[k]  = b.col_type[j];
    cs[k]          = c.col_scale[j];
  }
  m.col_index.clear();
  m.value.clear();
  for (int32_t i = 0; i < b.nrows; ++i) {
    std::vector<std::pair<int32_t, double>> entries;
    for (int64_t e = b.row_start[i]; e < b.row_start[i + 1]; ++e) {
      entries.push_back({new_of[b.col_index[e]], b.value[e]});
    }
    std::sort(entries.begin(), entries.end());
    for (auto& en : entries) {
      m.col_index.push_back(en.first);
      m.value.push_back(en.second);
    }
  }
  return oracle::make_case(m, c.row_scale, cs);
}

void print_options(const options_t& o)
{
  std::printf("options: primal_only %d merge_integers %d families off:", (int)o.primal_only,
              (int)o.merge_integers);
  for (int32_t r = 0; r < rule::count; ++r) {
    if (!o.enabled[r]) { std::printf(" %s", rule_name(r)); }
  }
  std::printf(" | reductions off:");
  for (int32_t s = 0; s < sub_rule::count; ++s) {
    if (!o.sub_enabled[s]) { std::printf(" %s", sub_rule_name(s)); }
  }
  std::printf(
    " | alias_scale_limit %g probing_balance %g max_rounds %d max_cascade_passes %d "
    "rebuild_dead %g rebuild_fixed %g dual_integer_pivots %d feasibility %g\n",
    o.alias_scale_limit,
    o.probing_balance,
    o.max_rounds,
    o.max_cascade_passes,
    o.rebuild_dead_fraction,
    o.rebuild_fixed_fraction,
    (int)o.dual_integer_pivots,
    o.tol.feasibility);
}

void print_point(const char* title, const std::vector<double>& x)
{
  std::printf("%s (", title);
  for (size_t k = 0; k < x.size(); ++k) {
    std::printf("%s%.17g", k ? ", " : "", x[k]);
  }
  std::printf(")\n");
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) { return 2; }
  int at = 1;
  case_t c;
  uint64_t seed   = 0;
  bool have_seed  = false;
  bool quiet      = false;
  options_t options;
  if (!std::strcmp(argv[at], "seed")) {
    seed                = std::strtoull(argv[at + 1], nullptr, 10);
    const char* profile = argv[at + 2];
    at += 3;
    bool singletons = false, columns = false, probing = false;
    for (int i = at; i < argc; ++i) {
      if (!std::strcmp(argv[i], "--singletons")) { singletons = true; }
      if (!std::strcmp(argv[i], "--columns")) { columns = true; }
      if (!std::strcmp(argv[i], "--probing")) { probing = true; }
    }
    bool found = false;
    for (const profile_t& p : profiles()) {
      if (std::strcmp(p.name, profile)) { continue; }
      found                         = true;
      generator_options_t generator = columns ? with_columns(p.options) : p.options;
      if (probing) { generator = with_probing(generator, false); }
      c = oracle::generate(seed, generator);
      if (singletons) { c = add_singletons(c, seed, p.options); }
    }
    if (!found) {
      std::fprintf(stderr, "no profile %s\n", profile);
      return 2;
    }
    have_seed = true;
    options   = variant(seed);
  } else {
    c = read_case(argv[at + 1]);
    at += 2;
  }
  std::vector<uint8_t> drawn;
  for (int i = at; i < argc; ++i) {
    auto family = [&](const char* name) {
      for (int32_t r = 0; r < rule::count; ++r) {
        if (!std::strcmp(name, rule_name(r))) { return r; }
      }
      std::fprintf(stderr, "no family %s\n", name);
      std::exit(2);
    };
    if (!std::strcmp(argv[i], "--defaults")) { options = options_t(); }
    if (!std::strcmp(argv[i], "--variant")) { options = variant(std::strtoull(argv[++i], 0, 10)); }
    if (!std::strcmp(argv[i], "--draw")) {
      draw_switches(std::strtoull(argv[++i], 0, 10), options, drawn);
      std::printf("drawn switches:");
      for (int32_t k = 0; k < switch_count; ++k) {
        if (drawn[k]) { std::printf(" %s", switch_values[k].name); }
      }
      std::printf("\n");
    }
    if (!std::strcmp(argv[i], "--off")) { options.enabled[family(argv[++i])] = false; }
    if (!std::strcmp(argv[i], "--on")) { options.enabled[family(argv[++i])] = true; }
    if (!std::strcmp(argv[i], "--primal-only")) { options.primal_only = std::atoi(argv[++i]); }
    if (!std::strcmp(argv[i], "--merge-integers")) {
      options.merge_integers = (merge_integers_t)std::atoi(argv[++i]);
    }
    if (!std::strcmp(argv[i], "--sub-off") || !std::strcmp(argv[i], "--sub-on")) {
      bool on = !std::strcmp(argv[i], "--sub-on");
      const char* name = argv[++i];
      bool found = false;
      for (int32_t sub = 0; sub < sub_rule::count; ++sub) {
        if (!std::strcmp(name, sub_rule_name(sub))) {
          options.sub_enabled[sub] = on;
          found = true;
        }
      }
      if (!found) {
        std::fprintf(stderr, "no reduction %s\n", name);
        return 2;
      }
    }
    if (!std::strcmp(argv[i], "--max-rounds")) { options.max_rounds = std::atoi(argv[++i]); }
    if (!std::strcmp(argv[i], "--rowscale")) {
      int32_t row            = std::atoi(argv[++i]);
      double f               = std::strtod(argv[++i], nullptr);
      std::vector<double> rs = c.row_scale;
      rs[row]                = f;
      c                      = oracle::make_case(c.base, rs, c.col_scale);
    }
    if (!std::strcmp(argv[i], "--perm")) { c = permute_rows(c, parse_list(argv[++i])); }
    if (!std::strcmp(argv[i], "--cperm")) { c = permute_cols(c, parse_list(argv[++i])); }
    if (!std::strcmp(argv[i], "--dump")) { write_case(argv[++i], c); }
    if (!std::strcmp(argv[i], "--quiet")) { quiet = true; }
  }
  (void)have_seed;

  if (!quiet) {
    print_model("base", c.base);
    std::printf("row scales:");
    for (double f : c.row_scale) {
      std::printf(" %.17g", f);
    }
    std::printf("\ncol scales:");
    for (double f : c.col_scale) {
      std::printf(" %.17g", f);
    }
    std::printf("\n");
    print_model("model", c.model);
    print_options(options);
  }

  result_t result = presolve(c.model, options);
  verdict_t v     = oracle::check_result(c, options, result);
  std::printf("status %s rounds %d fixed_point %d dual_findings %lld | findings",
              status_name(result.status),
              result.rounds,
              (int)result.fixed_point,
              (long long)result.dual_findings);
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s %lld", rule_name(r), (long long)result.stats[r].findings);
  }
  std::printf(" | reduced %d x %d nnz %lld\n",
              result.reduced.nrows,
              result.reduced.ncols,
              (long long)result.reduced.nnz());
  std::printf("oracle: %s\n", v.ok ? "ok" : v.message.c_str());
  if (quiet) { return v.ok ? 0 : 1; }

  bool carries = gprs_check::carries_model(result.status);
  if (carries) {
    print_model("reduced", result.reduced);
    std::printf("row_origin:");
    for (int32_t i : result.postsolve.row_origin) {
      std::printf(" %d", i);
    }
    std::printf(" col_origin:");
    for (int32_t j : result.postsolve.col_origin) {
      std::printf(" %d", j);
    }
    std::printf("\n");
  }
  const postsolve_t& ps = result.postsolve;
  for (const fixed_col_record_t& r : ps.fixed_cols) {
    std::printf("record fixed x%d = %.17g (%a)\n", r.col, r.value, r.value);
  }
  for (const alias_record_t& r : ps.aliases) {
    std::printf("record alias x%d = %.17g (%a) * x%d + %.17g (%a), row %d, origin %d\n",
                r.col,
                r.scale,
                r.scale,
                r.rep,
                r.offset,
                r.offset,
                r.row,
                (int)r.origin);
  }
  std::printf("records: fixed %zu aliases %zu parallel_rows %zu row_additions %zu col_from_rows %zu\n",
              ps.fixed_cols.size(),
              ps.aliases.size(),
              ps.parallel_rows.size(),
              ps.row_additions.size(),
              ps.col_from_rows.size());
  if (carries) {
    gprs_check::structure_report_t s = gprs_check::structure_check(c.model, result, options);
    std::printf(
      "structure: stack '%s' types %d bounds %lld rows %lld kept %lld added %lld objective %lld "
      "postsolve %lld | row_worst %g kept_worst %g\n",
      s.stack_error.c_str(),
      (int)s.lost_integers,
      (long long)s.bound_failures,
      (long long)s.row_failures,
      (long long)s.kept_failures,
      (long long)s.added_failures,
      (long long)s.objective_failures,
      (long long)s.postsolve_failures,
      s.row_worst,
      s.kept_worst);
  }

  // The base optimum by the oracle, crushed and postsolved.
  std::vector<uint8_t> line;
  if (oracle::classify_widest(c.base, oracle::check_max_assignments, line)) {
    oracle::solution_t base = oracle::solve(c.base, line, 64);
    std::printf("base outcome %d objective %.17g feasible assignments kept %zu\n",
                (int)base.outcome,
                base.objective,
                base.feasible.size());
    if (base.outcome == oracle::outcome_t::optimal && carries) {
      std::vector<double> xm(c.model.ncols), xr, back;
      for (int32_t j = 0; j < c.model.ncols; ++j) {
        xm[j] = base.x[j] / c.col_scale[j];
      }
      print_point("base optimum in the model", xm);
      point_check_t cm = check_point(c.model, xm);
      std::printf("  in the model: row violation %.17g bound %.17g integrality %.17g objective %.17g exact %.17g\n",
                  cm.row_violation,
                  cm.bound_violation,
                  cm.integrality_violation,
                  cm.objective,
                  oracle::exact_objective(c.model, xm));
      ps.crush(xm, xr);
      print_point("crushed", xr);
      point_check_t cr = check_point(result.reduced, xr);
      std::printf(
        "  in the reduced model: row violation %.17g bound %.17g integrality %.17g objective %.17g "
        "exact %.17g feasible within tol %d\n",
        cr.row_violation,
        cr.bound_violation,
        cr.integrality_violation,
        cr.objective,
        oracle::exact_objective(result.reduced, xr),
        (int)point_feasible(cr, options.tol));
      ps.postsolve(xr, back);
      print_point("postsolved", back);
      point_check_t cb = check_point(c.model, back);
      std::printf(
        "  in the model: row violation %.17g bound %.17g integrality %.17g objective %.17g exact "
        "%.17g feasible within tol %d\n",
        cb.row_violation,
        cb.bound_violation,
        cb.integrality_violation,
        cb.objective,
        oracle::exact_objective(c.model, back),
        (int)point_feasible(cb, options.tol));
      // every kept feasible point of the base model
      int32_t bad_crush = 0, bad_post = 0, used = 0;
      double worst_crush = 0., worst_post = 0.;
      for (size_t k = 0; k < base.feasible.size(); ++k) {
        for (const std::vector<double>* p : {&base.feasible[k], &base.far[k]}) {
          for (int32_t j = 0; j < c.model.ncols; ++j) {
            xm[j] = (*p)[j] / c.col_scale[j];
          }
          if (!point_feasible(check_point(c.model, xm), options.tol)) { continue; }
          ++used;
          ps.crush(xm, xr);
          point_check_t a = check_point(result.reduced, xr);
          bad_crush += !point_feasible(a, options.tol);
          worst_crush = std::fmax(worst_crush, std::fmax(a.row_violation, a.bound_violation));
          ps.postsolve(xr, back);
          point_check_t b = check_point(c.model, back);
          bad_post += !point_feasible(b, options.tol);
          worst_post = std::fmax(worst_post, std::fmax(b.row_violation, b.bound_violation));
        }
      }
      std::printf(
        "base feasible points used %d: crushed beyond tol %d (worst violation %.17g), crushed and "
        "postsolved beyond tol %d (worst %.17g)\n",
        used,
        bad_crush,
        worst_crush,
        bad_post,
        worst_post);
    }
  }
  return v.ok ? 0 : 1;
}
