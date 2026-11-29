// tri_driver: the engine on one small model with the options of a campaign seed or the defaults,
// printing options, findings per family, the reduced model, the postsolve records and the oracle
// verdict. With -DTRI_TRACE (built against the instrumented tree) it prints every state change.
//
//   tri_driver (--model <file> | --seed <seed> --profile <name> [--columns] [--probing])
//              [--opts default | --opts seed:<seed> [--switches] [--table <n>]]
//              [--off <family>]... [--on <family>]... [--sub-off <name>]... [--primal-only 0|1]
//              [--merge-integers 0|1|2] [--max-rounds n] [--tol-feas x] [--dump-model <file>]
//              [--trace] [--state]
#define main fuzz_main
#include FUZZ_SOURCE
#undef main

#include <fstream>
#include <iostream>
#include <sstream>

namespace gprs {
#ifdef TRI_TRACE
extern bool trace_on;
extern void (*trace_hook)(const char*, const state_t&, const postsolve_t&, long long);
#endif
}  // namespace gprs

namespace {

double parse_number(const std::string& s)
{
  if (s == "inf" || s == "+inf") { return inf; }
  if (s == "-inf") { return -inf; }
  return std::strtod(s.c_str(), nullptr);
}

model_t read_model(const char* path)
{
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", path);
    std::exit(2);
  }
  model_t m;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') { continue; }
    std::istringstream ls(line);
    std::string key, tok;
    ls >> key;
    std::vector<std::string> toks;
    while (ls >> tok) {
      toks.push_back(tok);
    }
    if (key == "nrows") { m.nrows = std::atoi(toks[0].c_str()); }
    if (key == "ncols") { m.ncols = std::atoi(toks[0].c_str()); }
    if (key == "objective_offset") { m.objective_offset = parse_number(toks[0]); }
    for (const std::string& t : toks) {
      if (key == "row_start") { m.row_start.push_back(std::atoll(t.c_str())); }
      if (key == "col_index") { m.col_index.push_back(std::atoi(t.c_str())); }
      if (key == "value") { m.value.push_back(parse_number(t)); }
      if (key == "row_lower") { m.row_lower.push_back(parse_number(t)); }
      if (key == "row_upper") { m.row_upper.push_back(parse_number(t)); }
      if (key == "col_lower") { m.col_lower.push_back(parse_number(t)); }
      if (key == "col_upper") { m.col_upper.push_back(parse_number(t)); }
      if (key == "cost") { m.cost.push_back(parse_number(t)); }
      if (key == "col_type") { m.col_type.push_back((uint8_t)std::atoi(t.c_str())); }
    }
  }
  return m;
}

void print_vector(const char* name, const std::vector<double>& v, FILE* f, bool hex)
{
  std::fprintf(f, "%s", name);
  for (double x : v) {
    if (hex) {
      std::fprintf(f, " %.17g(%a)", x, x);
    } else {
      std::fprintf(f, " %.17g", x);
    }
  }
  std::fprintf(f, "\n");
}

void print_model(const model_t& m, FILE* f, bool hex)
{
  std::fprintf(f, "nrows %d\nncols %d\nrow_start", m.nrows, m.ncols);
  for (int64_t s : m.row_start) {
    std::fprintf(f, " %lld", (long long)s);
  }
  std::fprintf(f, "\ncol_index");
  for (int32_t j : m.col_index) {
    std::fprintf(f, " %d", j);
  }
  std::fprintf(f, "\n");
  print_vector("value", m.value, f, hex);
  print_vector("row_lower", m.row_lower, f, hex);
  print_vector("row_upper", m.row_upper, f, hex);
  print_vector("col_lower", m.col_lower, f, hex);
  print_vector("col_upper", m.col_upper, f, hex);
  print_vector("cost", m.cost, f, hex);
  std::fprintf(f, "col_type");
  for (uint8_t t : m.col_type) {
    std::fprintf(f, " %d", (int)t);
  }
  std::fprintf(f, "\nobjective_offset %.17g\n", m.objective_offset);
}

void print_rows(const model_t& m, const std::vector<int32_t>* row_origin,
                const std::vector<int32_t>* col_origin)
{
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::printf("    row %d", row_origin ? (*row_origin)[i] : i);
    std::printf(": %.17g <=", m.row_lower[i]);
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      int32_t j = m.col_index[e];
      std::printf(" %+.17g x%d", m.value[e], col_origin ? (*col_origin)[j] : j);
    }
    std::printf(" <= %.17g\n", m.row_upper[i]);
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::printf("    x%d in [%.17g, %.17g] %s cost %.17g\n", col_origin ? (*col_origin)[j] : j,
                m.col_lower[j], m.col_upper[j], m.col_type[j] ? "int" : "cont", m.cost[j]);
  }
  std::printf("    objective_offset %.17g\n", m.objective_offset);
}

void print_options(const options_t& o)
{
  options_t d;
  std::printf("options: enabled");
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s=%d", rule_name(r), (int)o.enabled[r]);
  }
  std::printf("\n         sub_enabled");
  for (int32_t s = 0; s < sub_rule::count; ++s) {
    std::printf(" %s=%d", sub_rule_name(s), (int)o.sub_enabled[s]);
  }
  std::printf("\n         primal_only=%d merge_integers=%d max_rounds=%d max_cascade_passes=%d "
              "rebuild_dead=%g rebuild_fixed=%g parallel_bucket_limit=%d\n",
              (int)o.primal_only, (int)o.merge_integers, o.max_rounds, o.max_cascade_passes,
              o.rebuild_dead_fraction, o.rebuild_fixed_fraction, o.parallel_bucket_limit);
  std::printf("         alias_scale_limit=%g probing_balance=%g probing_slack=%g "
              "pivot_growth_limit=%g saved_row_factor=%g side_guard_scale=%g growth_ratio=%d "
              "singleton_order=%d interval_start=%d interval_order=%d forcing_rounding_units=%g "
              "singleton_cols_early=%d dual_integer_pivots=%d primal_projections=%d "
              "zero_cost_one_sided=%d zero_cost_whole_row=%d\n",
              o.alias_scale_limit, o.probing_balance, o.probing_slack, o.pivot_growth_limit,
              o.saved_row_factor, o.side_guard_scale, (int)o.growth_ratio, (int)o.singleton_order,
              (int)o.interval_start, (int)o.interval_order, o.forcing_rounding_units,
              (int)o.singleton_cols_early, (int)o.dual_integer_pivots, (int)o.primal_projections,
              (int)o.zero_cost_one_sided, (int)o.zero_cost_whole_row);
  std::printf("         parallel: skew_units=%g drift_share=%g tolerance_share=%g side_share=%g\n",
              o.parallel_skew_units, o.parallel_drift_share, o.parallel_tolerance_share,
              o.parallel_side_share);
  std::printf("         budgets:");
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s{%g,%g,%lld}%s", rule_name(r), o.budget[r].passes, o.budget[r].stall_passes,
                (long long)o.budget[r].floor,
                (o.budget[r].passes != d.budget[r].passes ||
                 o.budget[r].stall_passes != d.budget[r].stall_passes ||
                 o.budget[r].floor != d.budget[r].floor)
                  ? "*" : "");
  }
  std::printf("\n");
}

void print_stack(const postsolve_t& ps)
{
  size_t fixed = 0, alias = 0, par = 0, add = 0, cfr = 0;
  std::printf("postsolve records (%zu):\n", ps.order.size());
  for (record_kind_t kind : ps.order) {
    switch (kind) {
      case record_kind_t::fixed_col: {
        const fixed_col_record_t& r = ps.fixed_cols[fixed++];
        std::printf("    fixed_col x%d = %.17g (%a)\n", r.col, r.value, r.value);
        break;
      }
      case record_kind_t::alias: {
        const alias_record_t& r = ps.aliases[alias++];
        std::printf("    alias x%d = %.17g (%a) * x%d + %.17g (%a), row %d, origin %d\n", r.col,
                    r.scale, r.scale, r.rep, r.offset, r.offset, r.row, (int)r.origin);
        break;
      }
      case record_kind_t::parallel_row: {
        const parallel_row_record_t& r = ps.parallel_rows[par++];
        std::printf("    parallel_row removed %d kept %d ratio %.17g\n", r.removed_row, r.kept_row,
                    r.ratio);
        break;
      }
      case record_kind_t::row_addition: {
        const row_addition_record_t& r = ps.row_additions[add++];
        std::printf("    row_addition row %d -= %.17g * row %d\n", r.row, r.factor, r.equation_row);
        break;
      }
      case record_kind_t::col_from_rows: {
        const col_from_rows_record_t& r = ps.col_from_rows[cfr++];
        std::printf("    col_from_rows kind %d dual %d:", (int)r.kind, (int)r.dual);
        for (int32_t k = r.cols_begin; k < r.cols_end; ++k) {
          const record_col_t& c = ps.record_cols[k];
          std::printf(" x%d in [%.17g, %.17g] prefer %.17g;", c.col, c.lower, c.upper, c.prefer);
        }
        int64_t coef = r.coefficients;
        for (int32_t k = r.rows_begin; k < r.rows_end; ++k) {
          const saved_row_t& s = ps.saved_rows[k];
          std::printf(" saved row %d [%.17g, %.17g]:", s.row, s.lower, s.upper);
          for (int64_t e = s.begin; e < s.end; ++e) {
            std::printf(" %+.17g x%d", ps.saved_entries.value[e], ps.saved_entries.col[e]);
          }
        }
        std::printf(" coefficients");
        int32_t n = r.kind == col_from_rows_kind_t::forcing ? r.rows_end - r.rows_begin
                                                            : r.cols_end - r.cols_begin;
        for (int32_t k = 0; k < n; ++k) {
          std::printf(" %.17g", ps.record_coefficients[coef + k]);
        }
        std::printf("\n");
        break;
      }
    }
  }
}

#ifdef TRI_TRACE
bool show_state = false;
void dump_state(const char* name, const state_t& st, const postsolve_t& ps, long long findings)
{
  std::fprintf(stderr, "  after %s (findings %lld, records %zu): live rows %d cols %d\n", name,
               findings, ps.order.size(), st.live_rows, st.live_cols);
  if (!show_state) { return; }
  for (int32_t i = 0; i < st.nrows; ++i) {
    if (!st.row_alive[i]) { continue; }
    std::fprintf(stderr, "      row %d: %.17g <=", i, st.row_lower[i]);
    for (int64_t e = st.csr.begin(i); e < st.csr.end(i); ++e) {
      if (!st.csr.live(e)) { continue; }
      int32_t j = st.csr.index[e];
      std::fprintf(stderr, " %+.17g x%d%s", st.csr.value[e], j,
                   st.col_status[j] == col_status_t::fixed ? "(fixed)" : "");
    }
    std::fprintf(stderr, " <= %.17g\n", st.row_upper[i]);
    std::fprintf(stderr,
                 "          min act hi %.17g lo %.17g inf %d updates %u max_term %.17g err %.3g | "
                 "max act hi %.17g lo %.17g inf %d updates %u max_term %.17g err %.3g\n",
                 st.min_act.hi[i], st.min_act.lo[i], st.min_act.inf_count[i],
                 st.min_act.updates[i], st.min_act.max_term[i], st.min_activity_error(i),
                 st.max_act.hi[i], st.max_act.lo[i], st.max_act.inf_count[i],
                 st.max_act.updates[i], st.max_act.max_term[i], st.max_activity_error(i));
  }
  for (int32_t j = 0; j < st.ncols; ++j) {
    const char* status = st.col_status[j] == col_status_t::live    ? "live"
                         : st.col_status[j] == col_status_t::fixed ? "fixed"
                                                                   : "removed";
    std::fprintf(stderr,
                 "      x%d %s %s [%.17g (%a), %.17g (%a)] cost %.17g locks down %d up %d", j,
                 status, st.is_integer(j) ? "int" : "cont", st.col_lower[j], st.col_lower[j],
                 st.col_upper[j], st.col_upper[j], st.cost[j], st.down_locks[j], st.up_locks[j]);
    if (st.implied_lower_row[j] >= 0 || st.implied_upper_row[j] >= 0) {
      std::fprintf(stderr, " implied [%.17g (row %d%s), %.17g (row %d%s)]", st.implied_lower[j],
                   st.implied_lower_row[j], st.implied_lower_valid(j) ? "" : " void",
                   st.implied_upper[j], st.implied_upper_row[j],
                   st.implied_upper_valid(j) ? "" : " void");
    }
    std::fprintf(stderr, "\n");
  }
  std::fprintf(stderr, "      offset hi %.17g lo %.17g\n", st.objective_offset.hi,
               st.objective_offset.lo);
}
#endif

int32_t family_index(const char* name)
{
  for (int32_t r = 0; r < rule::count; ++r) {
    if (!std::strcmp(name, rule_name(r))) { return r; }
  }
  std::fprintf(stderr, "%s is no rule family\n", name);
  std::exit(2);
}

int32_t sub_index(const char* name)
{
  for (int32_t s = 0; s < sub_rule::count; ++s) {
    if (!std::strcmp(name, sub_rule_name(s))) { return s; }
  }
  std::fprintf(stderr, "%s is no reduction of the column rules\n", name);
  std::exit(2);
}

}  // namespace

int main(int argc, char** argv)
{
  const char* model_path = nullptr;
  const char* dump_path  = nullptr;
  const char* profile    = "default";
  uint64_t seed          = 0;
  bool has_seed = false, columns = false, probing = false, switches = false, trace = false;
  bool quiet     = false;
  int32_t table  = switch_count;
  options_t options;
  std::vector<std::string> later;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next     = [&]() -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", argv[i]);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model") {
      model_path = next();
    } else if (a == "--seed") {
      seed     = std::strtoull(next(), nullptr, 10);
      has_seed = true;
    } else if (a == "--profile") {
      profile = next();
    } else if (a == "--columns") {
      columns = true;
    } else if (a == "--probing") {
      probing = true;
    } else if (a == "--switches") {
      switches = true;
    } else if (a == "--table") {
      table = std::atoi(next());
    } else if (a == "--dump-model") {
      dump_path = next();
    } else if (a == "--trace") {
      trace = true;
    } else if (a == "--state") {
#ifdef TRI_TRACE
      show_state = true;
#endif
    } else if (a == "--quiet") {
      quiet = true;
    } else if (a == "--opts") {
      std::string v = next();
      if (v == "default") {
        options = options_t();
      } else if (v.rfind("seed:", 0) == 0) {
        uint64_t s = std::strtoull(v.c_str() + 5, nullptr, 10);
        options    = variant(s);
        later.push_back("draw:" + v.substr(5));
      } else {
        std::fprintf(stderr, "--opts default | seed:<seed>\n");
        return 2;
      }
    } else if (a == "--off") {
      options.enabled[family_index(next())] = false;
    } else if (a == "--on") {
      options.enabled[family_index(next())] = true;
    } else if (a == "--only") {
      options.enabled.fill(false);
      std::string list = next();
      std::istringstream ls(list);
      std::string name;
      while (std::getline(ls, name, ',')) {
        options.enabled[family_index(name.c_str())] = true;
      }
    } else if (a == "--sub-off") {
      options.sub_enabled[sub_index(next())] = false;
    } else if (a == "--sub-on") {
      options.sub_enabled[sub_index(next())] = true;
    } else if (a == "--primal-only") {
      options.primal_only = std::atoi(next()) != 0;
    } else if (a == "--merge-integers") {
      options.merge_integers = (merge_integers_t)std::atoi(next());
    } else if (a == "--max-rounds") {
      options.max_rounds = std::atoi(next());
    } else if (a == "--max-cascade-passes") {
      options.max_cascade_passes = std::atoi(next());
    } else if (a == "--alias-scale-limit") {
      options.alias_scale_limit = parse_number(next());
    } else if (a == "--probing-balance") {
      options.probing_balance = parse_number(next());
    } else if (a == "--pin") {
      int32_t k = gprs_tools::switch_index(next());
      if (k < 0) {
        std::fprintf(stderr, "no such switch value\n");
        return 2;
      }
      switch_value(k).set(options);
    } else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  std::string drawn_names;
  for (const std::string& l : later) {
    if (l.rfind("draw:", 0) == 0 && switches) {
      uint64_t s = std::strtoull(l.c_str() + 5, nullptr, 10);
      std::vector<uint8_t> drawn;
      gprs_tools::draw_switches(s, table, options, drawn);
      for (int32_t k = 0; k < (int32_t)drawn.size(); ++k) {
        if (drawn[k]) { drawn_names += std::string(" ") + switch_value(k).name; }
      }
    }
  }

  case_t c;
  if (model_path) {
    model_t base = read_model(model_path);
    if (!well_formed(base)) {
      std::fprintf(stderr, "the model of %s is not well formed\n", model_path);
      return 2;
    }
    c = oracle::make_case(base, {}, {});
  } else if (has_seed) {
    bool found = false;
    for (const profile_t& p : profiles()) {
      if (std::strcmp(p.name, profile)) { continue; }
      generator_options_t g = columns ? with_columns(p.options) : p.options;
      if (probing) { g = with_probing(g, false); }
      c     = oracle::generate(seed, g);
      found = true;
    }
    if (!found) {
      std::fprintf(stderr, "no profile %s\n", profile);
      return 2;
    }
  } else {
    std::fprintf(stderr, "--model <file> or --seed <seed> --profile <name>\n");
    return 2;
  }
  if (dump_path) {
    FILE* f = std::fopen(dump_path, "w");
    print_model(c.model, f, false);
    std::fclose(f);
  }

  if (!quiet) {
    std::printf("model (%d rows, %d columns, %lld nonzeros):\n", c.model.nrows, c.model.ncols,
                (long long)c.model.nnz());
    print_rows(c.model, nullptr, nullptr);
    print_options(options);
    if (switches) { std::printf("drawn switch values:%s\n", drawn_names.c_str()); }
  }
#ifdef TRI_TRACE
  if (trace) {
    gprs::trace_on   = true;
    gprs::trace_hook = dump_state;
  }
#else
  (void)trace;
#endif
  result_t result = presolve(c.model, options);
#ifdef TRI_TRACE
  gprs::trace_on   = false;
  gprs::trace_hook = nullptr;
#endif
  std::printf("status %s rounds %d explicit_rounds %d fixed_point %d dual_findings %lld hash "
              "%016llx stack_hash %016llx\n",
              status_name(result.status), result.rounds, result.explicit_rounds,
              (int)result.fixed_point, (long long)result.dual_findings,
              (unsigned long long)result.hash,
              (unsigned long long)postsolve_hash(result.postsolve));
  std::printf("findings: start %lld", (long long)result.start.findings);
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s %lld", rule_name(r), (long long)result.stats[r].findings);
  }
  std::printf("\ncalls:");
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s %lld", rule_name(r), (long long)result.stats[r].calls);
  }
  std::printf("\n");
  if (!quiet && gprs_check::carries_model(result.status)) {
    std::printf("reduced model (%d rows, %d columns), indices of the input model:\n",
                result.reduced.nrows, result.reduced.ncols);
    print_rows(result.reduced, &result.postsolve.row_origin, &result.postsolve.col_origin);
    print_model(result.reduced, stdout, true);
    print_stack(result.postsolve);
  }

  // The oracle on the base model and on the reduced model.
  std::vector<uint8_t> line;
  if (oracle::classify_widest(c.base, oracle::check_max_assignments, line)) {
    oracle::solution_t base = oracle::solve(c.base, line, 0);
    std::printf("base: outcome %d objective %.17g x", (int)base.outcome, base.objective);
    for (double x : base.x) {
      std::printf(" %.17g", x);
    }
    std::printf("\n");
    if (base.outcome == oracle::outcome_t::optimal && gprs_check::carries_model(result.status)) {
      std::vector<double> crushed;
      result.postsolve.crush(base.x, crushed);
      point_check_t check = check_point(result.reduced, crushed);
      std::printf("base optimum crushed: row violation %.17g bound violation %.17g integrality "
                  "%.17g objective %.17g\n",
                  check.row_violation, check.bound_violation, check.integrality_violation,
                  check.objective);
    }
  } else {
    std::printf("base: outside the oracle class\n");
  }
  if (gprs_check::carries_model(result.status)) {
    model_t in_class;
    std::vector<uint8_t> rline;
    if (well_formed(result.reduced) &&
        oracle::into_class(result.reduced, oracle::check_max_assignments, in_class, rline)) {
      oracle::solution_t red = oracle::solve(in_class, rline, 0);
      std::printf("reduced: outcome %d objective %.17g x", (int)red.outcome, red.objective);
      for (double x : red.x) {
        std::printf(" %.17g", x);
      }
      std::printf("\n");
      if (red.outcome == oracle::outcome_t::optimal) {
        std::vector<double> x;
        result.postsolve.postsolve(red.x, x);
        point_check_t check = check_point(c.model, x);
        std::printf("reduced optimum postsolved: x");
        for (double v : x) {
          std::printf(" %.17g", v);
        }
        std::printf(" | row violation %.17g bound violation %.17g objective %.17g\n",
                    check.row_violation, check.bound_violation, check.objective);
      }
    } else {
      std::printf("reduced: outside the oracle class\n");
    }
  }
  verdict_t v = oracle::check_result(c, options, result);
  std::printf("oracle: %s%s%s\n", v.ok ? "ok" : "FAIL", v.ok ? "" : ": ", v.message.c_str());
  return v.ok ? 0 : 1;
}
