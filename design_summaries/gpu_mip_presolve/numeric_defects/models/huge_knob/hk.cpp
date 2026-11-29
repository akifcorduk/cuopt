// hk: one model of the reviewer's knob run (gprs_fuzz with p_continuous=0, p_forcing_col=1,
// max_forcing_cols=3 on top of the profile and of --columns) through the presolve and the
// oracle of the tree it is built against, with a dump of everything for an exact check.
//
//   hk --gen <profile> <seed> | --printed <default|integer|huge_equations>
//      [--options default|variant] [--variant-seed <seed>] [--early] [--same <printed name>]
//      [--code] [--json <file>] [--point v,v,...]
// --gen: the model of the seed, generated as the patched tool did. --printed: the model as the
// reviewer's run printed it (printed_models.inc, cut from e2_pin_knobs.txt).
// --same: compares the generated case with the printed one, every array bit for bit.
// --options variant: variant(seed) of gprs_fuzz (--variant-seed for --printed). --early adds
// options_t::singleton_cols_early, the value that --pin singleton_cols_early gives.
// --point: a point of c.model that is crushed and whose two objective values are printed.

#define main gprs_fuzz_main
#include FUZZ_SOURCE
#undef main

#include <cinttypes>

#include "printed_models.inc"

// HK_OLD: a tree before the oracle allowances of d11c511b2 and before options_t::probing_balance.
#ifdef HK_OLD
namespace hk {
double exact_objective(const model_t& m, const std::vector<double>& x) { return check_point(m, x).objective; }
double offset_rounding(const model_t&) { return -1.; }
double slack_in_objective(const model_t&, const tolerances_t&) { return -1.; }
double balance(const options_t&) { return -1.; }
double scale_limit(const options_t&) { return -1.; }
}
#else
namespace hk {
using oracle::exact_objective;
using oracle::offset_rounding;
using oracle::slack_in_objective;
double balance(const options_t& o) { return o.probing_balance; }
double scale_limit(const options_t& o) { return o.alias_scale_limit; }
}
#endif

// HK_TRACE: linked with a presolve.cpp that calls attack_hook after every step
// (results/stage1c/attack_extreme_seeds/tools/hook_patch.py): one line per step with the
// compensated objective offset of the state and the columns fixed so far.
#ifdef HK_TRACE
namespace gprs {
extern void (*attack_hook)(const char*, const state_t&, const postsolve_t&, long long);
}
static void trace_hook(const char* name, const state_t& st, const postsolve_t& ps, long long findings)
{
  static int step = 0;
  std::printf("  STEP %d %s findings %lld | offset hi %.17g (%a) lo %.17g | live rows %d cols %d | fixed",
              ++step, name, findings, st.objective_offset.hi, st.objective_offset.hi,
              st.objective_offset.lo, st.live_rows, st.live_cols);
  for (const fixed_col_record_t& r : ps.fixed_cols) {
    std::printf(" x%d=%.17g", r.col, r.value);
  }
  std::printf(" | other records %zu\n", ps.order.size() - ps.fixed_cols.size());
}
#endif

namespace {

std::string hx(double v)
{
  char buffer[64];
  if (v == inf) { return "\"inf\""; }
  if (v == -inf) { return "\"-inf\""; }
  std::snprintf(buffer, sizeof buffer, "\"%a\"", v);
  return buffer;
}

template <class T>
std::string list(const std::vector<T>& v, std::string (*f)(T))
{
  std::string s = "[";
  for (size_t k = 0; k < v.size(); ++k) {
    s += (k ? "," : "") + f(v[k]);
  }
  return s + "]";
}

std::string dbl(double v) { return hx(v); }
std::string i32(int32_t v) { return std::to_string(v); }
std::string i64(int64_t v) { return std::to_string(v); }
std::string u8(uint8_t v) { return std::to_string((int)v); }

std::string model_json(const model_t& m)
{
  std::string s = "{";
  s += "\"nrows\":" + std::to_string(m.nrows) + ",\"ncols\":" + std::to_string(m.ncols);
  s += ",\"row_start\":" + list<int64_t>(m.row_start, i64);
  s += ",\"col_index\":" + list<int32_t>(m.col_index, i32);
  s += ",\"value\":" + list<double>(m.value, dbl);
  s += ",\"row_lower\":" + list<double>(m.row_lower, dbl);
  s += ",\"row_upper\":" + list<double>(m.row_upper, dbl);
  s += ",\"col_lower\":" + list<double>(m.col_lower, dbl);
  s += ",\"col_upper\":" + list<double>(m.col_upper, dbl);
  s += ",\"cost\":" + list<double>(m.cost, dbl);
  s += ",\"col_type\":" + list<uint8_t>(m.col_type, u8);
  s += ",\"objective_offset\":" + hx(m.objective_offset) + "}";
  return s;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b)
{
  return a.size() == b.size() &&
         (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(double)));
}

bool same_model(const model_t& a, const model_t& b)
{
  return a.nrows == b.nrows && a.ncols == b.ncols && a.row_start == b.row_start &&
         a.col_index == b.col_index && same_bits(a.value, b.value) &&
         same_bits(a.row_lower, b.row_lower) && same_bits(a.row_upper, b.row_upper) &&
         same_bits(a.col_lower, b.col_lower) && same_bits(a.col_upper, b.col_upper) &&
         same_bits(a.cost, b.cost) && a.col_type == b.col_type &&
         !std::memcmp(&a.objective_offset, &b.objective_offset, sizeof(double));
}

bool printed_case(const std::string& name, case_t& c)
{
  if (name == "default") {
    c = printed_default();
  } else if (name == "integer") {
    c = printed_integer();
  } else if (name == "huge_equations") {
    c = printed_huge_equations();
  } else {
    return false;
  }
  return true;
}

void print_model(const char* title, const model_t& m)
{
  std::printf("%s: %d rows, %d columns, offset %.17g\n", title, m.nrows, m.ncols,
              m.objective_offset);
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::printf("  row %d: %.17g <=", i, m.row_lower[i]);
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      std::printf(" %+.17g x%d", m.value[e], m.col_index[e]);
    }
    std::printf(" <= %.17g\n", m.row_upper[i]);
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::printf("  col %d: [%.17g, %.17g] cost %.17g type %d\n", j, m.col_lower[j],
                m.col_upper[j], m.cost[j], (int)m.col_type[j]);
  }
}

}  // namespace

int main(int argc, char** argv)
{
  const char* profile_name = nullptr;
  std::string printed, same, options_name = "default", json;
  uint64_t seed = 0, variant_seed = 0;
  bool have_seed = false, have_variant = false, early = false, code = false, quiet = false;
  std::vector<double> point;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--gen" && i + 2 < argc) {
      profile_name = argv[++i];
      seed         = std::strtoull(argv[++i], nullptr, 10);
      have_seed    = true;
    } else if (a == "--printed" && i + 1 < argc) {
      printed = argv[++i];
    } else if (a == "--same" && i + 1 < argc) {
      same = argv[++i];
    } else if (a == "--options" && i + 1 < argc) {
      options_name = argv[++i];
    } else if (a == "--variant-seed" && i + 1 < argc) {
      variant_seed = std::strtoull(argv[++i], nullptr, 10);
      have_variant = true;
    } else if (a == "--early") {
      early = true;
    } else if (a == "--code") {
      code = true;
    } else if (a == "--quiet") {
      quiet = true;
    } else if (a == "--json" && i + 1 < argc) {
      json = argv[++i];
    } else if (a == "--point" && i + 1 < argc) {
      const char* p = argv[++i];
      while (*p) {
        char* end;
        point.push_back(std::strtod(p, &end));
        p = *end ? end + 1 : end;
      }
    } else {
      std::fprintf(stderr, "hk: unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  case_t c;
  if (profile_name) {
    bool found = false;
    for (const profile_t& p : profiles()) {
      if (std::strcmp(p.name, profile_name)) { continue; }
      found                         = true;
      generator_options_t generator = with_columns(p.options);
      // The reviewer's knobs (make_fuzz_both.py: GPRS_KNOB_PCONT, PFORCING, MAXFORCING).
      generator.p_continuous     = 0.;
      generator.p_forcing_col    = 1.;
      generator.max_forcing_cols = 3;
      c                          = oracle::generate(seed, generator);
    }
    if (!found) {
      std::fprintf(stderr, "hk: no profile %s\n", profile_name);
      return 2;
    }
  } else if (!printed_case(printed, c)) {
    std::fprintf(stderr, "hk: --gen or --printed\n");
    return 2;
  }
  if (!same.empty()) {
    case_t p;
    if (!printed_case(same, p)) { return 2; }
    bool equal = same_model(c.model, p.model) && same_model(c.base, p.base) &&
                 same_bits(c.row_scale, p.row_scale) && same_bits(c.col_scale, p.col_scale);
    std::printf("generated case of profile %s seed %" PRIu64 " %s the printed case %s "
                "(model, base model, row and column factors, bit for bit); to_code texts %s\n",
                profile_name ? profile_name : "-", seed, equal ? "EQUALS" : "DIFFERS FROM",
                same.c_str(), oracle::to_code(c) == oracle::to_code(p) ? "equal" : "differ");
    if (!equal) { return 1; }
  }
  if (code) { std::printf("%s\n", oracle::to_code(c).c_str()); }

  options_t options;
  uint64_t vs = have_variant ? variant_seed : seed;
  if (options_name == "variant") {
    if (!have_variant && !have_seed) {
      std::fprintf(stderr, "hk: --options variant needs a seed\n");
      return 2;
    }
    options = variant(vs);
  } else if (options_name != "default") {
    std::fprintf(stderr, "hk: --options default|variant\n");
    return 2;
  }
  if (early) { options.singleton_cols_early = true; }
  options_t d;
  std::string what = options_name == "variant"
                       ? "variant(" + std::to_string(vs) + ") = variant " + std::to_string(vs % 10)
                       : "default options";
  if (early) { what += " + singleton_cols_early"; }
  if (!quiet) {
    std::printf("options: %s | budget[0] passes %g stall %g floor %lld (default %g %g %lld) | "
                "alias_scale_limit %g probing_balance %g primal_only %d max_rounds %d\n",
                what.c_str(), options.budget[0].passes, options.budget[0].stall_passes,
                (long long)options.budget[0].floor, d.budget[0].passes, d.budget[0].stall_passes,
                (long long)d.budget[0].floor, hk::scale_limit(options), hk::balance(options),
                (int)options.primal_only, options.max_rounds);
    print_model("model (c.model, what the presolve gets)", c.model);
    if (!same_model(c.model, c.base)) { print_model("base model (c.base)", c.base); }
  }

#ifdef HK_TRACE
  gprs::attack_hook = trace_hook;
#endif
  result_t result = presolve(c.model, options);
  verdict_t v     = oracle::check_result(c, options, result);

  // The oracle's own view of the two models.
  std::vector<uint8_t> base_line;
  bool base_in = oracle::classify_widest(c.base, oracle::check_max_assignments, base_line);
  oracle::solution_t base;
  if (base_in) { base = oracle::solve(c.base, base_line, (int32_t)oracle::check_max_assignments); }
  const char* outcome[] = {"optimal", "infeasible", "unbounded"};

  std::string structure = "not run";
  if (gprs_check::carries_model(result.status)) {
    gprs_check::structure_report_t s = gprs_check::structure_check(c.model, result, options);
    std::string part;
    if (!s.stack_error.empty()) { part += " stack"; }
    if (s.lost_integers) { part += " types"; }
    if (s.bound_failures) { part += " bounds"; }
    if (s.row_failures) { part += " rows"; }
    if (s.kept_failures) { part += " kept_rows"; }
    if (s.added_failures) { part += " added_rows"; }
    if (s.box_failures || s.integral_failures || s.snapshot_failures) { part += " columns"; }
    if (s.objective_failures) { part += " objective"; }
    if (s.postsolve_failures) { part += " postsolve"; }
    structure = part.empty() ? "passes" : "FAILS:" + part;
  }

  std::printf("RESULT [%s] status %s rows %d cols %d nnz %lld rounds %d fixed_point %d "
              "dual_findings %lld | findings",
              what.c_str(), status_name(result.status), result.reduced.nrows,
              result.reduced.ncols, (long long)result.reduced.nnz(), result.rounds,
              (int)result.fixed_point, (long long)result.dual_findings);
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s %lld", rule_name(r), (long long)result.stats[r].findings);
  }
  std::printf(" start %lld | sub", (long long)result.start.findings);
  for (int32_t s = 0; s < sub_rule::count; ++s) {
    std::printf(" %s %lld", sub_rule_name(s), (long long)result.sub_findings[s]);
  }
  std::printf(" | calls");
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %lld", (long long)result.stats[r].calls);
  }
  std::printf(" | base model %s%s%s | structure check %s\n",
              base_in ? outcome[(int)base.outcome] : "outside the class",
              base_in && base.outcome == oracle::outcome_t::optimal ? " " : "",
              base_in && base.outcome == oracle::outcome_t::optimal
                ? std::to_string(base.objective).c_str()
                : "",
              structure.c_str());
  std::printf("ORACLE [%s] %s%s (crushed points %d, skipped %d)\n", what.c_str(),
              v.ok ? "ok" : "FAIL: ", v.message.c_str(), v.crushed_points, v.skipped_points);

  bool carries = gprs_check::carries_model(result.status);
  if (carries && !quiet) {
    print_model("reduced model", result.reduced);
    std::printf("  reduced offset %a, offset_rounding %.17g, col_origin", result.reduced.objective_offset,
                hk::offset_rounding(result.reduced));
    for (int32_t j : result.postsolve.col_origin) {
      std::printf(" %d", j);
    }
    std::printf(", row_origin");
    for (int32_t i : result.postsolve.row_origin) {
      std::printf(" %d", i);
    }
    std::printf("\n  slack_in_objective %.17g\n", hk::slack_in_objective(c.model, options.tol));
    const postsolve_t& ps = result.postsolve;
    size_t at[5]          = {};
    for (size_t k = 0; k < ps.order.size(); ++k) {
      switch (ps.order[k]) {
        case record_kind_t::fixed_col: {
          const fixed_col_record_t& r = ps.fixed_cols[at[0]++];
          std::printf("  record %zu: fixed_col x%d = %.17g (%a)\n", k, r.col, r.value, r.value);
          break;
        }
        case record_kind_t::alias: {
          const alias_record_t& r = ps.aliases[at[1]++];
          std::printf("  record %zu: alias x%d = %.17g x%d + %.17g (row %d, origin %d)\n", k, r.col,
                      r.scale, r.rep, r.offset, r.row, (int)r.origin);
          break;
        }
        case record_kind_t::parallel_row: {
          const parallel_row_record_t& r = ps.parallel_rows[at[2]++];
          std::printf("  record %zu: parallel_row removed %d kept %d ratio %.17g\n", k,
                      r.removed_row, r.kept_row, r.ratio);
          break;
        }
        case record_kind_t::row_addition: {
          const row_addition_record_t& r = ps.row_additions[at[3]++];
          std::printf("  record %zu: row_addition row %d equation %d factor %.17g\n", k, r.row,
                      r.equation_row, r.factor);
          break;
        }
        case record_kind_t::col_from_rows: {
          const col_from_rows_record_t& r = ps.col_from_rows[at[4]++];
          std::printf("  record %zu: col_from_rows kind %d dual %d\n", k, (int)r.kind, (int)r.dual);
          for (int32_t n = r.cols_begin; n < r.cols_end; ++n) {
            const record_col_t& rc = ps.record_cols[n];
            std::printf("    column x%d [%.17g, %.17g] prefer %.17g\n", rc.col, rc.lower, rc.upper,
                        rc.prefer);
          }
          int64_t coefficient = r.coefficients;
          for (int32_t n = r.rows_begin; n < r.rows_end; ++n) {
            const saved_row_t& row = ps.saved_rows[n];
            std::printf("    saved row %d: %.17g <=", row.row, row.lower);
            for (int64_t e = row.begin; e < row.end; ++e) {
              std::printf(" %+.17g x%d", ps.saved_entries.value[e], ps.saved_entries.col[e]);
            }
            std::printf(" <= %.17g\n", row.upper);
          }
          int64_t count = r.kind == col_from_rows_kind_t::forcing ? r.rows_end - r.rows_begin
                                                                  : r.cols_end - r.cols_begin;
          std::printf("    coefficients");
          for (int64_t n = 0; n < count; ++n) {
            std::printf(" %.17g", ps.record_coefficients[coefficient + n]);
          }
          std::printf("\n");
          break;
        }
      }
    }
  }
  if (carries && !point.empty() && (int32_t)point.size() == c.model.ncols) {
    std::vector<double> crushed, back;
    result.postsolve.crush(point, crushed);
    point_check_t pm = check_point(c.model, point);
    point_check_t pr = check_point(result.reduced, crushed);
    std::printf("POINT [%s] model: row violation %g bound %g integrality %g, exact_objective "
                "%.17g | crushed {",
                what.c_str(), pm.row_violation, pm.bound_violation, pm.integrality_violation,
                hk::exact_objective(c.model, point));
    for (size_t k = 0; k < crushed.size(); ++k) {
      std::printf("%s%.17g", k ? ", " : "", crushed[k]);
    }
    result.postsolve.postsolve(crushed, back);
    std::printf("}: row violation %g bound %g integrality %g, exact_objective %.17g | postsolved "
                "back {",
                pr.row_violation, pr.bound_violation, pr.integrality_violation,
                hk::exact_objective(result.reduced, crushed));
    for (size_t k = 0; k < back.size(); ++k) {
      std::printf("%s%.17g", k ? ", " : "", back[k]);
    }
    point_check_t pb = check_point(c.model, back);
    std::printf("}: row violation %g bound %g integrality %g, exact_objective %.17g\n",
                pb.row_violation, pb.bound_violation, pb.integrality_violation,
                hk::exact_objective(c.model, back));
  }
  if (!json.empty()) {
    FILE* f = std::fopen(json.c_str(), "w");
    std::fprintf(f, "{\"options\":\"%s\",\"status\":\"%s\",\"dual_findings\":%lld,\"oracle_ok\":%s,"
                    "\"oracle\":\"%s\",\n",
                 what.c_str(), status_name(result.status), (long long)result.dual_findings,
                 v.ok ? "true" : "false", v.message.c_str());
    std::fprintf(f, "\"feasibility\":%s,\"integrality\":%s,\n", hx(options.tol.feasibility).c_str(),
                 hx(options.tol.integrality).c_str());
    std::fprintf(f, "\"model\":%s,\n\"base\":%s,\n", model_json(c.model).c_str(),
                 model_json(c.base).c_str());
    std::fprintf(f, "\"row_scale\":%s,\"col_scale\":%s,\n", list<double>(c.row_scale, dbl).c_str(),
                 list<double>(c.col_scale, dbl).c_str());
    if (carries) {
      const postsolve_t& ps = result.postsolve;
      std::fprintf(f, "\"reduced\":%s,\n", model_json(result.reduced).c_str());
      std::fprintf(f, "\"col_origin\":%s,\"row_origin\":%s,\n",
                   list<int32_t>(ps.col_origin, i32).c_str(),
                   list<int32_t>(ps.row_origin, i32).c_str());
      std::fprintf(f, "\"forcing_rounding_units\":%s,\"interval_descending\":%d,\n",
                   hx(ps.forcing_rounding_units).c_str(), (int)ps.interval_descending);
      std::fprintf(f, "\"records\":[");
      size_t at[5] = {};
      for (size_t k = 0; k < ps.order.size(); ++k) {
        std::fprintf(f, "%s\n ", k ? "," : "");
        switch (ps.order[k]) {
          case record_kind_t::fixed_col: {
            const fixed_col_record_t& r = ps.fixed_cols[at[0]++];
            std::fprintf(f, "{\"kind\":\"fixed_col\",\"col\":%d,\"value\":%s}", r.col,
                         hx(r.value).c_str());
            break;
          }
          case record_kind_t::alias: {
            const alias_record_t& r = ps.aliases[at[1]++];
            std::fprintf(f, "{\"kind\":\"alias\",\"col\":%d,\"rep\":%d,\"row\":%d,\"scale\":%s,"
                            "\"offset\":%s,\"origin\":%d}",
                         r.col, r.rep, r.row, hx(r.scale).c_str(), hx(r.offset).c_str(),
                         (int)r.origin);
            break;
          }
          case record_kind_t::parallel_row: {
            const parallel_row_record_t& r = ps.parallel_rows[at[2]++];
            std::fprintf(f, "{\"kind\":\"parallel_row\",\"removed_row\":%d,\"kept_row\":%d,"
                            "\"ratio\":%s}",
                         r.removed_row, r.kept_row, hx(r.ratio).c_str());
            break;
          }
          case record_kind_t::row_addition: {
            const row_addition_record_t& r = ps.row_additions[at[3]++];
            std::fprintf(f, "{\"kind\":\"row_addition\",\"row\":%d,\"equation_row\":%d,"
                            "\"factor\":%s}",
                         r.row, r.equation_row, hx(r.factor).c_str());
            break;
          }
          case record_kind_t::col_from_rows: {
            const col_from_rows_record_t& r = ps.col_from_rows[at[4]++];
            std::fprintf(f, "{\"kind\":\"col_from_rows\",\"sub\":%d,\"dual\":%d,\"cols\":[",
                         (int)r.kind, (int)r.dual);
            for (int32_t n = r.cols_begin; n < r.cols_end; ++n) {
              const record_col_t& rc = ps.record_cols[n];
              std::fprintf(f, "%s{\"col\":%d,\"lower\":%s,\"upper\":%s,\"prefer\":%s}",
                           n > r.cols_begin ? "," : "", rc.col, hx(rc.lower).c_str(),
                           hx(rc.upper).c_str(), hx(rc.prefer).c_str());
            }
            std::fprintf(f, "],\"rows\":[");
            for (int32_t n = r.rows_begin; n < r.rows_end; ++n) {
              const saved_row_t& row = ps.saved_rows[n];
              std::fprintf(f, "%s{\"row\":%d,\"lower\":%s,\"upper\":%s,\"entries\":[",
                           n > r.rows_begin ? "," : "", row.row, hx(row.lower).c_str(),
                           hx(row.upper).c_str());
              for (int64_t e = row.begin; e < row.end; ++e) {
                std::fprintf(f, "%s[%d,%s]", e > row.begin ? "," : "", ps.saved_entries.col[e],
                             hx(ps.saved_entries.value[e]).c_str());
              }
              std::fprintf(f, "]}");
            }
            int64_t count = r.kind == col_from_rows_kind_t::forcing ? r.rows_end - r.rows_begin
                                                                    : r.cols_end - r.cols_begin;
            std::fprintf(f, "],\"coefficients\":[");
            for (int64_t n = 0; n < count; ++n) {
              std::fprintf(f, "%s%s", n ? "," : "",
                           hx(ps.record_coefficients[r.coefficients + n]).c_str());
            }
            std::fprintf(f, "]}");
            break;
          }
        }
      }
      std::fprintf(f, "\n]\n");
    } else {
      std::fprintf(f, "\"records\":[]\n");
    }
    std::fprintf(f, "}\n");
    std::fclose(f);
  }
  return v.ok ? 0 : 1;
}
