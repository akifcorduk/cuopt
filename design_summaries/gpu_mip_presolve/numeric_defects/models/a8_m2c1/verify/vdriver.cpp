// Verifier's driver (own code): one model from a text file, options from flags, the engine's result
// in full digits, and the oracle's verdict.
//   vdriver --model <file> [--variant <seed>] [--switches <seed> <table>] [--off f] [--on f]
//           [--only a,b,c] [--sub-off n] [--sub-on n] [--primal-only 0|1] [--merge-integers k]
//           [--cancellation x] [--feasibility x] [--max-rounds n] [--quiet]
// Model file: tokens "nrows N ncols N row_start ... col_index ... value ... row_lower ... row_upper
// ... col_lower ... col_upper ... cost ... col_type ... offset x"; inf / -inf allowed; hex floats ok.
#include "../tests/oracle.hpp"
#include "switch_values.hpp"

#include <gprs/presolve.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace gprs;

static options_t variant(uint64_t seed)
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

static double num(const std::string& t)
{
  if (t == "inf" || t == "+inf") { return inf; }
  if (t == "-inf") { return -inf; }
  return std::strtod(t.c_str(), nullptr);
}

static bool read_model(const char* path, model_t& m)
{
  std::ifstream in(path);
  if (!in) { return false; }
  std::string t, key;
  std::map<std::string, std::vector<std::string>> kv;
  while (in >> t) {
    if (t[0] == '#') {
      std::getline(in, t);
      continue;
    }
    bool is_key = std::isalpha((unsigned char)t[0]) && t != "inf";
    if (is_key) {
      key = t;
      kv[key];
    } else {
      kv[key].push_back(t);
    }
  }
  m.nrows = std::atoi(kv["nrows"][0].c_str());
  m.ncols = std::atoi(kv["ncols"][0].c_str());
  for (auto& s : kv["row_start"]) m.row_start.push_back(std::atoll(s.c_str()));
  for (auto& s : kv["col_index"]) m.col_index.push_back(std::atoi(s.c_str()));
  for (auto& s : kv["value"]) m.value.push_back(num(s));
  for (auto& s : kv["row_lower"]) m.row_lower.push_back(num(s));
  for (auto& s : kv["row_upper"]) m.row_upper.push_back(num(s));
  for (auto& s : kv["col_lower"]) m.col_lower.push_back(num(s));
  for (auto& s : kv["col_upper"]) m.col_upper.push_back(num(s));
  for (auto& s : kv["cost"]) m.cost.push_back(num(s));
  for (auto& s : kv["col_type"]) m.col_type.push_back((uint8_t)std::atoi(s.c_str()));
  m.objective_offset = kv.count("offset") && !kv["offset"].empty() ? num(kv["offset"][0]) : 0.;
  return true;
}

static void print_model(const char* title, const model_t& m)
{
  std::printf("%s: %d rows, %d cols, %lld nnz, offset %.17g (%a)\n", title, m.nrows, m.ncols,
              (long long)m.nnz(), m.objective_offset, m.objective_offset);
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::printf("  row %d: %.17g <=", i, m.row_lower[i]);
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      std::printf(" %+.17g (%a) x%d", m.value[e], m.value[e], m.col_index[e]);
    }
    std::printf(" <= %.17g (%a)\n", m.row_upper[i], m.row_upper[i]);
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::printf("  col %d: [%.17g, %.17g] cost %.17g %s\n", j, m.col_lower[j], m.col_upper[j],
                m.cost[j], m.col_type[j] ? "int" : "cont");
  }
}

static int rule_index(const char* name)
{
  for (int32_t r = 0; r < rule::count; ++r) {
    if (!std::strcmp(name, rule_name(r))) { return r; }
  }
  std::fprintf(stderr, "no rule family %s\n", name);
  std::exit(2);
}

static int sub_index(const char* name)
{
  for (int32_t r = 0; r < sub_rule::count; ++r) {
    if (!std::strcmp(name, sub_rule_name(r))) { return r; }
  }
  std::fprintf(stderr, "no reduction %s\n", name);
  std::exit(2);
}

int main(int argc, char** argv)
{
  model_t m;
  options_t o;
  bool quiet = false, have = false;
  std::vector<std::string> notes;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next     = [&]() { return argv[++i]; };
    if (a == "--model") {
      have = read_model(next(), m);
    } else if (a == "--variant") {
      o = variant(std::strtoull(next(), nullptr, 10));
    } else if (a == "--switches") {
      uint64_t seed = std::strtoull(next(), nullptr, 10);
      int table     = std::atoi(next());
      std::vector<uint8_t> drawn;
      gprs_tools::draw_switches(seed, table, o, drawn);
      std::string s = "drawn:";
      for (size_t k = 0; k < drawn.size(); ++k) {
        if (drawn[k]) { s += std::string(" ") + gprs_tools::switch_value((int32_t)k).name; }
      }
      notes.push_back(s);
    } else if (a == "--off") {
      o.enabled[rule_index(next())] = false;
    } else if (a == "--on") {
      o.enabled[rule_index(next())] = true;
    } else if (a == "--only") {
      o.enabled.fill(false);
      std::stringstream ss(next());
      std::string f;
      while (std::getline(ss, f, ',')) {
        o.enabled[rule_index(f.c_str())] = true;
      }
    } else if (a == "--sub-off") {
      o.sub_enabled[sub_index(next())] = false;
    } else if (a == "--sub-on") {
      o.sub_enabled[sub_index(next())] = true;
    } else if (a == "--primal-only") {
      o.primal_only = std::atoi(next()) != 0;
    } else if (a == "--merge-integers") {
      o.merge_integers = (merge_integers_t)std::atoi(next());
    } else if (a == "--cancellation") {
      o.tol.cancellation = num(next());
    } else if (a == "--feasibility") {
      o.tol.feasibility = num(next());
    } else if (a == "--max-rounds") {
      o.max_rounds = std::atoi(next());
    } else if (a == "--max-cascade-passes") {
      o.max_cascade_passes = std::atoi(next());
    } else if (a == "--budget") {
      int r = rule_index(next());
      double pa = num(next()), st = num(next());
      long long fl = std::atoll(next());
      o.budget[r] = budget_t{pa, st, fl};
    } else if (a == "--skew-units") {
      o.parallel_skew_units = num(next());
    } else if (a == "--unequal-sides") {
      o.parallel_unequal_sides = std::atoi(next()) != 0;
    } else if (a == "--budget-tiny") {
      int w = std::atoi(next());
      for (budget_t& b : o.budget) {
        b = w ? budget_t{0.25, 0.125, 0} : budget_t{0., 0., 20};
      }
    } else if (a == "--rebuild") {
      double f                 = num(next());
      o.rebuild_dead_fraction  = f;
      o.rebuild_fixed_fraction = f;
    } else if (a == "--quiet") {
      quiet = true;
    } else {
      std::fprintf(stderr, "unknown flag %s\n", a.c_str());
      return 2;
    }
  }
  if (!have || !well_formed(m)) {
    std::fprintf(stderr, "no well-formed model\n");
    return 2;
  }
  if (!quiet) {
    std::printf("options: off:");
    for (int32_t r = 0; r < rule::count; ++r) {
      if (!o.enabled[r]) { std::printf(" %s", rule_name(r)); }
    }
    std::printf(" | sub off:");
    for (int32_t s = 0; s < sub_rule::count; ++s) {
      if (!o.sub_enabled[s]) { std::printf(" %s", sub_rule_name(s)); }
    }
    std::printf(" | primal_only %d merge_integers %d max_rounds %d max_cascade_passes %d "
                "alias_scale_limit %g probing_balance %g rebuild %g/%g budget0 %g/%g/%lld\n",
                (int)o.primal_only, (int)o.merge_integers, o.max_rounds, o.max_cascade_passes,
                o.alias_scale_limit, o.probing_balance, o.rebuild_dead_fraction,
                o.rebuild_fixed_fraction, o.budget[0].passes, o.budget[0].stall_passes,
                (long long)o.budget[0].floor);
    for (auto& s : notes) std::printf("%s\n", s.c_str());
    print_model("model", m);
  }
  oracle::case_t c = oracle::make_case(m, {}, {});
  result_t r       = presolve(c.model, o);
  std::printf("status %s hash %016llx stack %016llx rounds %d fixed_point %d dual_findings %lld | findings",
              status_name(r.status), (unsigned long long)r.hash,
              (unsigned long long)postsolve_hash(r.postsolve), r.rounds, (int)r.fixed_point,
              (long long)r.dual_findings);
  for (int32_t k = 0; k < rule::count; ++k) {
    if (r.stats[k].findings) { std::printf(" %s %lld", rule_name(k), (long long)r.stats[k].findings); }
  }
  std::printf("\n");
  if (!quiet) {
    print_model("reduced", r.reduced);
    const postsolve_t& ps = r.postsolve;
    size_t nf = 0, na = 0;
    std::printf("stack (%zu records):\n", ps.order.size());
    for (record_kind_t k : ps.order) {
      if (k == record_kind_t::fixed_col) {
        const auto& f = ps.fixed_cols[nf++];
        std::printf("  fixed x%d = %.17g (%a)\n", f.col, f.value, f.value);
      } else if (k == record_kind_t::alias) {
        const auto& f = ps.aliases[na++];
        std::printf("  alias x%d = %.17g (%a) x%d + %.17g (%a), row %d origin %d\n", f.col, f.scale,
                    f.scale, f.rep, f.offset, f.offset, f.row, (int)f.origin);
      } else {
        std::printf("  record kind %d\n", (int)k);
      }
    }
  }
  // Both optima by the project's oracle.
  std::vector<uint8_t> line;
  if (oracle::classify_widest(c.base, oracle::check_max_assignments, line)) {
    oracle::solution_t s = oracle::solve(c.base, line);
    std::printf("base: outcome %d objective %.17g x", (int)s.outcome, s.objective);
    for (double v : s.x) std::printf(" %.17g", v);
    std::printf("\n");
  } else {
    std::printf("base: outside the oracle class\n");
  }
  if (r.status == status_t::reduced || r.status == status_t::unchanged ||
      r.status == status_t::reduced_to_empty) {
    std::vector<uint8_t> rl;
    model_t in_class;
    if (oracle::into_class(r.reduced, oracle::check_max_assignments, in_class, rl)) {
      oracle::solution_t s = oracle::solve(in_class, rl);
      std::printf("reduced: outcome %d objective %.17g x", (int)s.outcome, s.objective);
      for (double v : s.x) std::printf(" %.17g", v);
      std::printf("\n");
      if (s.outcome == oracle::outcome_t::optimal) {
        std::vector<double> x;
        r.postsolve.postsolve(s.x, x);
        point_check_t pc = check_point(c.model, x);
        std::printf("postsolved:");
        for (double v : x) std::printf(" %.17g", v);
        std::printf(" | objective %.17g row_violation %.3g bound_violation %.3g\n", pc.objective,
                    pc.row_violation, pc.bound_violation);
      }
    } else {
      std::printf("reduced: outside the oracle class\n");
    }
  }
  oracle::verdict_t v = oracle::check_result(c, o, r);
  std::printf("verdict %s%s%s\n", v.ok ? "ok" : "FAIL", v.ok ? "" : ": ", v.message.c_str());
  return v.ok ? 0 : 1;
}
