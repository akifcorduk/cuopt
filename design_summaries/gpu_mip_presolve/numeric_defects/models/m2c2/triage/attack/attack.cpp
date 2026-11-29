// attack.cpp: models built around the path of campaign seed 7100182910335 (an equation
// subtracted from a row that is parallel to it up to singleton columns, with row factors that
// give a factor that is no double), run at the DEFAULT options (options_t()) and judged by the
// campaign's oracle (tests/oracle.cpp of afffe2113).
//
//   attack <first seed> <count> [--mode <n>] [--show <n>]
//
// Per seed one base model with integer data and one integer factor per row (oracle::make_case):
//   core columns x0 .. (2 or 3 of them; x0 a line column one time in two, else integers with
//   bounds up to 3 apart, one of them fixed now and then);
//   one equation E over the core; now and then a second row that is a multiple of E;
//   one or two targets: m * core of E plus one to three singleton columns (integer with bounds
//   1 to 3 apart, or one continuous column when the row has no line column), as an equation, an
//   inequality or a range, with a side that the model's points meet, or one or two off;
//   costs in [-3, 3]; row factors from a list that reaches 1e9 + 7 (the profile stops at 2^20).
// mode 1: also |m| of 10, 100, 1000 (singleton coefficients small next to the core) and sides
//         up to 1e4 times larger (larger residues).
// Each model is run at the defaults; a failure of the oracle is run again with every family off
// (the engine then returns the model unchanged): a failure there is the oracle's own and is
// counted apart. The same model is run with the row rules and row tightening off, where the
// residue row of the seed stays: the count shows that the generator reaches the path.
// With GPRS_SUB_COUNT=1 the hand build prints how many subtractions left a side that differs
// from the exact one.

#include <gprs/presolve.hpp>
#include <gprs/state.hpp>

#include ORACLE_HEADER

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace gprs;

namespace {

struct row_t {
  double lower, upper;
  std::vector<std::pair<int32_t, double>> entries;
};

struct draft_t {
  std::vector<row_t> rows;
  std::vector<double> lower, upper, cost;
  std::vector<uint8_t> type;
  int32_t add_col(double lo, double hi, double c, uint8_t t)
  {
    lower.push_back(lo);
    upper.push_back(hi);
    cost.push_back(c);
    type.push_back(t);
    return (int32_t)lower.size() - 1;
  }
};

model_t to_model(const draft_t& d)
{
  model_t m;
  m.nrows = d.rows.size();
  m.ncols = d.lower.size();
  m.row_start.push_back(0);
  for (const row_t& r : d.rows) {
    std::map<int32_t, double> sorted(r.entries.begin(), r.entries.end());
    for (auto& e : sorted) {
      m.col_index.push_back(e.first);
      m.value.push_back(e.second);
    }
    m.row_start.push_back(m.value.size());
    m.row_lower.push_back(r.lower);
    m.row_upper.push_back(r.upper);
  }
  m.col_lower = d.lower;
  m.col_upper = d.upper;
  m.cost      = d.cost;
  m.col_type  = d.type;
  return m;
}

std::string number(double v)
{
  if (v == inf) { return "inf"; }
  if (v == -inf) { return "-inf"; }
  char buffer[64];
  std::snprintf(buffer, sizeof buffer, "%.17g", v);
  return buffer;
}

std::string model_text(const model_t& m)
{
  std::string out = std::to_string(m.nrows) + " " + std::to_string(m.ncols) + " " +
                    number(m.objective_offset) + "\n";
  for (int32_t i = 0; i < m.nrows; ++i) {
    out += number(m.row_lower[i]) + " " + number(m.row_upper[i]) + " " +
           std::to_string(m.row_start[i + 1] - m.row_start[i]);
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      out += " " + std::to_string(m.col_index[e]) + " " + number(m.value[e]);
    }
    out += "\n";
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    out += number(m.col_lower[j]) + " " + number(m.col_upper[j]) + " " + number(m.cost[j]) + " " +
           std::to_string((int)m.col_type[j]) + "\n";
  }
  return out;
}

const double factors[] = {1.,        1.,        1.,         2.,         3.,        5.,
                          6.,        7.,        10.,        100.,       1000.,     12345.,
                          65537.,    262144.,   524288.,    600000.,    999999.,   1000003.,
                          1048576.,  2097152.,  3999999.,   4166666.,   8388608.,  9999991.,
                          33333333., 99999989., 100000000., 123456789., 536870912., 1000000007.};
constexpr int32_t factor_count = sizeof factors / sizeof factors[0];

int32_t sign(oracle::rng_t& r) { return r.chance(0.5) ? 1 : -1; }

oracle::case_t draw(uint64_t seed, int mode)
{
  oracle::rng_t r(seed * 0x9e3779b97f4a7c15ull + 12345);
  draft_t d;
  int32_t ncore = 2 + (r.chance(0.3) ? 1 : 0);
  bool x0_line  = r.chance(0.5);
  std::vector<double> point;  // a point of the core
  for (int32_t j = 0; j < ncore; ++j) {
    double cost = r.chance(0.3) ? 0. : sign(r) * r.uniform(1, 3);
    if (j == 0 && x0_line) {
      int32_t kind = r.uniform(0, 3);
      double lo = kind == 0 || kind == 2 ? -inf : -r.uniform(0, 3);
      double hi = kind == 0 || kind == 1 ? inf : r.uniform(0, 12);
      d.add_col(lo, hi, cost, 0);
      double v = r.uniform(0, 9);
      if (lo > -inf && v < lo) { v = lo; }
      if (hi < inf && v > hi) { v = hi; }
      point.push_back(v);
    } else {
      int32_t lo = r.uniform(-3, 3);
      int32_t w  = r.chance(0.1) ? 0 : r.uniform(1, 3);
      if (r.chance(0.1)) { lo = r.uniform(8, 12); }
      d.add_col(lo, lo + w, cost, 1);
      point.push_back(lo + r.uniform(0, w));
    }
  }
  std::vector<double> a(ncore);
  double b = 0.;
  for (int32_t j = 0; j < ncore; ++j) {
    a[j] = sign(r) * r.uniform(1, 3);
    b += a[j] * point[j];
  }
  double side_scale = 1.;
  if (mode == 1 && r.chance(0.5)) {
    const double scales[] = {10., 100., 1000., 10000.};
    side_scale = scales[r.uniform(0, 3)];
  }
  // E
  {
    row_t e;
    for (int32_t j = 0; j < ncore; ++j) {
      e.entries.push_back({j, a[j]});
    }
    e.lower = e.upper = b;
    d.rows.push_back(e);
  }
  if (r.chance(0.3)) {
    row_t e;
    double m = sign(r) * r.uniform(1, 3);
    for (int32_t j = 0; j < ncore; ++j) {
      e.entries.push_back({j, m * a[j]});
    }
    int32_t kind = r.uniform(0, 2);
    double v = m * b;
    e.lower = kind == 2 ? -inf : v;
    e.upper = kind == 1 ? inf : v;
    d.rows.push_back(e);
  }
  int32_t targets = 1 + (r.chance(0.4) ? 1 : 0);
  for (int32_t t = 0; t < targets; ++t) {
    row_t row;
    double m = sign(r) * r.uniform(1, 3);
    if (mode == 1 && r.chance(0.3)) {
      const double big[] = {10., 100., 1000.};
      m = sign(r) * big[r.uniform(0, 2)];
    }
    double v = m * b;
    for (int32_t j = 0; j < ncore; ++j) {
      row.entries.push_back({j, m * a[j]});
    }
    int32_t singles = 1 + (r.chance(0.35) ? 1 : 0) + (r.chance(0.1) ? 1 : 0);
    bool has_line   = x0_line;
    for (int32_t s = 0; s < singles; ++s) {
      double c    = sign(r) * r.uniform(1, 3);
      double cost = r.chance(0.3) ? 0. : sign(r) * r.uniform(1, 3);
      if (!has_line && r.chance(0.4)) {
        has_line = true;
        int32_t kind = r.uniform(0, 3);
        double lo = kind == 0 || kind == 2 ? -inf : -r.uniform(0, 3);
        double hi = kind == 0 || kind == 1 ? inf : r.uniform(0, 5);
        int32_t col = d.add_col(lo, hi, cost, 0);
        double at = 0.;
        if (lo > -inf && at < lo) { at = lo; }
        if (hi < inf && at > hi) { at = hi; }
        row.entries.push_back({col, c});
        v += c * at;
      } else {
        int32_t lo  = r.uniform(-3, 3);
        int32_t w   = r.uniform(1, 3);
        int32_t col = d.add_col(lo, lo + w, cost, 1);
        row.entries.push_back({col, c});
        v += c * (lo + r.uniform(0, w));
      }
    }
    if (!r.chance(0.7)) { v += sign(r) * r.uniform(1, 2); }
    int32_t kind = r.uniform(0, 9);
    if (kind < 6) {
      row.lower = row.upper = v;
    } else if (kind < 8) {
      row.lower = -inf;
      row.upper = v;
    } else if (kind < 9) {
      row.lower = v;
      row.upper = inf;
    } else {
      row.lower = v - r.uniform(1, 3);
      row.upper = v;
    }
    d.rows.push_back(row);
  }
  // Row order: E first, or a random rotation.
  if (r.chance(0.5)) {
    int32_t shift = r.uniform(0, (int32_t)d.rows.size() - 1);
    std::vector<row_t> rows;
    for (size_t i = 0; i < d.rows.size(); ++i) {
      rows.push_back(d.rows[(i + shift) % d.rows.size()]);
    }
    d.rows = rows;
  }
  model_t base = to_model(d);
  std::vector<double> rs(base.nrows), cs(base.ncols, 1.);
  for (int32_t i = 0; i < base.nrows; ++i) {
    rs[i] = r.chance(0.2) ? 1. : factors[r.uniform(0, factor_count - 1)];
    if (side_scale != 1. && r.chance(0.5)) { rs[i] *= 1.; }
  }
  if (side_scale != 1.) {
    // Larger sides: every side and every bound of an integer column of the core stays; the
    // equation and its multiples get the side times the scale through a shifted line column
    // only when x0 is a line column (its value scales with the side).
    if (x0_line && d.lower[0] == -inf && d.upper[0] == inf) {
      for (int32_t i = 0; i < base.nrows; ++i) {
        // row = m * (a x) + singles: shift x0 by (side_scale - 1) * point[0]: side moves by
        // coefficient of x0 times that.
        for (int64_t e = base.row_start[i]; e < base.row_start[i + 1]; ++e) {
          if (base.col_index[e] != 0) { continue; }
          double move = base.value[e] * (side_scale - 1.) * (point[0] + 1.);
          if (base.row_lower[i] > -inf) { base.row_lower[i] += move; }
          if (base.row_upper[i] < inf) { base.row_upper[i] += move; }
        }
      }
    }
  }
  return oracle::make_case(base, rs, cs);
}

bool non_dyadic_addition(const result_t& r, double& factor)
{
  for (const row_addition_record_t& a : r.postsolve.row_additions) {
    int e;
    double mant = std::frexp(std::fabs(a.factor), &e);
    if (mant != 0.5) {
      factor = a.factor;
      return true;
    }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::fprintf(stderr, "usage: attack <first seed> <count> [--mode <n>] [--show <n>]\n");
    return 2;
  }
  uint64_t first = std::strtoull(argv[1], nullptr, 10), count = std::strtoull(argv[2], nullptr, 10);
  int mode = 0;
  long long show = 20;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) { mode = std::atoi(argv[++i]); }
    if (!std::strcmp(argv[i], "--show") && i + 1 < argc) { show = std::atoll(argv[++i]); }
  }
  options_t defaults;
  defaults.phase_hashes = false;
  // ATTACK_OFF=<family>[,<family>]: the "defaults" of this run with those families off.
  if (const char* off = std::getenv("ATTACK_OFF")) {
    std::string list = off;
    for (int32_t f = 0; f < rule::count; ++f) {
      if (("," + list + ",").find(std::string(",") + rule_name(f) + ",") != std::string::npos) {
        defaults.enabled[f] = false;
      }
    }
  }
  options_t nothing = defaults;
  nothing.enabled.fill(false);
  options_t residue = defaults;
  residue.enabled[rule::row_rules]  = false;
  residue.enabled[rule::tightening] = false;
  options_t one_round = defaults;
  one_round.max_rounds = 1;

  long long models = 0, outside = 0, base_infeasible_or_other = 0, with_addition = 0;
  long long default_fail = 0, default_fail_oracle = 0, default_fail_engine = 0;
  long long default_fail_engine_huge = 0, default_fail_engine_path = 0;
  long long residue_fail = 0, residue_fail_with_addition = 0, one_round_fail = 0, one_round_fail_with_addition = 0;
  long long statuses[8] = {};
  std::map<std::string, long long> messages;
  for (uint64_t s = first; s < first + count; ++s) {
    oracle::case_t c = draw(s, mode);
    if (!well_formed(c.base) || !well_formed(c.model)) {
      ++base_infeasible_or_other;
      continue;
    }
    result_t r          = presolve(c.model, defaults);
    oracle::verdict_t v = oracle::check_result(c, defaults, r);
    if (!v.ok && v.message.find("the base model is outside the oracle class") != std::string::npos) {
      ++outside;
      continue;
    }
    ++models;
    statuses[(int)r.status] += 1;
    double factor = 0.;
    bool addition = non_dyadic_addition(r, factor);
    with_addition += addition;
    if (!v.ok) {
      ++default_fail;
      result_t r0          = presolve(c.model, nothing);
      oracle::verdict_t v0 = oracle::check_result(c, nothing, r0);
      bool own             = !v0.ok;
      default_fail_oracle += own;
      default_fail_engine += !own;
      double largest = 0.;
      for (double f : c.row_scale) {
        largest = std::fmax(largest, f);
      }
      bool huge = largest >= 5e8;
      default_fail_engine_huge += !own && huge;
      default_fail_engine_path += !own && !huge && addition;
      std::string key = std::string(own ? "oracle's own (fails with every family off)" : "ENGINE") +
                        (huge ? ", a row factor of 5e8 or more: " : ", every row factor below 5e8: ") +
                        (addition ? "with such a subtraction: " : "without such a subtraction: ") +
                        v.message.substr(0, v.message.find_first_of(":{0123456789"));
      messages[key] += 1;
      double coefficient = 0.;
      for (double a : c.model.value) {
        coefficient = std::fmax(coefficient, std::fabs(a));
      }
      double side = 0.;
      for (int32_t i = 0; i < c.model.nrows; ++i) {
        if (std::isfinite(c.model.row_lower[i])) { side = std::fmax(side, std::fabs(c.model.row_lower[i])); }
        if (std::isfinite(c.model.row_upper[i])) { side = std::fmax(side, std::fabs(c.model.row_upper[i])); }
      }
      std::printf("FAILSEED %llu %s %s | largest row factor %.17g, largest |coefficient| %.17g, largest |side| %.17g | %s | %s\n",
                  (unsigned long long)s, own ? "own" : "engine", huge ? "huge" : "below", largest, coefficient, side,
                  status_name(r.status), v.message.substr(0, 150).c_str());
      if (!own && !huge && show-- > 0) {
        std::printf("DEFAULT-FAIL seed %llu mode %d: %s | status %s | subtraction with a factor that is no power of two: %d (%.17g)\n",
                    (unsigned long long)s, mode, v.message.c_str(), status_name(r.status), (int)addition, factor);
        std::printf("%s# row scales:", model_text(c.base).c_str());
        for (double f : c.row_scale) {
          std::printf(" %.17g", f);
        }
        std::printf("\n");
      }
    }
    result_t rr          = presolve(c.model, residue);
    oracle::verdict_t vr = oracle::check_result(c, residue, rr);
    if (!vr.ok && vr.message.find("outside the oracle class") == std::string::npos) {
      ++residue_fail;
      double f2;
      residue_fail_with_addition += non_dyadic_addition(rr, f2);
    }
    result_t r1          = presolve(c.model, one_round);
    oracle::verdict_t v1 = oracle::check_result(c, one_round, r1);
    if (!v1.ok && v1.message.find("outside the oracle class") == std::string::npos) {
      ++one_round_fail;
      double f2;
      one_round_fail_with_addition += non_dyadic_addition(r1, f2);
    }
  }
  std::printf("attack mode %d: seeds %llu..%llu | models in the oracle class %lld | base outside the class %lld | not well formed %lld\n",
              mode, (unsigned long long)first, (unsigned long long)(first + count - 1), models, outside,
              base_infeasible_or_other);
  std::printf("  defaults: results with a subtraction whose factor is no power of two %lld | oracle failures %lld: the oracle's own %lld, ENGINE %lld (of them in a model with a row factor of 5e8 or more %lld; with every factor below 5e8 %lld, of which with such a subtraction %lld)\n",
              with_addition, default_fail, default_fail_oracle, default_fail_engine, default_fail_engine_huge,
              default_fail_engine - default_fail_engine_huge, default_fail_engine_path);
  std::printf("  defaults with the row rules and row tightening off: oracle failures %lld, of them with such a subtraction %lld\n",
              residue_fail, residue_fail_with_addition);
  std::printf("  defaults with max_rounds 1: oracle failures %lld, of them with such a subtraction %lld\n",
              one_round_fail, one_round_fail_with_addition);
  for (auto& m : messages) {
    std::printf("  %lld x %s\n", m.second, m.first.c_str());
  }
  return default_fail_engine - default_fail_engine_huge != 0;
}
