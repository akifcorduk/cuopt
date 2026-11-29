/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// gprs_numeric: the engine on small models for the exact judge of the numerical repair
// (tools/numeric/judge.py, README.md there), and the model and the options of a campaign seed.
// tools/gprs_fuzz.cpp is a part of this file, so that the profiles, the models with
// --singletons, --columns and --probing and the options of a seed (variant, draw_switches) are
// those of the campaign tool and no copies.
//
//   gprs_numeric gen <id> <profile> <seed> [--singletons] [--columns] [--probing]
//       prints the model that gprs_fuzz presolves for that seed (case_t::model) as M/C/R lines
//       and the base model as comment lines; no E line.
//   gprs_numeric code <profile> <seed> [--singletons] [--columns] [--probing] [--switches]
//       prints C++ statements for a unit test: the case of the seed in a variable `c`
//       (oracle::to_code) and its options in a variable `options` (every field of options_t
//       that differs from the default; with --switches the choices that gprs_fuzz draws).
//   gprs_numeric options <kind> [<argument>] [flags]
//       prints the options of an option set (the words of an O line behind the name of the
//       set) as C++ statements on a variable `options`, as code does.
//   gprs_numeric run [set,set,...|-] [flags]  < models  > results
//       Only the named sets, or all of them; the flags are added to the options of every set.
//       Input, per model:
//         M <id> <ncols> <nrows> [<offset>]
//         C <lower> <upper> <integer 0|1> <cost>          one per column
//         R <lower> <upper> <n> (<col> <value>) * n       one per row
//         O <set name> variant <seed> [flags]             the options of gprs_fuzz for the seed
//         O <set name> switches <seed> [flags]            the same with the choices of --switches
//         O <set name> only <family>[,<family>...] [flags]   those families alone
//         O <set name> off <family>[,<family>...] [flags]    every family but those
//         O <set name> flags [flags]                      the defaults
//         Q <set name> <values of the reduced columns>    a reduced point to postsolve
//         P <values of the columns>                       a point of the model to crush
//         E
//       [flags] are those of option_flags.hpp and --primal-only, behind the options of the
//       kind: a switch of the repair in its other position (--offset-low dropped).
//       Standard sets: default, primal, off_<family> for the eight families that are built.
//       Output, per model and set:
//         RES <id> <set> <status> fp <0|1> dual <n> rounds <n> findings <10 numbers>
//             primal <0|1> enabled <10 digits>
//         NS <set> <6 numbers>                            the counters of the numerical repair
//                                                         (numeric_stats_t, option_flags.hpp)
//         GC <set> (<guard> <count>) *                    the guard counters of the repair
//         SC <set> <0|1> ...                              the structure check (1: silent)
//         RM <ncols> <nrows> <offset> <low part of the offset>
//         RC <origin> <lower> <upper> <integer> <cost>;
//         RR <lower> <upper> <n> (<reduced col> <value>) * n
//         PS <set> <values of the original columns>       per Q of that set
//         CR <set> <values of the reduced columns>        per P
//         END <id>
//       BAD <id> for a model that is not well_formed.
// Numbers are read with strtod (decimal, hex float, inf) and printed with %a.
// Exit code 0 when it ran, 2 on a usage error or an unknown name.

// The parts of gprs_fuzz.cpp that this tool does not call. No pop: one compiler reads the
// setting where a function is declared, another at the end of the file.
#pragma GCC diagnostic ignored "-Wunused-function"

#define main gprs_fuzz_main
#include "gprs_fuzz.cpp"  // NOLINT
#undef main

#include "option_flags.hpp"

#include <iostream>
#include <sstream>

namespace {

struct set_t {
  std::string name;
  options_t options;
};

void put(double v)
{
  if (v == inf) {
    std::printf(" inf");
  } else if (v == -inf) {
    std::printf(" -inf");
  } else {
    std::printf(" %a", v);
  }
}

void print_model(const char* tag, const model_t& m, const std::string& id)
{
  std::printf("%sM %s %d %d %a\n", tag, id.c_str(), m.ncols, m.nrows, m.objective_offset);
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::printf("%sC", tag);
    put(m.col_lower[j]);
    put(m.col_upper[j]);
    std::printf(" %d", (int)m.col_type[j]);
    put(m.cost[j]);
    std::printf("\n");
  }
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::printf("%sR", tag);
    put(m.row_lower[i]);
    put(m.row_upper[i]);
    std::printf(" %lld", (long long)(m.row_start[i + 1] - m.row_start[i]));
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      std::printf(" %d", m.col_index[e]);
      put(m.value[e]);
    }
    std::printf("\n");
  }
}

// What gprs_fuzz makes of a seed.
// The seeds that the model files and the catalogue name with "switches" are seeds of campaigns
// that ran while the table of tools/switch_values.hpp had 17 values, so their choices are drawn
// from the first 17. A seed of a later campaign is drawn with --table <n> (command code) or
// with the option set "switches@<n> <seed>" (model file), n being a length the table has had.
constexpr int32_t stored_table_length = 17;

struct seed_flags_t {
  bool singletons = false;
  bool columns    = false;
  bool probing    = false;
  bool switches   = false;
  int32_t table   = stored_table_length;
};

seed_flags_t seed_flags(int argc, char** argv, int from)
{
  seed_flags_t f;
  for (int i = from; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--singletons")) { f.singletons = true; }
    if (!std::strcmp(argv[i], "--columns")) { f.columns = true; }
    if (!std::strcmp(argv[i], "--probing")) { f.probing = true; }
    if (!std::strcmp(argv[i], "--switches")) { f.switches = true; }
    if (!std::strcmp(argv[i], "--table") && i + 1 < argc) { f.table = std::atoi(argv[++i]); }
  }
  return f;
}

// The case of the seed as the main loop of gprs_fuzz makes it. False for an unknown profile.
bool seed_case(const char* only, uint64_t seed, const seed_flags_t& f, case_t& c)
{
  for (const profile_t& profile : profiles()) {
    if (std::strcmp(only, profile.name)) { continue; }
    generator_options_t generator = f.columns ? with_columns(profile.options) : profile.options;
    if (f.probing) { generator = with_probing(generator, false); }
    c = oracle::generate(seed, generator);
    if (f.singletons) { c = add_singletons(c, seed, profile.options); }
    return true;
  }
  std::fprintf(stderr, "gprs_numeric: no profile %s\n", only);
  return false;
}

int gen(int argc, char** argv)
{
  if (argc < 5) { return 2; }
  std::string id = argv[2];
  uint64_t seed  = std::strtoull(argv[4], nullptr, 10);
  case_t c;
  if (!seed_case(argv[3], seed, seed_flags(argc, argv, 5), c)) { return 2; }
  std::printf("# profile %s seed %llu variant %llu\n",
              argv[3],
              (unsigned long long)seed,
              (unsigned long long)(seed % 10));
  print_model("", c.model, id);
  print_model("# base ", c.base, id);
  return 0;
}

std::string code_number(double v)
{
  if (v == inf) { return "inf"; }
  if (v == -inf) { return "-inf"; }
  char text[40];
  std::snprintf(text, sizeof(text), "%.17g", v);
  std::string s = text;
  if (s.find_first_of(".en") == std::string::npos) { s += '.'; }
  return s;
}

// Statements that give a variable `options` of type options_t the values of o: one per field
// that differs from the default. Every field of options_t is listed here; a field that a
// later engine adds has to be added, or a seed that sets it gets a test with other options.
std::string options_code(const options_t& o)
{
  options_t d;
  std::string out = "  options_t options;\n";
  auto real       = [&](const char* name, double v, double def) {
    if (v != def) { out += std::string("  options.") + name + " = " + code_number(v) + ";\n"; }
  };
  auto same_budget = [](const budget_t& a, const budget_t& b) {
    return a.passes == b.passes && a.stall_passes == b.stall_passes && a.floor == b.floor;
  };
  auto budget_code = [](const budget_t& b) {
    return "budget_t{" + code_number(b.passes) + ", " + code_number(b.stall_passes) + ", " +
           std::to_string(b.floor) + "}";
  };
  // One budget for every family, as the small budgets of a seed are.
  bool one_budget = !same_budget(o.budget[0], d.budget[0]);
  for (int32_t r = 1; r < rule::count; ++r) {
    one_budget = one_budget && same_budget(o.budget[r], o.budget[0]);
  }
  auto whole = [&](const char* name, int64_t v, int64_t def) {
    if (v != def) { out += std::string("  options.") + name + " = " + std::to_string(v) + ";\n"; }
  };
  auto flag = [&](const char* name, bool v, bool def) {
    if (v != def) { out += std::string("  options.") + name + (v ? " = true;\n" : " = false;\n"); }
  };
  auto choice = [&](const char* name, const char* type, int v, int def) {
    if (v != def) {
      out += std::string("  options.") + name + " = (" + type + ")" + std::to_string(v) + ";\n";
    }
  };
  real("tol.feasibility", o.tol.feasibility, d.tol.feasibility);
  real("tol.dual", o.tol.dual, d.tol.dual);
  real("tol.zero", o.tol.zero, d.tol.zero);
  real("tol.integrality", o.tol.integrality, d.tol.integrality);
  real("tol.infinite_term", o.tol.infinite_term, d.tol.infinite_term);
  real("tol.activity_error_share", o.tol.activity_error_share, d.tol.activity_error_share);
  real("tol.implied_bound_step", o.tol.implied_bound_step, d.tol.implied_bound_step);
  real("tol.side_error", o.tol.side_error, d.tol.side_error);
  real("tol.cancellation", o.tol.cancellation, d.tol.cancellation);
  real("tol.integral_drift_share", o.tol.integral_drift_share, d.tol.integral_drift_share);
  flag("primal_only", o.primal_only, d.primal_only);
  for (int32_t r = 0; r < rule::count; ++r) {
    if (!o.enabled[r]) {
      out += std::string("  options.enabled[rule::") + rule_name(r) + "] = false;\n";
    }
    if (!one_budget && !same_budget(o.budget[r], d.budget[r])) {
      out += std::string("  options.budget[rule::") + rule_name(r) +
             "] = " + budget_code(o.budget[r]) + ";\n";
    }
  }
  if (one_budget) { out += "  options.budget.fill(" + budget_code(o.budget[0]) + ");\n"; }
  for (int32_t s = 0; s < sub_rule::count; ++s) {
    if (!o.sub_enabled[s]) {
      out += std::string("  options.sub_enabled[sub_rule::") + sub_rule_name(s) + "] = false;\n";
    }
  }
  choice("merge_integers", "merge_integers_t", (int)o.merge_integers, (int)d.merge_integers);
  real("saved_row_factor", o.saved_row_factor, d.saved_row_factor);
  real("pivot_growth_limit", o.pivot_growth_limit, d.pivot_growth_limit);
  whole("lock_alias_row_limit", o.lock_alias_row_limit, d.lock_alias_row_limit);
  real("alias_scale_limit", o.alias_scale_limit, d.alias_scale_limit);
  real("probing_balance", o.probing_balance, d.probing_balance);
  real("probing_slack", o.probing_slack, d.probing_slack);
  whole("max_rounds", o.max_rounds, d.max_rounds);
  whole("max_cascade_passes", o.max_cascade_passes, d.max_cascade_passes);
  real("time_limit", o.time_limit, d.time_limit);
  real("rebuild_dead_fraction", o.rebuild_dead_fraction, d.rebuild_dead_fraction);
  real("rebuild_fixed_fraction", o.rebuild_fixed_fraction, d.rebuild_fixed_fraction);
  whole("parallel_bucket_limit", o.parallel_bucket_limit, d.parallel_bucket_limit);
  flag("near_parallel_rows", o.near_parallel_rows, d.near_parallel_rows);
  flag("parallel_keep_larger", o.parallel_keep_larger, d.parallel_keep_larger);
  real("parallel_drift_share", o.parallel_drift_share, d.parallel_drift_share);
  real("parallel_tolerance_share", o.parallel_tolerance_share, d.parallel_tolerance_share);
  real("parallel_side_share", o.parallel_side_share, d.parallel_side_share);
  flag("parallel_unequal_sides", o.parallel_unequal_sides, d.parallel_unequal_sides);
  real("parallel_skew_units", o.parallel_skew_units, d.parallel_skew_units);
  flag("phase_hashes", o.phase_hashes, d.phase_hashes);
  flag("dual_integer_pivots", o.dual_integer_pivots, d.dual_integer_pivots);
  flag("primal_projections", o.primal_projections, d.primal_projections);
  choice("growth_ratio", "growth_ratio_t", (int)o.growth_ratio, (int)d.growth_ratio);
  flag("zero_cost_one_sided", o.zero_cost_one_sided, d.zero_cost_one_sided);
  flag("zero_cost_whole_row", o.zero_cost_whole_row, d.zero_cost_whole_row);
  choice("singleton_order", "singleton_order_t", (int)o.singleton_order, (int)d.singleton_order);
  choice("interval_start", "interval_start_t", (int)o.interval_start, (int)d.interval_start);
  choice("interval_order", "interval_order_t", (int)o.interval_order, (int)d.interval_order);
  real("forcing_rounding_units", o.forcing_rounding_units, d.forcing_rounding_units);
  real("side_guard_scale", o.side_guard_scale, d.side_guard_scale);
  flag("singleton_cols_early", o.singleton_cols_early, d.singleton_cols_early);
  choice("offset_low", "offset_low_t", (int)o.offset_low, (int)d.offset_low);
  choice("singleton_rounding",
         "singleton_rounding_t",
         (int)o.singleton_rounding,
         (int)d.singleton_rounding);
  choice("column_crossing", "column_crossing_t", (int)o.column_crossing, (int)d.column_crossing);
  choice("rest_error", "rest_error_t", (int)o.rest_error, (int)d.rest_error);
  choice("implied_band", "implied_band_t", (int)o.implied_band, (int)d.implied_band);
  return out;
}

int code(int argc, char** argv)
{
  if (argc < 4) { return 2; }
  uint64_t seed  = std::strtoull(argv[3], nullptr, 10);
  seed_flags_t f = seed_flags(argc, argv, 4);
  case_t c;
  if (!seed_case(argv[2], seed, f, c)) { return 2; }
  if (!gprs_tools::is_table_length(f.table)) { return 2; }
  options_t o = variant(seed);
  std::string drawn_names;
  if (f.switches) {
    std::vector<uint8_t> drawn;
    gprs_tools::draw_switches(seed, f.table, o, drawn);
    for (int32_t k = 0; k < f.table; ++k) {
      if (drawn[k]) { drawn_names += std::string(" ") + switch_value(k).name; }
    }
  }
  std::printf("  // profile %s seed %llu%s%s%s%s: variant %llu%s%s\n",
              argv[2],
              (unsigned long long)seed,
              f.singletons ? " --singletons" : "",
              f.columns ? " --columns" : "",
              f.probing ? " --probing" : "",
              f.switches ? " --switches" : "",
              (unsigned long long)(seed % 10),
              drawn_names.empty() ? "" : ", drawn",
              drawn_names.c_str());
  std::printf("%s%s", oracle::to_code(c).c_str(), options_code(o).c_str());
  return 0;
}

// The guard counters of the numerical repair (REPAIR_DESIGN.md, section 8: one counter per
// guard), as the line GC of `run` prints them: what a guard of a milestone refused in a result.
struct guard_t {
  const char* name;
  int64_t (*count)(const result_t&);
};

const guard_t guards[] = {
  // M3: free singleton columns that the band of rounding leaves and the tolerance share took.
  {"band_refused", [](const result_t& r) { return r.columns.counts[column_count::band_refused]; }},
};

bool carries(status_t s)
{
  return s == status_t::reduced || s == status_t::unchanged || s == status_t::reduced_to_empty ||
         s == status_t::limit;
}

int32_t family(const std::string& name)
{
  for (int32_t r = 0; r < rule::count; ++r) {
    if (name == rule_name(r)) { return r; }
  }
  std::fprintf(stderr, "gprs_numeric: no family %s\n", name.c_str());
  std::exit(2);
}

std::vector<set_t> standard_sets()
{
  std::vector<set_t> sets;
  options_t o;
  sets.push_back({"default", o});
  o.primal_only = true;
  sets.push_back({"primal", o});
  for (int32_t r = 0; r <= rule::singleton_cols; ++r) {
    o            = options_t();
    o.enabled[r] = false;
    sets.push_back({std::string("off_") + rule_name(r), o});
  }
  return sets;
}

// Flags of option_flags.hpp and --primal-only on top of o. Exits on a flag that no tool has.
void take_flags(std::vector<std::string> words, options_t& o)
{
  std::vector<char*> argv;
  for (std::string& w : words) {
    argv.push_back(&w[0]);
  }
  for (int i = 0; i < (int)argv.size(); ++i) {
    if (words[i] == "--primal-only") {
      o.primal_only = true;
    } else if (gprs_tools::take_switch((int)argv.size(), argv.data(), i, o) != 1) {
      std::fprintf(stderr, "gprs_numeric: no flag %s, or a wrong value\n", words[i].c_str());
      std::exit(2);
    }
  }
}

// The flags behind the kind of an O line.
void take_flags(std::istringstream& in, options_t& o)
{
  std::vector<std::string> words;
  std::string word;
  while (in >> word) {
    words.push_back(word);
  }
  take_flags(words, o);
}

bool own_set(std::istringstream& in, set_t& s)
{
  std::string kind, arg;
  in >> s.name >> kind;
  s.options = options_t();
  if (kind == "flags") {
    take_flags(in, s.options);
    return true;
  }
  in >> arg;
  int32_t table = kind == "switches" ? stored_table_length : 0;
  if (kind.rfind("switches@", 0) == 0) {
    table = std::atoi(kind.c_str() + 9);
    if (!gprs_tools::is_table_length(table)) { return false; }
  }
  if (kind == "variant" || table > 0) {
    uint64_t seed = std::strtoull(arg.c_str(), nullptr, 10);
    s.options     = variant(seed);
    if (table > 0) {
      std::vector<uint8_t> drawn;
      gprs_tools::draw_switches(seed, table, s.options, drawn);
    }
    take_flags(in, s.options);
    return true;
  }
  if (kind == "only" || kind == "off") {
    if (kind == "only") { s.options.enabled.fill(false); }
    std::istringstream list(arg);
    std::string name;
    while (std::getline(list, name, ',')) {
      s.options.enabled[family(name)] = kind == "only";
    }
    take_flags(in, s.options);
    return true;
  }
  return false;
}

int run(int argc, char** argv)
{
  std::vector<std::string> wanted;
  if (argc > 2 && std::strcmp(argv[2], "-")) {
    std::istringstream list(argv[2]);
    std::string name;
    while (std::getline(list, name, ',')) {
      wanted.push_back(name);
    }
  }
  std::vector<std::string> every_set;
  for (int i = 3; i < argc; ++i) {
    every_set.push_back(argv[i]);
  }
  std::string line;
  model_t m;
  std::string id;
  std::vector<set_t> own;
  std::vector<std::pair<std::string, std::vector<double>>> reduced_points;
  std::vector<std::vector<double>> points;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string tag;
    in >> tag;
    if (tag == "M") {
      m = model_t();
      own.clear();
      reduced_points.clear();
      points.clear();
      std::string offset;
      in >> id >> m.ncols >> m.nrows >> offset;
      m.objective_offset = offset.empty() ? 0. : std::strtod(offset.c_str(), nullptr);
      m.row_start.push_back(0);
    } else if (tag == "C") {
      std::string lower, upper, cost;
      int integer;
      in >> lower >> upper >> integer >> cost;
      m.col_lower.push_back(std::strtod(lower.c_str(), nullptr));
      m.col_upper.push_back(std::strtod(upper.c_str(), nullptr));
      m.col_type.push_back(integer);
      m.cost.push_back(std::strtod(cost.c_str(), nullptr));
    } else if (tag == "R") {
      std::string lower, upper;
      int n;
      in >> lower >> upper >> n;
      m.row_lower.push_back(std::strtod(lower.c_str(), nullptr));
      m.row_upper.push_back(std::strtod(upper.c_str(), nullptr));
      for (int k = 0; k < n; ++k) {
        int col;
        std::string value;
        in >> col >> value;
        m.col_index.push_back(col);
        m.value.push_back(std::strtod(value.c_str(), nullptr));
      }
      m.row_start.push_back(m.col_index.size());
    } else if (tag == "O") {
      set_t s;
      if (!own_set(in, s)) {
        std::fprintf(stderr, "gprs_numeric: no such option set: %s\n", line.c_str());
        return 2;
      }
      own.push_back(s);
    } else if (tag == "Q") {
      std::string set, v;
      in >> set;
      std::vector<double> x;
      while (in >> v) {
        x.push_back(std::strtod(v.c_str(), nullptr));
      }
      reduced_points.push_back({set, x});
    } else if (tag == "P") {
      std::vector<double> x;
      std::string v;
      while (in >> v) {
        x.push_back(std::strtod(v.c_str(), nullptr));
      }
      points.push_back(x);
    } else if (tag == "E") {
      if (!well_formed(m)) {
        std::printf("BAD %s\n", id.c_str());
        continue;
      }
      std::vector<set_t> sets = standard_sets();
      sets.insert(sets.end(), own.begin(), own.end());
      for (set_t& set : sets) {
        take_flags(every_set, set.options);
      }
      for (const set_t& set : sets) {
        bool take = wanted.empty();
        for (const std::string& w : wanted) {
          take = take || w == set.name;
        }
        if (!take) { continue; }
        result_t r = presolve(m, set.options);
        std::printf("RES %s %s %s fp %d dual %lld rounds %d findings",
                    id.c_str(),
                    set.name.c_str(),
                    status_name(r.status),
                    (int)r.fixed_point,
                    (long long)r.dual_findings,
                    r.rounds);
        for (int32_t k = 0; k < rule::count; ++k) {
          std::printf(" %lld", (long long)r.stats[k].findings);
        }
        std::printf(" primal %d enabled ", (int)set.options.primal_only);
        for (int32_t k = 0; k < rule::count; ++k) {
          std::printf("%d", (int)set.options.enabled[k]);
        }
        std::printf("\n");
        long long counters[gprs_tools::numeric_count];
        gprs_tools::numeric_values(r.numeric, counters);
        std::printf("NS %s", set.name.c_str());
        for (long long counter : counters) {
          std::printf(" %lld", counter);
        }
        std::printf("\n");
        std::printf("GC %s", set.name.c_str());
        for (const guard_t& guard : guards) {
          std::printf(" %s %lld", guard.name, (long long)guard.count(r));
        }
        std::printf("\n");
        if (!carries(r.status)) { continue; }
        const model_t& q                 = r.reduced;
        gprs_check::structure_report_t s = gprs_check::structure_check(m, r, set.options);
        bool silent = s.composed && s.lost_integers == 0 && s.bound_failures == 0 &&
                      s.row_failures == 0 && s.kept_failures == 0 && s.added_failures == 0 &&
                      s.box_failures == 0 && s.objective_failures == 0;
        std::printf(
          "SC %s %d stack '%s' bounds %lld rows %lld kept %lld added %lld box %lld "
          "objective %lld\n",
          set.name.c_str(),
          (int)silent,
          s.stack_error.c_str(),
          (long long)s.bound_failures,
          (long long)s.row_failures,
          (long long)s.kept_failures,
          (long long)s.added_failures,
          (long long)s.box_failures,
          (long long)s.objective_failures);
        std::printf(
          "RM %d %d %a %a\n", q.ncols, q.nrows, q.objective_offset, r.objective_offset_low);
        for (int32_t j = 0; j < q.ncols; ++j) {
          std::printf("RC %d", r.postsolve.col_origin[j]);
          put(q.col_lower[j]);
          put(q.col_upper[j]);
          std::printf(" %d", (int)q.col_type[j]);
          put(q.cost[j]);
          std::printf("\n");
        }
        for (int32_t i = 0; i < q.nrows; ++i) {
          std::printf("RR");
          put(q.row_lower[i]);
          put(q.row_upper[i]);
          std::printf(" %lld", (long long)(q.row_start[i + 1] - q.row_start[i]));
          for (int64_t e = q.row_start[i]; e < q.row_start[i + 1]; ++e) {
            std::printf(" %d", q.col_index[e]);
            put(q.value[e]);
          }
          std::printf("\n");
        }
        for (const auto& p : reduced_points) {
          if (p.first != set.name || p.second.size() != (size_t)q.ncols) { continue; }
          std::vector<double> x;
          r.postsolve.postsolve(p.second, x);
          std::printf("PS %s", set.name.c_str());
          for (double v : x) {
            put(v);
          }
          std::printf("\n");
        }
        for (const std::vector<double>& p : points) {
          if (p.size() != (size_t)m.ncols) { continue; }
          std::vector<double> x;
          r.postsolve.crush(p, x);
          std::printf("CR %s", set.name.c_str());
          for (double v : x) {
            put(v);
          }
          std::printf("\n");
        }
      }
      std::printf("END %s\n", id.c_str());
    }
  }
  return 0;
}

int options(int argc, char** argv)
{
  std::string line = "set";
  for (int i = 2; i < argc; ++i) {
    line += std::string(" ") + argv[i];
  }
  std::istringstream in(line);
  set_t s;
  if (!own_set(in, s)) {
    std::fprintf(stderr, "gprs_numeric: no such option set:%s\n", line.c_str() + 3);
    return 2;
  }
  std::printf("%s", options_code(s.options).c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc > 1 && !std::strcmp(argv[1], "gen")) { return gen(argc, argv); }
  if (argc > 1 && !std::strcmp(argv[1], "code")) { return code(argc, argv); }
  if (argc > 1 && !std::strcmp(argv[1], "options")) { return options(argc, argv); }
  if (argc > 1 && !std::strcmp(argv[1], "run")) { return run(argc, argv); }
  std::fprintf(stderr,
               "usage: gprs_numeric gen|code|options|run ... (see the head of the source)\n");
  return 2;
}
