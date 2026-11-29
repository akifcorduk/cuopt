// vdrv: the verifier's own driver (not the triage's tri_driver.cpp).
//
//   vdrv seed <seed> <profile> [--singletons] [--columns] [--probing] [option edits] [--dump]
//       the campaign case of the seed. Options start from variant(seed); add "--draw <seed>" for
//       what --switches draws.
//   vdrv model <file> [--scale <row> <factor>]... [option edits] [--dump]
//       a model file in rows-first text ("nrows ncols offset", per row "lower upper n (col value)*",
//       per column "lower upper cost type"); numbers decimal, hex or inf. Options start from
//       options_t().
//   vdrv gen <seed> <profile> [--singletons]     the base model as such a file, row scales in a comment
//   vdrv rate <first> <count> <profile> [--singletons] [option edits]
//       own rate loop: the same options on every seed (edits from options_t(); "--variant <seed>"
//       for those of a seed). Prints every oracle failure with its message and the totals, and
//       counts apart the message "the base model is outside the oracle class".
//
//   option edits, applied in order:
//     --defaults | --variant <seed> | --draw <seed> | --on <family> | --off <family> |
//     --only <family>[,<family>] | --sub-on <name> | --sub-off <name> | --primal-only <0|1> |
//     --max-rounds <n> | --max-passes <n> | --bucket-limit <n> | --budget0 <family> |
//     --merge-integers <n> | --pin <switch value>
//
// Output (one line unless --dump): status, the oracle's verdict, findings per family, sizes.
// --dump adds the options, the model, the reduced model (hexadecimal) and the record kinds.
// Exit code 0 when the oracle passes, 1 when it fails.

#define main gprs_fuzz_main
#include FUZZ_SOURCE
#undef main

#include <fstream>
#include <sstream>

namespace {

double num(const std::string& t)
{
  if (t == "inf" || t == "+inf") { return inf; }
  if (t == "-inf") { return -inf; }
  return std::strtod(t.c_str(), nullptr);
}

bool load(const char* path, model_t& m)
{
  std::ifstream in(path);
  if (!in) { return false; }
  std::vector<std::string> w;
  std::string line;
  while (std::getline(in, line)) {
    size_t hash = line.find('#');
    if (hash != std::string::npos) { line.resize(hash); }
    std::istringstream s(line);
    std::string t;
    while (s >> t) {
      w.push_back(t);
    }
  }
  size_t at          = 0;
  m.nrows            = std::atoi(w[at++].c_str());
  m.ncols            = std::atoi(w[at++].c_str());
  m.objective_offset = num(w[at++]);
  m.row_start.assign(1, 0);
  for (int32_t i = 0; i < m.nrows; ++i) {
    m.row_lower.push_back(num(w[at++]));
    m.row_upper.push_back(num(w[at++]));
    int32_t n = std::atoi(w[at++].c_str());
    for (int32_t k = 0; k < n; ++k) {
      m.col_index.push_back(std::atoi(w[at++].c_str()));
      m.value.push_back(num(w[at++]));
    }
    m.row_start.push_back(m.value.size());
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    m.col_lower.push_back(num(w[at++]));
    m.col_upper.push_back(num(w[at++]));
    m.cost.push_back(num(w[at++]));
    m.col_type.push_back(std::atoi(w[at++].c_str()));
  }
  return at == w.size();
}

void print_num(double v)
{
  if (v == inf) {
    std::printf("inf");
  } else if (v == -inf) {
    std::printf("-inf");
  } else {
    std::printf("%a", v);
  }
}

// The model in the file form, hexadecimal, each line with a prefix.
void dump_model(const char* prefix, const model_t& m)
{
  std::printf("%s %d %d ", prefix, m.nrows, m.ncols);
  print_num(m.objective_offset);
  std::printf("\n");
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::printf("%s ", prefix);
    print_num(m.row_lower[i]);
    std::printf(" ");
    print_num(m.row_upper[i]);
    std::printf(" %d", (int)(m.row_start[i + 1] - m.row_start[i]));
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      std::printf(" %d ", m.col_index[e]);
      print_num(m.value[e]);
    }
    std::printf("   # %.17g <= row <= %.17g\n", m.row_lower[i], m.row_upper[i]);
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::printf("%s ", prefix);
    print_num(m.col_lower[j]);
    std::printf(" ");
    print_num(m.col_upper[j]);
    std::printf(" ");
    print_num(m.cost[j]);
    std::printf(" %d\n", (int)m.col_type[j]);
  }
}

int32_t family(const char* name)
{
  for (int32_t r = 0; r < rule::count; ++r) {
    if (!std::strcmp(name, rule_name(r))) { return r; }
  }
  std::fprintf(stderr, "vdrv: %s is no family\n", name);
  std::exit(2);
}

int32_t sub(const char* name)
{
  for (int32_t s = 0; s < sub_rule::count; ++s) {
    if (!std::strcmp(name, sub_rule_name(s))) { return s; }
  }
  std::fprintf(stderr, "vdrv: %s is no reduction\n", name);
  std::exit(2);
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::fprintf(stderr, "usage: see the head of vdrv.cpp\n");
    return 2;
  }
  std::string mode = argv[1];
  int i            = 2;
  uint64_t seed = 0, count = 0;
  const char* profile_name = nullptr;
  const char* path         = nullptr;
  if (mode == "seed" || mode == "gen") {
    seed         = std::strtoull(argv[i++], nullptr, 10);
    profile_name = argv[i++];
  } else if (mode == "rate") {
    seed         = std::strtoull(argv[i++], nullptr, 10);
    count        = std::strtoull(argv[i++], nullptr, 10);
    profile_name = argv[i++];
  } else if (mode == "model") {
    path = argv[i++];
  } else {
    std::fprintf(stderr, "vdrv: unknown mode\n");
    return 2;
  }
  bool singletons = false, columns = false, probing = false, dump = false;
  std::vector<std::pair<int32_t, double>> scales;
  for (int k = i; k < argc; ++k) {
    if (!std::strcmp(argv[k], "--singletons")) { singletons = true; }
    if (!std::strcmp(argv[k], "--columns")) { columns = true; }
    if (!std::strcmp(argv[k], "--probing")) { probing = true; }
    if (!std::strcmp(argv[k], "--dump")) { dump = true; }
    if (!std::strcmp(argv[k], "--scale") && k + 2 < argc) {
      scales.push_back({std::atoi(argv[k + 1]), std::atof(argv[k + 2])});
    }
  }
  const profile_t* prof = nullptr;
  std::vector<profile_t> all = profiles();
  if (profile_name) {
    for (const profile_t& p : all) {
      if (!std::strcmp(profile_name, p.name)) { prof = &p; }
    }
    if (!prof) {
      std::fprintf(stderr, "vdrv: no profile %s\n", profile_name);
      return 2;
    }
  }
  auto make = [&](uint64_t s) {
    generator_options_t generator = columns ? with_columns(prof->options) : prof->options;
    if (probing) { generator = with_probing(generator, false); }
    case_t c = oracle::generate(s, generator);
    if (singletons) { c = add_singletons(c, s, prof->options); }
    return c;
  };
  case_t c;
  if (prof && mode != "rate") {
    c = make(seed);
  } else if (path) {
    model_t base;
    if (!load(path, base) || !well_formed(base)) {
      std::fprintf(stderr, "vdrv: cannot read %s as a well-formed model\n", path);
      return 2;
    }
    std::vector<double> rs(base.nrows, 1.), cs(base.ncols, 1.);
    for (auto& p : scales) {
      rs[p.first] = p.second;
    }
    c = oracle::make_case(base, rs, cs);
  }
  if (mode == "gen") {
    dump_model("", c.base);
    std::printf("# row scales:");
    for (double f : c.row_scale) {
      std::printf(" %.17g", f);
    }
    std::printf("\n");
    return 0;
  }

  options_t options = mode == "seed" ? variant(seed) : options_t();
  std::vector<uint8_t> drawn(value_count, 0);
  for (int k = i; k < argc; ++k) {
    const char* a = argv[k];
    auto next     = [&]() { return argv[++k]; };
    if (!std::strcmp(a, "--defaults")) {
      options = options_t();
    } else if (!std::strcmp(a, "--variant")) {
      options = variant(std::strtoull(next(), nullptr, 10));
    } else if (!std::strcmp(a, "--draw")) {
      gprs_tools::draw_switches(std::strtoull(next(), nullptr, 10), switch_count, options, drawn);
    } else if (!std::strcmp(a, "--pin")) {
      int32_t s = gprs_tools::switch_index(next());
      if (s < 0) {
        std::fprintf(stderr, "vdrv: no such switch value\n");
        return 2;
      }
      switch_value(s).set(options);
      drawn[s] = 1;
    } else if (!std::strcmp(a, "--on")) {
      options.enabled[family(next())] = true;
    } else if (!std::strcmp(a, "--off")) {
      options.enabled[family(next())] = false;
    } else if (!std::strcmp(a, "--only")) {
      for (int32_t r = 0; r < rule::count; ++r) {
        options.enabled[r] = false;
      }
      std::string list = next();
      std::istringstream s(list);
      std::string t;
      while (std::getline(s, t, ',')) {
        options.enabled[family(t.c_str())] = true;
      }
    } else if (!std::strcmp(a, "--sub-on")) {
      options.sub_enabled[sub(next())] = true;
    } else if (!std::strcmp(a, "--sub-off")) {
      options.sub_enabled[sub(next())] = false;
    } else if (!std::strcmp(a, "--primal-only")) {
      options.primal_only = std::atoi(next()) != 0;
    } else if (!std::strcmp(a, "--max-rounds")) {
      options.max_rounds = std::atoi(next());
    } else if (!std::strcmp(a, "--max-passes")) {
      options.max_cascade_passes = std::atoi(next());
    } else if (!std::strcmp(a, "--bucket-limit")) {
      options.parallel_bucket_limit = std::atoi(next());
    } else if (!std::strcmp(a, "--merge-integers")) {
      options.merge_integers = (merge_integers_t)std::atoi(next());
    } else if (!std::strcmp(a, "--budget0")) {
      options.budget[family(next())] = budget_t{0., 0., 0};
    } else if (!std::strcmp(a, "--scale")) {
      k += 2;
    } else if (!std::strcmp(a, "--singletons") || !std::strcmp(a, "--columns") ||
               !std::strcmp(a, "--probing") || !std::strcmp(a, "--dump")) {
    } else {
      std::fprintf(stderr, "vdrv: unknown argument %s\n", a);
      return 2;
    }
  }
  options.phase_hashes = false;

  if (mode == "rate") {
    long long models = 0, fails = 0, outside = 0, reduced_infeasible = 0, additions = 0;
    for (uint64_t s = seed; s < seed + count; ++s) {
      case_t cc   = make(s);
      result_t r  = presolve(cc.model, options);
      verdict_t v = oracle::check_result(cc, options, r);
      ++models;
      additions += !r.postsolve.row_additions.empty();
      if (v.ok) { continue; }
      if (v.message == "the base model is outside the oracle class") {
        ++outside;
        continue;
      }
      ++fails;
      reduced_infeasible += v.message == "the reduced model is infeasible, the base model is optimal";
      std::printf("VRATE-FAIL seed %llu status %s: %s | aliases %zu row additions %zu\n",
                  (unsigned long long)s, status_name(r.status), v.message.c_str(), r.postsolve.aliases.size(),
                  r.postsolve.row_additions.size());
      std::fflush(stdout);
    }
    std::printf("vrate first %llu models %lld | oracle failures %lld (reduced infeasible / base optimal: %lld) | "
                "base outside the oracle class %lld | results with a row addition %lld\n",
                (unsigned long long)seed, models, fails, reduced_infeasible, outside, additions);
    return fails ? 1 : 0;
  }

  result_t result = presolve(c.model, options);
  verdict_t v     = oracle::check_result(c, options, result);
  std::printf("status %s oracle %s%s%s | rounds %d fixed_point %d | findings", status_name(result.status),
              v.ok ? "ok" : "FAIL", v.ok ? "" : ": ", v.ok ? "" : v.message.c_str(), result.rounds,
              (int)result.fixed_point);
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s %lld", rule_name(r), (long long)result.stats[r].findings);
  }
  std::printf(" | reduced %d x %d nnz %lld | aliases %zu row_additions %zu\n", result.reduced.nrows,
              result.reduced.ncols, (long long)result.reduced.nnz(), result.postsolve.aliases.size(),
              result.postsolve.row_additions.size());
  if (dump) {
    std::printf("OPT enabled:");
    for (int32_t r = 0; r < rule::count; ++r) {
      std::printf(" %s=%d", rule_name(r), (int)options.enabled[r]);
    }
    std::printf("\nOPT sub_enabled:");
    for (int32_t s = 0; s < sub_rule::count; ++s) {
      std::printf(" %s=%d", sub_rule_name(s), (int)options.sub_enabled[s]);
    }
    std::printf("\nOPT primal_only=%d merge_integers=%d max_rounds=%d max_cascade_passes=%d bucket_limit=%d "
                "growth_ratio=%d alias_scale_limit=%g probing_balance=%g\nOPT drawn:",
                (int)options.primal_only, (int)options.merge_integers, options.max_rounds,
                options.max_cascade_passes, options.parallel_bucket_limit, (int)options.growth_ratio,
                options.alias_scale_limit, options.probing_balance);
    for (int32_t s = 0; s < value_count; ++s) {
      if (drawn[s]) { std::printf(" %s", switch_value(s).name); }
    }
    std::printf("\n");
    dump_model("MODEL", c.model);
    std::printf("SCALES");
    for (double f : c.row_scale) {
      std::printf(" %.17g", f);
    }
    std::printf("\n");
    if (gprs_check::carries_model(result.status)) {
      dump_model("REDUCED", result.reduced);
      std::printf("ROW_ORIGIN");
      for (int32_t r : result.postsolve.row_origin) {
        std::printf(" %d", r);
      }
      std::printf("\nCOL_ORIGIN");
      for (int32_t r : result.postsolve.col_origin) {
        std::printf(" %d", r);
      }
      std::printf("\n");
    }
    for (const auto& a : result.postsolve.row_additions) {
      std::printf("ROW_ADDITION row %d -= %.17g (%a) * row %d\n", a.row, a.factor, a.factor, a.equation_row);
    }
    for (const auto& a : result.postsolve.aliases) {
      std::printf("ALIAS x%d = %.17g (%a) * x%d + %.17g (%a)\n", a.col, a.scale, a.scale, a.rep, a.offset,
                  a.offset);
    }
  }
  return v.ok ? 0 : 1;
}
