// vbatch: many models through the engine and the oracle, one per input line (own tool).
//
// Input line:   <id> <optspec> <model tokens...>
//   optspec: comma-separated, applied in order to options_t():
//     default | only=<fam>+<fam> | off=<fam>+<fam> | on=<fam>+.. | rounds=<n> | passes=<n> |
//     budget0=<fam>+<fam> | primal | variant=<seed> | draw=<seed> | dump | nooracle
//   model tokens: "nrows ncols offset", per row "lower upper n (col value)*", per column
//     "lower upper cost type" (decimal, hex or inf).
// Output line:  <id> <status> <ok|FAIL|outside> rounds <n> add <row additions> alias <n> red <rows>x<cols> [| message]
//   with dump:  ... || R <lower> <upper> <n> (<col> <value>)* ... || C <lower> <upper> <cost> <type> ... || F <factor> ...
//               (hexadecimal; reduced rows with their model row "@<row>", reduced columns with "@<col>")
// The oracle judges the model as its own base model (row and column factors 1).

#define main gprs_fuzz_main
#include FUZZ_SOURCE
#undef main

#include <iostream>
#include <sstream>

namespace {

double num(const std::string& t)
{
  if (t == "inf" || t == "+inf") { return inf; }
  if (t == "-inf") { return -inf; }
  return std::strtod(t.c_str(), nullptr);
}

int32_t family(const std::string& name)
{
  for (int32_t r = 0; r < rule::count; ++r) {
    if (name == rule_name(r)) { return r; }
  }
  std::fprintf(stderr, "vbatch: %s is no family\n", name.c_str());
  std::exit(2);
}

std::vector<std::string> split(const std::string& s, char sep)
{
  std::vector<std::string> out;
  std::istringstream in(s);
  std::string t;
  while (std::getline(in, t, sep)) {
    out.push_back(t);
  }
  return out;
}

void hex(double v)
{
  if (v == inf) {
    std::printf(" inf");
  } else if (v == -inf) {
    std::printf(" -inf");
  } else {
    std::printf(" %a", v);
  }
}

}  // namespace

int main()
{
  std::string line;
  long long n = 0, fails = 0, outside = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') { continue; }
    std::istringstream in(line);
    std::string id, spec;
    in >> id >> spec;
    std::vector<std::string> w;
    std::string t;
    while (in >> t) {
      w.push_back(t);
    }
    model_t m;
    size_t at          = 0;
    m.nrows            = std::atoi(w[at++].c_str());
    m.ncols            = std::atoi(w[at++].c_str());
    m.objective_offset = num(w[at++]);
    m.row_start.assign(1, 0);
    for (int32_t i = 0; i < m.nrows; ++i) {
      m.row_lower.push_back(num(w[at++]));
      m.row_upper.push_back(num(w[at++]));
      int32_t k = std::atoi(w[at++].c_str());
      for (int32_t e = 0; e < k; ++e) {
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
    if (at != w.size() || !well_formed(m)) {
      std::printf("%s BAD-MODEL\n", id.c_str());
      continue;
    }
    options_t o;
    bool dump = false, use_oracle = true;
    std::vector<uint8_t> drawn(value_count, 0);
    for (const std::string& part : split(spec, ',')) {
      size_t eq       = part.find('=');
      std::string key = part.substr(0, eq), val = eq == std::string::npos ? "" : part.substr(eq + 1);
      if (key == "default") {
        o = options_t();
      } else if (key == "only") {
        for (int32_t r = 0; r < rule::count; ++r) {
          o.enabled[r] = false;
        }
        for (const std::string& f : split(val, '+')) {
          o.enabled[family(f)] = true;
        }
      } else if (key == "off") {
        for (const std::string& f : split(val, '+')) {
          o.enabled[family(f)] = false;
        }
      } else if (key == "on") {
        for (const std::string& f : split(val, '+')) {
          o.enabled[family(f)] = true;
        }
      } else if (key == "rounds") {
        o.max_rounds = std::atoi(val.c_str());
      } else if (key == "passes") {
        o.max_cascade_passes = std::atoi(val.c_str());
      } else if (key == "budget0") {
        for (const std::string& f : split(val, '+')) {
          o.budget[family(f)] = budget_t{0., 0., 0};
        }
      } else if (key == "primal") {
        o.primal_only = true;
      } else if (key == "variant") {
        o = variant(std::strtoull(val.c_str(), nullptr, 10));
      } else if (key == "draw") {
        gprs_tools::draw_switches(std::strtoull(val.c_str(), nullptr, 10), switch_count, o, drawn);
      } else if (key == "dump") {
        dump = true;
      } else if (key == "nooracle") {
        use_oracle = false;
      } else {
        std::fprintf(stderr, "vbatch: unknown option %s\n", part.c_str());
        return 2;
      }
    }
    o.phase_hashes = false;
    case_t c       = oracle::make_case(m, std::vector<double>(m.nrows, 1.), std::vector<double>(m.ncols, 1.));
    result_t r     = presolve(c.model, o);
    verdict_t v;
    if (use_oracle) { v = oracle::check_result(c, o, r); }
    bool out = !v.ok && v.message == "the base model is outside the oracle class";
    ++n;
    fails += !v.ok && !out;
    outside += out;
    std::printf("%s %s %s rounds %d add %zu alias %zu red %dx%d", id.c_str(), status_name(r.status),
                !use_oracle ? "unjudged" : v.ok ? "ok" : out ? "outside" : "FAIL", r.rounds,
                r.postsolve.row_additions.size(), r.postsolve.aliases.size(), r.reduced.nrows, r.reduced.ncols);
    if (!v.ok && !out) { std::printf(" | %s", v.message.c_str()); }
    if (dump) {
      if (gprs_check::carries_model(r.status)) {
        const model_t& q = r.reduced;
        for (int32_t i = 0; i < q.nrows; ++i) {
          std::printf(" || R @%d", r.postsolve.row_origin[i]);
          hex(q.row_lower[i]);
          hex(q.row_upper[i]);
          std::printf(" %d", (int)(q.row_start[i + 1] - q.row_start[i]));
          for (int64_t e = q.row_start[i]; e < q.row_start[i + 1]; ++e) {
            std::printf(" %d", r.postsolve.col_origin[q.col_index[e]]);
            hex(q.value[e]);
          }
        }
        for (int32_t j = 0; j < q.ncols; ++j) {
          std::printf(" || C @%d", r.postsolve.col_origin[j]);
          hex(q.col_lower[j]);
          hex(q.col_upper[j]);
          hex(q.cost[j]);
          std::printf(" %d", (int)q.col_type[j]);
        }
        std::printf(" || O");
        hex(q.objective_offset);
      }
      for (const auto& a : r.postsolve.row_additions) {
        std::printf(" || F %d %d", a.row, a.equation_row);
        hex(a.factor);
      }
    }
    std::printf("\n");
  }
  std::fprintf(stderr, "vbatch: models %lld oracle failures %lld outside the class %lld\n", n, fails, outside);
  return 0;
}
