/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// attack_trace: the presolve of one model with the state printed after every step, every double
// as a C hex float, one JSON object per line. Own tool of the attack on the triage.
//
//   attack_trace --seed <seed> --profile <name> [--singletons] [--columns] [options]
//   attack_trace --file <model file> [options]
// options: --skew <units|inf>  --unequal-sides  --off <family>  --primal-only  --quiet
//          --variant <seed>   (the options of gprs_fuzz for that seed; default: those of --seed)
//          --dump <file>      (writes the model in the text format below and goes on)
// Model file: "nrows ncols offset", then per row "lower upper n (col value)*", then per column
// "lower upper cost type". Numbers as strtod reads them (decimal, hex float, inf).
// The last line is the result: status, sizes, and the oracle's verdict when the model came from
// a seed (base model known) or has integer data (the model is its own base).

#define main gprs_fuzz_main
#include FUZZ_SOURCE
#undef main

#include <fstream>
#include <iostream>
#include <sstream>

namespace gprs {
extern void (*attack_hook)(const char*, const state_t&, const postsolve_t&, long long);
}

namespace {

bool quiet = false;
int step   = 0;

void hex(double v)
{
  if (v == inf) {
    std::printf("\"inf\"");
  } else if (v == -inf) {
    std::printf("\"-inf\"");
  } else {
    std::printf("\"%a\"", v);
  }
}

void activity(const char* name, const activity_t& act, int32_t row)
{
  std::printf(",\"%s\":{\"hi\":", name);
  hex(act.hi[row]);
  std::printf(",\"lo\":");
  hex(act.lo[row]);
  std::printf(",\"inf\":%d,\"updates\":%u,\"max_term\":", act.inf_count[row], act.updates[row]);
  hex(act.max_term[row]);
  std::printf("}");
}

void hook(const char* name, const state_t& st, const postsolve_t& ps, long long findings)
{
  ++step;
  if (quiet) { return; }
  std::printf(
    "{\"step\":%d,\"name\":\"%s\",\"findings\":%lld,\"offset_hi\":", step, name, findings);
  hex(st.objective_offset.hi);
  std::printf(",\"offset_lo\":");
  hex(st.objective_offset.lo);
  std::printf(",\"rows\":[");
  bool first = true;
  for (int32_t i = 0; i < st.nrows; ++i) {
    if (!st.row_alive[i]) { continue; }
    std::printf("%s{\"row\":%d,\"lower\":", first ? "" : ",", i);
    first = false;
    hex(st.row_lower[i]);
    std::printf(",\"upper\":");
    hex(st.row_upper[i]);
    std::printf(",\"version\":%u,\"entries\":[", st.row_version[i]);
    bool f2 = true;
    for (int64_t e = st.csr.begin(i); e < st.csr.end(i); ++e) {
      if (!st.csr.live(e)) { continue; }
      std::printf("%s[%d,", f2 ? "" : ",", st.csr.index[e]);
      f2 = false;
      hex(st.csr.value[e]);
      std::printf("]");
    }
    std::printf("]");
    activity("min", st.min_act, i);
    activity("max", st.max_act, i);
    std::printf("}");
  }
  std::printf("],\"cols\":[");
  for (int32_t j = 0; j < st.ncols; ++j) {
    std::printf("%s{\"col\":%d,\"status\":%d,\"type\":%d,\"lower\":",
                j ? "," : "",
                j,
                (int)st.col_status[j],
                (int)st.col_type[j]);
    hex(st.col_lower[j]);
    std::printf(",\"upper\":");
    hex(st.col_upper[j]);
    std::printf(",\"cost\":");
    hex(st.cost[j]);
    std::printf(",\"implied_lower\":");
    hex(st.implied_lower_valid(j) ? st.implied_lower[j] : -inf);
    std::printf(",\"implied_upper\":");
    hex(st.implied_upper_valid(j) ? st.implied_upper[j] : inf);
    std::printf("}");
  }
  std::printf("],\"aliases\":[");
  for (size_t k = 0; k < ps.aliases.size(); ++k) {
    const alias_record_t& a = ps.aliases[k];
    std::printf(
      "%s{\"col\":%d,\"rep\":%d,\"row\":%d,\"scale\":", k ? "," : "", a.col, a.rep, a.row);
    hex(a.scale);
    std::printf(",\"offset\":");
    hex(a.offset);
    std::printf("}");
  }
  std::printf("],\"fixed\":[");
  for (size_t k = 0; k < ps.fixed_cols.size(); ++k) {
    std::printf("%s[%d,", k ? "," : "", ps.fixed_cols[k].col);
    hex(ps.fixed_cols[k].value);
    std::printf("]");
  }
  std::printf("],\"parallel\":%zu,\"additions\":%zu,\"from_rows\":%zu}\n",
              ps.parallel_rows.size(),
              ps.row_additions.size(),
              ps.col_from_rows.size());
}

bool read_model(const char* path, model_t& m)
{
  std::ifstream in(path);
  if (!in) { return false; }
  auto number = [&in]() {
    std::string word;
    in >> word;
    return std::strtod(word.c_str(), nullptr);
  };
  m                  = model_t();
  m.nrows            = (int32_t)number();
  m.ncols            = (int32_t)number();
  m.objective_offset = number();
  m.row_start.push_back(0);
  for (int32_t i = 0; i < m.nrows; ++i) {
    m.row_lower.push_back(number());
    m.row_upper.push_back(number());
    int32_t n = (int32_t)number();
    for (int32_t k = 0; k < n; ++k) {
      m.col_index.push_back((int32_t)number());
      m.value.push_back(number());
    }
    m.row_start.push_back(m.value.size());
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    m.col_lower.push_back(number());
    m.col_upper.push_back(number());
    m.cost.push_back(number());
    m.col_type.push_back((uint8_t)number());
  }
  return (bool)in && well_formed(m);
}

void write_model(const char* path, const model_t& m)
{
  FILE* f = std::fopen(path, "w");
  std::fprintf(f, "%d %d %.17g\n", m.nrows, m.ncols, m.objective_offset);
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::fprintf(f,
                 "%.17g %.17g %d",
                 m.row_lower[i],
                 m.row_upper[i],
                 (int)(m.row_start[i + 1] - m.row_start[i]));
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      std::fprintf(f, " %d %.17g", m.col_index[e], m.value[e]);
    }
    std::fprintf(f, "\n");
  }
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::fprintf(
      f, "%.17g %.17g %.17g %d\n", m.col_lower[j], m.col_upper[j], m.cost[j], (int)m.col_type[j]);
  }
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv)
{
  uint64_t seed = 0, variant_seed = 0;
  bool have_seed = false, have_variant = false, singletons = false, columns = false;
  const char* profile_name = nullptr;
  const char* file         = nullptr;
  const char* dump         = nullptr;
  const char* off          = nullptr;
  bool unequal = false, primal_only = false, have_skew = false;
  bool knob = false, knob_singletons = false, knob_kept = false;
  double skew = 0.;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) {
      seed      = std::strtoull(argv[++i], nullptr, 10);
      have_seed = true;
    } else if (a == "--variant" && i + 1 < argc) {
      variant_seed = std::strtoull(argv[++i], nullptr, 10);
      have_variant = true;
    } else if (a == "--profile" && i + 1 < argc) {
      profile_name = argv[++i];
    } else if (a == "--file" && i + 1 < argc) {
      file = argv[++i];
    } else if (a == "--dump" && i + 1 < argc) {
      dump = argv[++i];
    } else if (a == "--off" && i + 1 < argc) {
      off = argv[++i];
    } else if (a == "--skew" && i + 1 < argc) {
      skew      = std::strtod(argv[++i], nullptr);
      have_skew = true;
    } else if (a == "--knob") {
      knob = true;
    } else if (a == "--knob-singletons") {
      knob = knob_singletons = true;
    } else if (a == "--knob-kept") {
      knob = knob_kept = true;
    } else if (a == "--singletons") {
      singletons = true;
    } else if (a == "--columns") {
      columns = true;
    } else if (a == "--unequal-sides") {
      unequal = true;
    } else if (a == "--primal-only") {
      primal_only = true;
    } else if (a == "--quiet") {
      quiet = true;
    } else {
      std::fprintf(stderr, "attack_trace: unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  case_t c;
  if (file) {
    model_t m;
    if (!read_model(file, m)) {
      std::fprintf(stderr, "attack_trace: cannot read %s\n", file);
      return 2;
    }
    c = oracle::make_case(m, {}, {});
  } else if (have_seed && profile_name) {
    bool found = false;
    for (const profile_t& p : profiles()) {
      if (std::strcmp(p.name, profile_name)) { continue; }
      found                         = true;
      generator_options_t generator = columns ? with_columns(p.options) : p.options;
      c                             = oracle::generate(seed, generator);
      if (singletons) { c = add_singletons(c, seed, p.options); }
#ifdef HAS_SKEW_KNOB
      skew_counts_t counts;
      if (knob) { c = skew_rows(c, seed, p.options, knob_singletons, knob_kept, counts); }
#else
      (void)knob;
      (void)knob_singletons;
      (void)knob_kept;
#endif
    }
    if (!found) {
      std::fprintf(stderr, "attack_trace: no profile %s\n", profile_name);
      return 2;
    }
  } else {
    std::fprintf(stderr, "attack_trace: --seed and --profile, or --file\n");
    return 2;
  }
  if (dump) { write_model(dump, c.model); }
  options_t options = have_variant ? variant(variant_seed)
                      : have_seed  ? variant(seed)
                                   : options_t();
#ifdef HAS_SKEW_OPTION
  if (have_skew) { options.parallel_skew_units = skew; }
#else
  (void)have_skew;
  (void)skew;
#endif
#ifdef HAS_UNEQUAL_OPTION
  if (unequal) { options.parallel_unequal_sides = true; }
#else
  (void)unequal;
#endif
  if (primal_only) { options.primal_only = true; }
  if (off) {
    bool found = false;
    for (int32_t r = 0; r < rule::count; ++r) {
      if (!std::strcmp(off, rule_name(r))) {
        options.enabled[r] = false;
        found              = true;
      }
    }
    if (!found) {
      std::fprintf(stderr, "attack_trace: no family %s\n", off);
      return 2;
    }
  }
  gprs::attack_hook = hook;
  result_t result   = presolve(c.model, options);
  verdict_t v       = oracle::check_result(c, options, result);
  std::printf(
    "{\"result\":\"%s\",\"rows\":%d,\"cols\":%d,\"nnz\":%lld,\"dual_findings\":%lld,"
    "\"oracle_ok\":%s,\"oracle\":\"%s\"}\n",
    status_name(result.status),
    result.reduced.nrows,
    result.reduced.ncols,
    (long long)result.reduced.nnz(),
    (long long)result.dual_findings,
    v.ok ? "true" : "false",
    v.message.c_str());
  return v.ok ? 0 : 1;
}
