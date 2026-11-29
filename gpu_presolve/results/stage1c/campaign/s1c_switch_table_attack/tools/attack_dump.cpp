/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// attack_dump --seed <seed> --profile <name> [options of gprs_fuzz] [--set <value>]...
// attack_dump --model <file> [--variant <seed>] [--set <value>]... [--off <family>]...
//             [--alone <family>] [--only <family>,<family>...]
//             [--post <points file>] [--code]
//
// One model with its result, for the exact judge (exact_judge.py). Own tool of the review of
// the appended switch table. NEW_FUZZ is tools/gprs_fuzz.cpp of the tree with its main renamed:
// the model of a seed is made by the code of the campaign tool (profiles, add_singletons,
// skew_rows, variant, the draw of --switches), and --pin of the campaign is --set here, which
// can be given several times (a name of the table or of pinned_only_values).
// --model reads a model file of the catalogue of numerical defects, in any of its three forms
// (read_model), numbers as hexadecimal or decimal doubles, inf and -inf. Its options are the
// defaults, or
// those of variant(<seed>) with --variant. --off switches a rule family off, --alone all
// families but one, --only all but those of its list; --code prints the case as the campaign
// tool prints it (oracle::to_code).
// Prints, one JSON object per line, the model that the presolve got and the reduced model in
// the form that results/stage1c/attack_extreme_seeds/tools/classify.py reads (every number a
// hexadecimal double), and a last object with the status, the hash of the reduced model, the
// verdict of the oracle, of the structure check and of the side points (side_points of the
// campaign tool: points of the reduced model with a row at a side and violation 0), the
// options and the drawn values.
// --post <file>: every line of the file is a point of the reduced model (hexadecimal doubles);
// the object "post" then holds each of them postsolved, for the exact check of its violation.

#define main new_fuzz_main
#include NEW_FUZZ
#undef main

#include "option_flags.hpp"

#include <cinttypes>
#include <fstream>
#include <sstream>

namespace {

std::string hex(double v)
{
  if (std::isinf(v)) { return v > 0 ? "inf" : "-inf"; }
  char text[64];
  std::snprintf(text, sizeof text, "%a", v);
  return text;
}

void write_model(const model_t& m, int32_t step, const char* name)
{
  std::printf(
    "{\"step\": %d, \"name\": \"%s\", \"offset_hi\": \"%s\", \"offset_lo\": \"0x0p+0\", "
    "\"rows\": [",
    step,
    name,
    hex(m.objective_offset).c_str());
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::printf("%s{\"lower\": \"%s\", \"upper\": \"%s\", \"entries\": [",
                i ? ", " : "",
                hex(m.row_lower[i]).c_str(),
                hex(m.row_upper[i]).c_str());
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      std::printf(
        "%s[%d, \"%s\"]", e > m.row_start[i] ? ", " : "", m.col_index[e], hex(m.value[e]).c_str());
    }
    std::printf("]}");
  }
  std::printf("], \"cols\": [");
  for (int32_t j = 0; j < m.ncols; ++j) {
    std::printf(
      "%s{\"col\": %d, \"status\": 0, \"type\": %d, \"lower\": \"%s\", \"upper\": \"%s\", "
      "\"cost\": \"%s\"}",
      j ? ", " : "",
      j,
      (int)m.col_type[j],
      hex(m.col_lower[j]).c_str(),
      hex(m.col_upper[j]).c_str(),
      hex(m.cost[j]).c_str());
  }
  std::printf("]}\n");
}

double number(const std::string& text)
{
  if (text == "inf") { return inf; }
  if (text == "-inf") { return -inf; }
  return std::strtod(text.c_str(), nullptr);
}

// The three forms of the model files of the catalogue, told apart by the first line:
//   "<columns> <rows>"            columns "<lower> <upper> <type> <cost>", then the rows
//   "<rows> <columns> <offset>"   rows, then columns "<lower> <upper> <cost> <type>"
//   "M <seed> <columns> <rows>"   lines "C <lower> <upper> <type> <cost>" and "R <row>", "E"
// A row is "<lower> <upper> <entries> (<column> <value>)...".
bool read_model(const char* path, model_t& m)
{
  std::ifstream in(path);
  std::string first, a, b, c, d;
  if (!std::getline(in, first)) { return false; }
  std::istringstream head(first);
  std::vector<std::string> words;
  while (head >> a) {
    words.push_back(a);
  }
  bool tagged     = !words.empty() && words[0] == "M";
  bool rows_first = !tagged && words.size() == 3;
  if (tagged ? words.size() != 4 : words.size() != 2 && words.size() != 3) { return false; }
  m.ncols = std::atoi(words[tagged ? 2 : rows_first ? 1 : 0].c_str());
  m.nrows = std::atoi(words[tagged ? 3 : rows_first ? 0 : 1].c_str());
  if (rows_first) { m.objective_offset = number(words[2]); }
  auto columns = [&]() {
    for (int32_t j = 0; j < m.ncols; ++j) {
      if (tagged && !(in >> a && a == "C")) { return false; }
      if (!(in >> a >> b >> c >> d)) { return false; }
      if (rows_first) { std::swap(c, d); }
      m.col_lower.push_back(number(a));
      m.col_upper.push_back(number(b));
      m.col_type.push_back((uint8_t)std::atoi(c.c_str()));
      m.cost.push_back(number(d));
    }
    return true;
  };
  auto rows = [&]() {
    m.row_start.push_back(0);
    for (int32_t i = 0; i < m.nrows; ++i) {
      int32_t entries;
      if (tagged && !(in >> a && a == "R")) { return false; }
      if (!(in >> a >> b >> entries)) { return false; }
      m.row_lower.push_back(number(a));
      m.row_upper.push_back(number(b));
      for (int32_t k = 0; k < entries; ++k) {
        int32_t col;
        if (!(in >> col >> c)) { return false; }
        m.col_index.push_back(col);
        m.value.push_back(number(c));
      }
      m.row_start.push_back(m.value.size());
    }
    return true;
  };
  if (rows_first ? !(rows() && columns()) : !(columns() && rows())) { return false; }
  // The entries of a row in increasing column order, as well_formed asks.
  for (int32_t i = 0; i < m.nrows; ++i) {
    std::vector<std::pair<int32_t, double>> entries;
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      entries.push_back({m.col_index[e], m.value[e]});
    }
    std::sort(entries.begin(), entries.end());
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      m.col_index[e] = entries[e - m.row_start[i]].first;
      m.value[e]     = entries[e - m.row_start[i]].second;
    }
  }
  return well_formed(m);
}

std::string escaped(const std::string& text)
{
  std::string out;
  for (char ch : text) {
    if (ch == '"' || ch == '\\') { out += '\\'; }
    out += ch == '\n' ? ' ' : ch;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv)
{
  uint64_t seed       = 0;
  const char* profile = nullptr;
  const char* file    = nullptr;
  const char* post    = nullptr;
  bool singletons = false, columns = false, probing = false, wide = false, switches = false;
  bool skew = false, skew_singletons = false, skew_kept = false, has_variant = false;
  bool show_code = false;
  int32_t table  = switch_count;
  std::vector<int32_t> set, off, only;
  int32_t alone = -1;
  for (int i = 1; i < argc; ++i) {
    auto is     = [&](const char* name) { return !std::strcmp(argv[i], name); };
    auto family = [&](const char* name) {
      for (int32_t r = 0; r < rule::count; ++r) {
        if (!std::strcmp(name, rule_name(r))) { return r; }
      }
      std::fprintf(stderr, "attack_dump: %s is no rule family\n", name);
      std::exit(2);
    };
    if (is("--seed") && i + 1 < argc) { seed = std::strtoull(argv[++i], nullptr, 10); }
    if (is("--variant") && i + 1 < argc) {
      seed        = std::strtoull(argv[++i], nullptr, 10);
      has_variant = true;
    }
    if (is("--profile") && i + 1 < argc) { profile = argv[++i]; }
    if (is("--model") && i + 1 < argc) { file = argv[++i]; }
    if (is("--post") && i + 1 < argc) { post = argv[++i]; }
    if (is("--singletons")) { singletons = true; }
    if (is("--columns")) { columns = true; }
    if (is("--probing")) { probing = true; }
    if (is("--probing-wide")) { probing = wide = true; }
    if (is("--switches")) { switches = true; }
    if (is("--code")) { show_code = true; }
    if (is("--table") && i + 1 < argc) { table = std::atoi(argv[++i]); }
    if (is("--skew")) { skew = true; }
    if (is("--skew-singletons")) { skew = skew_singletons = true; }
    if (is("--skew-kept")) { skew = skew_kept = true; }
    if (is("--off") && i + 1 < argc) { off.push_back(family(argv[++i])); }
    if (is("--alone") && i + 1 < argc) { alone = family(argv[++i]); }
    if (is("--only") && i + 1 < argc) {
      // Families with commas between them: every other one is switched off.
      std::string list = argv[++i];
      for (size_t at = 0; at <= list.size();) {
        size_t end = list.find(',', at);
        if (end == std::string::npos) { end = list.size(); }
        only.push_back(family(list.substr(at, end - at).c_str()));
        at = end + 1;
      }
    }
    if ((is("--set") || is("--pin")) && i + 1 < argc) {
      int32_t k = gprs_tools::switch_index(argv[++i]);
      if (k < 0) {
        std::fprintf(stderr, "attack_dump: %s is no value\n", argv[i]);
        return 2;
      }
      set.push_back(k);
    }
  }
  case_t c;
  options_t options;
  std::vector<double> accepted;
  taken_t taken = taken_t::no;
  bool pairs = false, chains = false;
  if (file) {
    model_t m;
    if (!read_model(file, m)) {
      std::fprintf(stderr, "attack_dump: cannot read the model %s\n", file);
      return 2;
    }
    c = oracle::make_case(m, {}, {});
    if (has_variant) { options = variant(seed); }
  } else {
    bool found = false;
    for (const profile_t& p : profiles()) {
      if (!profile || std::strcmp(profile, p.name)) { continue; }
      found                         = true;
      generator_options_t generator = columns ? with_columns(p.options) : p.options;
      pairs                         = !std::strcmp(p.name, scale_pair_profile);
      chains                        = !std::strcmp(p.name, scale_chain_profile);
      if (probing) { generator = with_probing(generator, wide); }
      c = pairs    ? scale_pair_case(seed)
          : chains ? scale_chain_case(seed, accepted, taken)
                   : oracle::generate(seed, generator);
      if (singletons && !pairs && !chains) { c = add_singletons(c, seed, p.options); }
      skew_counts_t counts;
      if (skew && !pairs && !chains) {
        c = skew_rows(c, seed, p.options, skew_singletons, skew_kept, counts);
      }
    }
    if (!found) {
      std::fprintf(stderr, "attack_dump: no profile %s\n", profile ? profile : "(none)");
      return 2;
    }
    options = variant(seed);
  }
  for (int32_t r : off) {
    options.enabled[r] = false;
  }
  if (alone >= 0) {
    options.enabled.fill(false);
    options.enabled[alone] = true;
  }
  if (!only.empty()) {
    options.enabled.fill(false);
    for (int32_t r : only) {
      options.enabled[r] = true;
    }
  }
  std::vector<uint8_t> drawn(value_count, 0);
  if (switches) { gprs_tools::draw_switches(seed, table, options, drawn); }
  for (int32_t k : set) {
    drawn[k] = 1;
    switch_value(k).set(options);
  }
  result_t result = presolve(c.model, options);
  verdict_t v     = oracle::check_result(c, options, result);
  bool carried    = gprs_check::carries_model(result.status);
  write_model(c.model, 0, "model");
  if (carried) { write_model(result.reduced, 1, "reduced"); }
  std::string with;
  for (int32_t k = 0; k < value_count; ++k) {
    if (drawn[k]) { with += std::string(with.empty() ? "" : ",") + switch_value(k).name; }
  }
  std::string part = "-";
  sides_t sides;
  bool is_relaxed = false;
  if (carried) {
    gprs_check::structure_report_t s = gprs_check::structure_check(c.model, result, options);
    part                             = "";
    if (!s.stack_error.empty()) { part += " stack"; }
    if (s.lost_integers) { part += " types"; }
    if (s.bound_failures) { part += " bounds"; }
    if (s.row_failures) { part += " rows"; }
    if (s.kept_failures) { part += " kept_rows"; }
    if (s.added_failures) { part += " added_rows"; }
    if (s.box_failures || s.integral_failures || s.snapshot_failures) { part += " columns"; }
    if (s.objective_failures) { part += " objective"; }
    if (s.postsolve_failures) { part += " postsolve"; }
    if (part.empty()) { part = "ok"; }
    sides      = side_points(c.model, result, options.tol);
    is_relaxed = relaxed(c, options, result);
  }
  std::printf("{\"result\": \"%s\", \"hash\": \"%016" PRIx64 "\", \"stack\": \"%016" PRIx64
              "\", \"fixed_point\": %d, \"rounds\": %d, \"oracle\": \"%s\", \"structure\": \"%s\", "
              "\"side_points\": %lld, \"side_failed\": %lld, \"side_worst\": %.17g, "
              "\"relaxed\": %d, \"values\": \"%s\", \"aliases\": %d, \"parallel\": %lld, "
              "\"probing_rows\": %lld, \"options\": ",
              status_name(result.status),
              result.hash,
              carried ? postsolve_hash(result.postsolve) : 0,
              (int)result.fixed_point,
              result.rounds,
              escaped(v.ok ? "ok" : v.message).c_str(),
              part.c_str(),
              (long long)sides.points,
              (long long)sides.failed,
              sides.worst,
              (int)is_relaxed,
              with.c_str(),
              (int)result.postsolve.aliases.size(),
              (long long)result.stats[rule::parallel_rows].findings,
              (long long)result.columns.probing_rows);
  gprs_tools::write_options(stdout, options);
  // A reduced model without columns has one point: what it postsolves to, and by how much the
  // model rejects that.
  if (carried && result.reduced.ncols == 0) {
    std::vector<double> none, back;
    result.postsolve.postsolve(none, back);
    point_check_t at = check_point(c.model, back);
    std::printf(
      ", \"empty_point\": {\"row\": %.17g, \"bound\": %.17g, \"integrality\": %.17g, "
      "\"x\": [",
      at.row_violation,
      at.bound_violation,
      at.integrality_violation);
    for (size_t j = 0; j < back.size(); ++j) {
      std::printf("%s\"%s\"", j ? ", " : "", hex(back[j]).c_str());
    }
    std::printf("]}");
  }
  if (post && carried) {
    std::ifstream in(post);
    std::string line;
    std::printf(", \"post\": [");
    bool first = true;
    while (std::getline(in, line)) {
      std::istringstream text(line);
      std::vector<double> x, back;
      std::string item;
      while (text >> item) {
        x.push_back(number(item));
      }
      if ((int32_t)x.size() != result.reduced.ncols) { continue; }
      result.postsolve.postsolve(x, back);
      point_check_t at = check_point(c.model, back);
      std::printf("%s{\"row\": %.17g, \"bound\": %.17g, \"integrality\": %.17g, \"x\": [",
                  first ? "" : ", ",
                  at.row_violation,
                  at.bound_violation,
                  at.integrality_violation);
      first = false;
      for (size_t j = 0; j < back.size(); ++j) {
        std::printf("%s\"%s\"", j ? ", " : "", hex(back[j]).c_str());
      }
      std::printf("]}");
    }
    std::printf("]");
  }
  std::printf("}\n");
  if (show_code) { std::printf("%s\n", oracle::to_code(c).c_str()); }
  return 0;
}
