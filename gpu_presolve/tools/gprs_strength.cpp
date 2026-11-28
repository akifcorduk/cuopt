/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// gprs_strength <model.csr> [--a <bits>] [--b <bits>] [--json <file>] [--examples <n>]
// Scratch tool of milestone M0 of the Stage 1 GPU plan: the strength note of two reduced models
// of one instance. The presolve runs twice in one process, in two positions of the batch
// prototype (gprs/batch_proto.hpp; default --a 0, today's order, and --b 7, the batch rounds),
// and the two reduced models are compared through the original indices of their rows and
// columns (postsolve_t::row_origin, col_origin):
//   columns  in both, only in A, only in B (with what the other side did with the column: fixed,
//            alias, col_from_rows, or other); for the columns in both: the lower and the upper
//            bound tighter in A, tighter in B, equal as doubles (and of those, with other bits);
//            differences of at most 1e-9 relative are counted apart; costs that differ.
//   rows     in both, only in A, only in B; for the rows in both: entries equal bit for bit (then
//            each side tighter in A, tighter in B, equal), the same columns with proportional
//            coefficients, the same columns with other coefficients (entries smaller in
//            absolute value in A, in B), other columns.
//   rows only in one model: redundant in the box of the other model (smallest and largest
//            activity of the row over the bounds of the other model, with the columns that the
//            other model fixed at their values, inside the sides within 1e-9 relative), not
//            redundant, or not tested (a column of the row left the other model through an
//            alias or a col_from_rows record).
// A is tighter where its lower bound or lower side is larger or its upper bound or upper side
// smaller. Nothing of the engine is changed. Exit code 0 when the tool ran, 1 when a file
// cannot be read or written, 2 on a usage error.

#include <gprs/batch_proto.hpp>
#include <gprs/io.hpp>
#include <gprs/presolve.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

struct side_t {
  gprs::result_t result;
  std::vector<int32_t> row_at;  // original row -> reduced row, -1
  std::vector<int32_t> col_at;  // original column -> reduced column, -1
  std::vector<uint8_t> gone;    // 0 unknown, 1 fixed, 2 alias, 3 col_from_rows
  std::vector<double> fixed_value;

  void index(const gprs::model_t& original)
  {
    const gprs::postsolve_t& ps = result.postsolve;
    row_at.assign(original.nrows, -1);
    col_at.assign(original.ncols, -1);
    gone.assign(original.ncols, 0);
    fixed_value.assign(original.ncols, 0.);
    for (size_t r = 0; r < ps.row_origin.size(); ++r) {
      row_at[ps.row_origin[r]] = (int32_t)r;
    }
    for (size_t c = 0; c < ps.col_origin.size(); ++c) {
      col_at[ps.col_origin[c]] = (int32_t)c;
    }
    for (const gprs::fixed_col_record_t& f : ps.fixed_cols) {
      gone[f.col]        = 1;
      fixed_value[f.col] = f.value;
    }
    for (const gprs::alias_record_t& a : ps.aliases) {
      gone[a.col] = 2;
    }
    for (const gprs::col_from_rows_record_t& r : ps.col_from_rows) {
      for (int32_t k = r.cols_begin; k < r.cols_end; ++k) {
        gone[ps.record_cols[k].col] = 3;
      }
    }
  }

  // The entries of a reduced row as (original column, value), ascending.
  void row_entries(int32_t reduced_row, std::vector<std::pair<int32_t, double>>& out) const
  {
    const gprs::model_t& m = result.reduced;
    out.clear();
    for (int64_t e = m.row_start[reduced_row]; e < m.row_start[reduced_row + 1]; ++e) {
      out.emplace_back(result.postsolve.col_origin[m.col_index[e]], m.value[e]);
    }
    std::sort(out.begin(), out.end());
  }
};

bool has_model(const gprs::result_t& r)
{
  return r.status == gprs::status_t::reduced || r.status == gprs::status_t::unchanged ||
         r.status == gprs::status_t::reduced_to_empty;
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

bool tiny(double a, double b)
{
  if (std::isinf(a) || std::isinf(b)) { return false; }
  return std::fabs(a - b) <= 1e-9 * std::max(1., std::max(std::fabs(a), std::fabs(b)));
}

// Which of two values is the tighter lower limit (larger) or, with upper, upper limit (smaller).
struct tally_t {
  long long a_tighter = 0, b_tighter = 0, equal = 0, equal_other_bits = 0, tiny_differences = 0;
  double largest_difference = 0.;
  void add(double a, double b, bool upper)
  {
    if (a == b) {
      ++equal;
      equal_other_bits += !same_bits(a, b);
      return;
    }
    if (tiny(a, b)) { ++tiny_differences; }
    if (std::isfinite(a) && std::isfinite(b)) {
      largest_difference = std::max(largest_difference, std::fabs(a - b));
    }
    bool a_wins = upper ? a < b : a > b;
    ++(a_wins ? a_tighter : b_tighter);
  }
  void write(FILE* out, const char* name) const
  {
    std::fprintf(out,
                 "\"%s\": {\"a_tighter\": %lld, \"b_tighter\": %lld, \"equal\": %lld, "
                 "\"equal_other_bits\": %lld, \"tiny_differences\": %lld, "
                 "\"largest_finite_difference\": %.6g}",
                 name,
                 a_tighter,
                 b_tighter,
                 equal,
                 equal_other_bits,
                 tiny_differences,
                 largest_difference);
  }
};

struct redundancy_t {
  long long redundant = 0, not_redundant = 0, not_tested = 0;
};

// Is the reduced row `row` of `from` redundant in the box of `in`?
void test_redundant(const side_t& from, int32_t row, const side_t& in, redundancy_t& count)
{
  const gprs::model_t& m   = from.result.reduced;
  const gprs::model_t& box = in.result.reduced;
  double lo = 0., hi = 0., scale = 1.;
  for (int64_t e = m.row_start[row]; e < m.row_start[row + 1]; ++e) {
    int32_t col = from.result.postsolve.col_origin[m.col_index[e]];
    double a    = m.value[e];
    int32_t at  = in.col_at[col];
    double l, u;
    if (at >= 0) {
      l = box.col_lower[at];
      u = box.col_upper[at];
    } else if (in.gone[col] == 1) {
      l = u = in.fixed_value[col];
    } else {
      ++count.not_tested;
      return;
    }
    lo += a > 0. ? a * l : a * u;
    hi += a > 0. ? a * u : a * l;
    if (std::isfinite(l)) { scale = std::max(scale, std::fabs(a * l)); }
    if (std::isfinite(u)) { scale = std::max(scale, std::fabs(a * u)); }
  }
  double tol = 1e-9 * scale;
  bool ok    = lo >= m.row_lower[row] - tol && hi <= m.row_upper[row] + tol;
  ++(ok ? count.redundant : count.not_redundant);
}

struct report_t {
  long long cols_both = 0, cols_only_a = 0, cols_only_b = 0;
  long long only_a_gone[4] = {}, only_b_gone[4] = {};
  tally_t col_lower, col_upper;
  long long cost_differs = 0, type_differs = 0;
  long long rows_both = 0, rows_only_a = 0, rows_only_b = 0;
  long long rows_same_entries = 0, rows_proportional = 0, rows_other_coefficients = 0,
            rows_other_columns = 0;
  tally_t row_lower, row_upper;
  long long entries_smaller_in_a = 0, entries_smaller_in_b = 0, entries_only_a = 0,
            entries_only_b = 0;
  redundancy_t only_a_rows, only_b_rows;
  std::string examples;
};

void compare(
  const side_t& A, const side_t& B, const gprs::model_t& original, int examples, report_t& rep)
{
  const gprs::model_t& a = A.result.reduced;
  const gprs::model_t& b = B.result.reduced;
  int shown              = 0;
  char line[512];
  for (int32_t j = 0; j < original.ncols; ++j) {
    int32_t ja = A.col_at[j], jb = B.col_at[j];
    if (ja >= 0 && jb >= 0) {
      ++rep.cols_both;
      rep.col_lower.add(a.col_lower[ja], b.col_lower[jb], false);
      rep.col_upper.add(a.col_upper[ja], b.col_upper[jb], true);
      rep.cost_differs += !same_bits(a.cost[ja], b.cost[jb]);
      rep.type_differs += a.col_type[ja] != b.col_type[jb];
      if (shown < examples &&
          (a.col_lower[ja] != b.col_lower[jb] || a.col_upper[ja] != b.col_upper[jb])) {
        std::snprintf(line,
                      sizeof(line),
                      // Bounds as text: JSON has no infinity.
                      "%s{\"col\": %d, \"a\": [\"%.17g\", \"%.17g\"], \"b\": [\"%.17g\", "
                      "\"%.17g\"]}",
                      shown ? ", " : "",
                      j,
                      a.col_lower[ja],
                      a.col_upper[ja],
                      b.col_lower[jb],
                      b.col_upper[jb]);
        rep.examples += line;
        ++shown;
      }
    } else if (ja >= 0) {
      ++rep.cols_only_a;
      ++rep.only_a_gone[B.gone[j]];
    } else if (jb >= 0) {
      ++rep.cols_only_b;
      ++rep.only_b_gone[A.gone[j]];
    }
  }
  std::vector<std::pair<int32_t, double>> ea, eb;
  for (int32_t i = 0; i < original.nrows; ++i) {
    int32_t ia = A.row_at[i], ib = B.row_at[i];
    if (ia >= 0 && ib >= 0) {
      ++rep.rows_both;
      A.row_entries(ia, ea);
      B.row_entries(ib, eb);
      bool same_cols = ea.size() == eb.size();
      for (size_t k = 0; same_cols && k < ea.size(); ++k) {
        same_cols = ea[k].first == eb[k].first;
      }
      if (!same_cols) {
        ++rep.rows_other_columns;
        size_t x = 0, y = 0;
        while (x < ea.size() || y < eb.size()) {
          if (y == eb.size() || (x < ea.size() && ea[x].first < eb[y].first)) {
            ++rep.entries_only_a;
            ++x;
          } else if (x == ea.size() || eb[y].first < ea[x].first) {
            ++rep.entries_only_b;
            ++y;
          } else {
            ++x;
            ++y;
          }
        }
        continue;
      }
      bool same = true;
      for (size_t k = 0; same && k < ea.size(); ++k) {
        same = same_bits(ea[k].second, eb[k].second);
      }
      if (same) {
        ++rep.rows_same_entries;
        rep.row_lower.add(a.row_lower[ia], b.row_lower[ib], false);
        rep.row_upper.add(a.row_upper[ia], b.row_upper[ib], true);
        continue;
      }
      double ratio      = ea.empty() ? 1. : ea[0].second / eb[0].second;
      bool proportional = true;
      for (size_t k = 0; proportional && k < ea.size(); ++k) {
        proportional =
          std::fabs(ea[k].second - ratio * eb[k].second) <= 1e-12 * std::fabs(ea[k].second);
      }
      if (proportional) {
        ++rep.rows_proportional;
        continue;
      }
      ++rep.rows_other_coefficients;
      for (size_t k = 0; k < ea.size(); ++k) {
        rep.entries_smaller_in_a += std::fabs(ea[k].second) < std::fabs(eb[k].second);
        rep.entries_smaller_in_b += std::fabs(eb[k].second) < std::fabs(ea[k].second);
      }
    } else if (ia >= 0) {
      ++rep.rows_only_a;
      test_redundant(A, ia, B, rep.only_a_rows);
    } else if (ib >= 0) {
      ++rep.rows_only_b;
      test_redundant(B, ib, A, rep.only_b_rows);
    }
  }
}

void write_side(FILE* out, const char* name, int mode, const gprs::result_t& r)
{
  long long fixed_point = r.fixed_point;
  std::fprintf(out,
               "  \"%s\": {\"mode\": %d, \"status\": \"%s\", \"hash\": \"%016llx\", \"rows\": %d, "
               "\"cols\": %d, \"nnz\": %lld, \"rounds\": %d, \"fixed_point\": %lld, "
               "\"offset\": %.17g, \"fixed_records\": %zu, \"alias_records\": %zu, "
               "\"col_from_rows_records\": %zu, \"seconds\": %.6f},\n",
               name,
               mode,
               gprs::status_name(r.status),
               (unsigned long long)r.hash,
               r.reduced.nrows,
               r.reduced.ncols,
               (long long)r.reduced.nnz(),
               r.rounds,
               fixed_point,
               r.reduced.objective_offset,
               r.postsolve.fixed_cols.size(),
               r.postsolve.aliases.size(),
               r.postsolve.col_from_rows.size(),
               r.seconds);
}

int usage()
{
  std::fprintf(stderr,
               "usage: gprs_strength <model.csr> [--a <bits>] [--b <bits>] [--json <file>] "
               "[--examples <n>]\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv)
{
  std::string path, json_path;
  int mode_a = 0, mode_b = 7, examples = 5;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--json" && i + 1 < argc) {
      json_path = argv[++i];
    } else if (arg == "--a" && i + 1 < argc) {
      mode_a = std::atoi(argv[++i]);
    } else if (arg == "--b" && i + 1 < argc) {
      mode_b = std::atoi(argv[++i]);
    } else if (arg == "--examples" && i + 1 < argc) {
      examples = std::atoi(argv[++i]);
    } else if (path.empty() && arg[0] != '-') {
      path = arg;
    } else {
      return usage();
    }
  }
  if (path.empty()) { return usage(); }
  gprs::model_t model;
  std::string error;
  if (!gprs::read_csr_dump(path, model, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  gprs::options_t options;
  side_t A, B;
  gprs::proto::set_mode(mode_a);
  A.result = gprs::presolve(model, options);
  gprs::proto::set_mode(mode_b);
  B.result = gprs::presolve(model, options);

  FILE* out = stdout;
  std::string tmp;
  if (!json_path.empty()) {
    tmp = json_path + ".tmp";
    out = std::fopen(tmp.c_str(), "w");
    if (!out) {
      std::fprintf(stderr, "cannot open %s\n", tmp.c_str());
      return 1;
    }
  }
  std::string name = path.substr(path.find_last_of('/') + 1);
  if (name.size() > 4 && name.compare(name.size() - 4, 4, ".csr") == 0) {
    name.resize(name.size() - 4);
  }
  std::fprintf(out, "{\n  \"instance\": \"%s\",\n", name.c_str());
  std::fprintf(out,
               "  \"original\": {\"rows\": %d, \"cols\": %d, \"nnz\": %lld},\n",
               model.nrows,
               model.ncols,
               (long long)model.nnz());
  write_side(out, "a", mode_a, A.result);
  write_side(out, "b", mode_b, B.result);
  bool comparable = has_model(A.result) && has_model(B.result);
  std::fprintf(out, "  \"same_hash\": %s,\n", A.result.hash == B.result.hash ? "true" : "false");
  std::fprintf(out, "  \"compared\": %s", comparable ? "true" : "false");
  if (comparable) {
    A.index(model);
    B.index(model);
    report_t rep;
    compare(A, B, model, examples, rep);
    std::fprintf(out,
                 ",\n  \"columns\": {\"both\": %lld, \"only_a\": %lld, \"only_b\": %lld, "
                 "\"only_a_in_b\": {\"other\": %lld, \"fixed\": %lld, \"alias\": %lld, "
                 "\"col_from_rows\": %lld}, \"only_b_in_a\": {\"other\": %lld, \"fixed\": %lld, "
                 "\"alias\": %lld, \"col_from_rows\": %lld}, \"cost_differs\": %lld, "
                 "\"type_differs\": %lld, ",
                 rep.cols_both,
                 rep.cols_only_a,
                 rep.cols_only_b,
                 rep.only_a_gone[0],
                 rep.only_a_gone[1],
                 rep.only_a_gone[2],
                 rep.only_a_gone[3],
                 rep.only_b_gone[0],
                 rep.only_b_gone[1],
                 rep.only_b_gone[2],
                 rep.only_b_gone[3],
                 rep.cost_differs,
                 rep.type_differs);
    rep.col_lower.write(out, "lower");
    std::fprintf(out, ", ");
    rep.col_upper.write(out, "upper");
    std::fprintf(out,
                 "},\n  \"rows\": {\"both\": %lld, \"only_a\": %lld, \"only_b\": %lld, "
                 "\"same_entries\": %lld, \"proportional\": %lld, \"other_coefficients\": %lld, "
                 "\"other_columns\": %lld, \"entries_smaller_in_a\": %lld, "
                 "\"entries_smaller_in_b\": %lld, \"entries_only_a\": %lld, "
                 "\"entries_only_b\": %lld, ",
                 rep.rows_both,
                 rep.rows_only_a,
                 rep.rows_only_b,
                 rep.rows_same_entries,
                 rep.rows_proportional,
                 rep.rows_other_coefficients,
                 rep.rows_other_columns,
                 rep.entries_smaller_in_a,
                 rep.entries_smaller_in_b,
                 rep.entries_only_a,
                 rep.entries_only_b);
    rep.row_lower.write(out, "lower");
    std::fprintf(out, ", ");
    rep.row_upper.write(out, "upper");
    std::fprintf(out,
                 "},\n  \"rows_only_a_in_box_of_b\": {\"redundant\": %lld, \"not_redundant\": "
                 "%lld, \"not_tested\": %lld},\n  \"rows_only_b_in_box_of_a\": {\"redundant\": "
                 "%lld, \"not_redundant\": %lld, \"not_tested\": %lld},\n",
                 rep.only_a_rows.redundant,
                 rep.only_a_rows.not_redundant,
                 rep.only_a_rows.not_tested,
                 rep.only_b_rows.redundant,
                 rep.only_b_rows.not_redundant,
                 rep.only_b_rows.not_tested);
    std::fprintf(out, "  \"bound_examples\": [%s]", rep.examples.c_str());
  }
  std::fprintf(out, "\n}\n");
  if (!json_path.empty() &&
      (std::fclose(out) != 0 || std::rename(tmp.c_str(), json_path.c_str()) != 0)) {
    std::fprintf(stderr, "cannot write %s\n", json_path.c_str());
    return 1;
  }
  return 0;
}
