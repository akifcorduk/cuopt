/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// gprs_strength <model.csr> --mode <b> [--base <a>] [--primal-only] [--examples <n>]
//               [--cap-a <n>] [--cap-b <n>]
// --cap-a, --cap-b: the cap of explicit propagation steps of run a and of run b (probe.hpp,
// step_cap; 0 = no cap; default: GPRS_STEP_CAP or 16).
// Scratch tool of milestone M0 of the Stage 1 GPU plan. Runs the presolve twice on one model,
// in the probe modes a (default 0) and b (include/gprs/probe.hpp), and prints one JSON line
// that says where the two reduced models differ and whether one of them is tighter.
// Rows and columns are matched by their index in the input model (the origin maps of the
// postsolve). For a column of both models: its bounds, cost and type. For a row of both: the
// same entries bit for bit; or one row a multiple of the other within 1e-9, where the sides
// are compared after the scaling; or other coefficients on the same columns; or other columns.
// A difference of two numbers is `rounding` when it is at most 1e-9 of their size (at least
// 1), else it is material and has a direction: a larger lower bound or side and a smaller
// upper one are tighter.
// verdict: identical (equal hashes); rounding (no material difference and the same rows,
// columns and entries); scaled (the same, with rows that are multiples of each other with
// equal sides after the scaling); a_tighter / b_tighter (material differences in bounds and sides
// only, all in one direction); mixed (both directions); structure (rows, columns, entries or
// coefficients differ, so that bounds and sides alone do not decide).
// Exit code 0 when both presolves ran, 1 when the dump cannot be read, 2 on a usage error.

#include <gprs/io.hpp>
#include <gprs/presolve.hpp>
#include <gprs/probe.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr double rounding_share = 1e-9;

struct tally_t {
  long long equal         = 0;
  long long rounding      = 0;
  long long tighter_a     = 0;
  long long tighter_b     = 0;
  double largest_rounding = 0.;
  // Largest material difference over the size of the two values (at least 1); infinite when
  // one of the two is infinite and the other is not.
  double largest_material = 0.;
};

// lower: a larger value is tighter. For an upper bound or side the caller negates both.
void compare_lower(double a, double b, tally_t& t)
{
  if (a == b) {
    ++t.equal;
    return;
  }
  if (std::isinf(a) || std::isinf(b)) {
    ++(a > b ? t.tighter_a : t.tighter_b);
    t.largest_material = gprs::inf;
    return;
  }
  double size = std::fmax(1., std::fmax(std::fabs(a), std::fabs(b)));
  double off  = std::fabs(a - b) / size;
  if (off <= rounding_share) {
    ++t.rounding;
    t.largest_rounding = std::fmax(t.largest_rounding, off);
    return;
  }
  ++(a > b ? t.tighter_a : t.tighter_b);
  t.largest_material = std::fmax(t.largest_material, off);
}

void print_tally(const char* name, const tally_t& t)
{
  std::printf(
    "\"%s\": {\"equal\": %lld, \"rounding\": %lld, \"tighter_a\": %lld, \"tighter_b\": %lld, "
    "\"largest_rounding\": %.3g, \"largest_material\": ",
    name,
    t.equal,
    t.rounding,
    t.tighter_a,
    t.tighter_b,
    t.largest_rounding);
  if (std::isinf(t.largest_material)) {
    std::printf("\"inf\"}");
  } else {
    std::printf("%.3g}", t.largest_material);
  }
}

int usage()
{
  std::fprintf(stderr,
               "usage: gprs_strength <model.csr> --mode <b> [--base <a>] [--primal-only] "
               "[--examples <n>]\n");
  return 2;
}

void print_list(const char* name, const std::vector<int32_t>& list, size_t examples)
{
  std::printf("\"%s\": [", name);
  for (size_t k = 0; k < list.size() && k < examples; ++k) {
    std::printf("%s%d", k ? ", " : "", list[k]);
  }
  std::printf("]");
}

}  // namespace

int main(int argc, char** argv)
{
  std::string path;
  gprs::options_t options;
  int mode_a = 0, mode_b = -1;
  size_t examples = 5;
  long cap_a = -1, cap_b = -1;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--mode" && i + 1 < argc) {
      mode_b = std::atoi(argv[++i]);
    } else if (arg == "--base" && i + 1 < argc) {
      mode_a = std::atoi(argv[++i]);
    } else if (arg == "--examples" && i + 1 < argc) {
      examples = std::atoi(argv[++i]);
    } else if (arg == "--cap-a" && i + 1 < argc) {
      cap_a = std::atol(argv[++i]);
    } else if (arg == "--cap-b" && i + 1 < argc) {
      cap_b = std::atol(argv[++i]);
    } else if (arg == "--primal-only") {
      options.primal_only = true;
    } else if (path.empty() && arg[0] != '-') {
      path = arg;
    } else {
      return usage();
    }
  }
  if (path.empty() || mode_b < 0) { return usage(); }
  gprs::model_t model;
  std::string error;
  if (!gprs::read_csr_dump(path, model, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  gprs::probe::set_mode(mode_a);
  if (cap_a >= 0) { gprs::probe::set_step_cap((uint32_t)cap_a); }
  unsigned used_cap_a = gprs::probe::step_cap();
  gprs::result_t ra   = gprs::presolve(model, options);
  gprs::probe::set_mode(mode_b);
  if (cap_b >= 0) { gprs::probe::set_step_cap((uint32_t)cap_b); }
  unsigned used_cap_b = gprs::probe::step_cap();
  gprs::result_t rb   = gprs::presolve(model, options);

  std::string name = path;
  size_t slash     = name.find_last_of('/');
  if (slash != std::string::npos) { name = name.substr(slash + 1); }
  if (name.size() > 4 && name.substr(name.size() - 4) == ".csr") {
    name = name.substr(0, name.size() - 4);
  }
  std::printf("{\"n\": \"%s\", \"mode_a\": %d, \"mode_b\": %d, \"cap_a\": %u, \"cap_b\": %u, "
              "\"primal_only\": %s, ",
              name.c_str(),
              mode_a,
              mode_b,
              used_cap_a,
              used_cap_b,
              options.primal_only ? "true" : "false");
  std::printf("\"status\": [\"%s\", \"%s\"], \"hash\": [\"%016llx\", \"%016llx\"], ",
              gprs::status_name(ra.status),
              gprs::status_name(rb.status),
              (unsigned long long)ra.hash,
              (unsigned long long)rb.hash);
  const gprs::model_t& a = ra.reduced;
  const gprs::model_t& b = rb.reduced;
  std::printf("\"a\": [%d, %d, %lld], \"b\": [%d, %d, %lld], ",
              a.nrows,
              a.ncols,
              (long long)a.nnz(),
              b.nrows,
              b.ncols,
              (long long)b.nnz());
  if (ra.hash == rb.hash) {
    std::printf("\"verdict\": \"identical\"}\n");
    return 0;
  }

  const std::vector<int32_t>& col_a = ra.postsolve.col_origin;
  const std::vector<int32_t>& col_b = rb.postsolve.col_origin;
  const std::vector<int32_t>& row_a = ra.postsolve.row_origin;
  const std::vector<int32_t>& row_b = rb.postsolve.row_origin;
  std::vector<int32_t> col_of_b(model.ncols, -1), row_of_b(model.nrows, -1);
  for (int32_t j = 0; j < b.ncols; ++j) {
    col_of_b[col_b[j]] = j;
  }
  for (int32_t i = 0; i < b.nrows; ++i) {
    row_of_b[row_b[i]] = i;
  }

  tally_t lower, upper, cost, row_lower, row_upper, scaled_lower, scaled_upper;
  std::vector<int32_t> cols_only_a, cols_only_b, rows_only_a, rows_only_b;
  std::vector<int32_t> type_differs, coefficient_rows, support_rows, scaled_rows;
  std::vector<int32_t> bound_cols, side_rows;
  long long cols_common = 0;
  std::vector<uint8_t> col_in_a(model.ncols, 0), row_in_a(model.nrows, 0);
  for (int32_t j = 0; j < a.ncols; ++j) {
    int32_t origin   = col_a[j];
    col_in_a[origin] = 1;
    int32_t other    = col_of_b[origin];
    if (other < 0) {
      cols_only_a.push_back(origin);
      continue;
    }
    ++cols_common;
    long long material = lower.tighter_a + lower.tighter_b + upper.tighter_a + upper.tighter_b;
    compare_lower(a.col_lower[j], b.col_lower[other], lower);
    compare_lower(-a.col_upper[j], -b.col_upper[other], upper);
    if (lower.tighter_a + lower.tighter_b + upper.tighter_a + upper.tighter_b != material) {
      bound_cols.push_back(origin);
    }
    // A cost has no direction: tighter_a counts a larger one in a.
    compare_lower(a.cost[j], b.cost[other], cost);
    if (a.col_type[j] != b.col_type[other]) { type_differs.push_back(origin); }
  }
  for (int32_t j = 0; j < b.ncols; ++j) {
    if (!col_in_a[col_b[j]]) { cols_only_b.push_back(col_b[j]); }
  }

  long long rows_common = 0, rows_same_entries = 0;
  long long smaller_in_a = 0, smaller_in_b = 0, entries_only_a = 0, entries_only_b = 0;
  for (int32_t i = 0; i < a.nrows; ++i) {
    int32_t origin   = row_a[i];
    row_in_a[origin] = 1;
    int32_t other    = row_of_b[origin];
    if (other < 0) {
      rows_only_a.push_back(origin);
      continue;
    }
    ++rows_common;
    int64_t pa = a.row_start[i], ea = a.row_start[i + 1];
    int64_t pb = b.row_start[other], eb = b.row_start[other + 1];
    bool same_support = ea - pa == eb - pb;
    for (int64_t k = 0; same_support && k < ea - pa; ++k) {
      same_support = col_a[a.col_index[pa + k]] == col_b[b.col_index[pb + k]];
    }
    if (!same_support) {
      support_rows.push_back(origin);
      // Entries of one side only, by a merge of the two sorted rows.
      int64_t x = pa, y = pb;
      while (x < ea || y < eb) {
        int32_t cx = x < ea ? col_a[a.col_index[x]] : model.ncols;
        int32_t cy = y < eb ? col_b[b.col_index[y]] : model.ncols;
        if (cx == cy) {
          ++x;
          ++y;
        } else if (cx < cy) {
          ++entries_only_a;
          ++x;
        } else {
          ++entries_only_b;
          ++y;
        }
      }
      continue;
    }
    bool same_bits = true;
    for (int64_t k = 0; k < ea - pa; ++k) {
      same_bits = same_bits && a.value[pa + k] == b.value[pb + k];
    }
    if (same_bits) {
      ++rows_same_entries;
      long long material =
        row_lower.tighter_a + row_lower.tighter_b + row_upper.tighter_a + row_upper.tighter_b;
      compare_lower(a.row_lower[i], b.row_lower[other], row_lower);
      compare_lower(-a.row_upper[i], -b.row_upper[other], row_upper);
      if (row_lower.tighter_a + row_lower.tighter_b + row_upper.tighter_a + row_upper.tighter_b !=
          material) {
        side_rows.push_back(origin);
      }
      continue;
    }
    // b = ratio * a on every entry, within the share.
    double ratio      = ea > pa ? b.value[pb] / a.value[pa] : 1.;
    bool proportional = std::isfinite(ratio) && ratio != 0.;
    for (int64_t k = 0; proportional && k < ea - pa; ++k) {
      double image = ratio * a.value[pa + k];
      proportional =
        std::fabs(b.value[pb + k] - image) <= rounding_share * std::fabs(b.value[pb + k]);
    }
    if (proportional) {
      scaled_rows.push_back(origin);
      double low = a.row_lower[i] * ratio, high = a.row_upper[i] * ratio;
      if (ratio < 0) {
        double t = low;
        low      = high;
        high     = t;
      }
      compare_lower(low, b.row_lower[other], scaled_lower);
      compare_lower(-high, -b.row_upper[other], scaled_upper);
      continue;
    }
    coefficient_rows.push_back(origin);
    for (int64_t k = 0; k < ea - pa; ++k) {
      double x = std::fabs(a.value[pa + k]), y = std::fabs(b.value[pb + k]);
      if (std::fabs(x - y) <= rounding_share * std::fmax(x, y)) { continue; }
      ++(x < y ? smaller_in_a : smaller_in_b);
    }
  }
  for (int32_t i = 0; i < b.nrows; ++i) {
    if (!row_in_a[row_b[i]]) { rows_only_b.push_back(row_b[i]); }
  }
  tally_t offset;
  compare_lower(a.objective_offset, b.objective_offset, offset);

  bool structure = !cols_only_a.empty() || !cols_only_b.empty() || !rows_only_a.empty() ||
                   !rows_only_b.empty() || !type_differs.empty() || !coefficient_rows.empty() ||
                   !support_rows.empty();
  long long for_a = lower.tighter_a + upper.tighter_a + row_lower.tighter_a + row_upper.tighter_a +
                    scaled_lower.tighter_a + scaled_upper.tighter_a;
  long long for_b = lower.tighter_b + upper.tighter_b + row_lower.tighter_b + row_upper.tighter_b +
                    scaled_lower.tighter_b + scaled_upper.tighter_b;
  bool other_material = cost.tighter_a + cost.tighter_b + offset.tighter_a + offset.tighter_b > 0;
  const char* verdict = structure                ? "structure"
                        : for_a > 0 && for_b > 0 ? "mixed"
                        : for_a > 0              ? "a_tighter"
                        : for_b > 0              ? "b_tighter"
                        : other_material         ? "cost_or_offset"
                        : !scaled_rows.empty()   ? "scaled"
                                                 : "rounding";
  std::printf(
    "\"verdict\": \"%s\", \"cols_common\": %lld, \"rows_common\": %lld, "
    "\"rows_same_entries\": %lld, ",
    verdict,
    cols_common,
    rows_common,
    rows_same_entries);
  std::printf(
    "\"cols_only_a\": %zu, \"cols_only_b\": %zu, \"rows_only_a\": %zu, "
    "\"rows_only_b\": %zu, \"type_differs\": %zu, \"rows_scaled\": %zu, "
    "\"rows_other_coefficients\": %zu, \"rows_other_columns\": %zu, ",
    cols_only_a.size(),
    cols_only_b.size(),
    rows_only_a.size(),
    rows_only_b.size(),
    type_differs.size(),
    scaled_rows.size(),
    coefficient_rows.size(),
    support_rows.size());
  std::printf(
    "\"coefficients_smaller_in_a\": %lld, \"coefficients_smaller_in_b\": %lld, "
    "\"entries_only_a\": %lld, \"entries_only_b\": %lld, ",
    smaller_in_a,
    smaller_in_b,
    entries_only_a,
    entries_only_b);
  print_tally("col_lower", lower);
  std::printf(", ");
  print_tally("col_upper", upper);
  std::printf(", ");
  print_tally("cost", cost);
  std::printf(", ");
  print_tally("row_lower", row_lower);
  std::printf(", ");
  print_tally("row_upper", row_upper);
  std::printf(", ");
  print_tally("scaled_row_lower", scaled_lower);
  std::printf(", ");
  print_tally("scaled_row_upper", scaled_upper);
  std::printf(", ");
  print_tally("offset", offset);
  std::printf(
    ", \"offsets\": [%.17g, %.17g], \"examples\": {", a.objective_offset, b.objective_offset);
  print_list("cols_only_a", cols_only_a, examples);
  std::printf(", ");
  print_list("cols_only_b", cols_only_b, examples);
  std::printf(", ");
  print_list("rows_only_a", rows_only_a, examples);
  std::printf(", ");
  print_list("rows_only_b", rows_only_b, examples);
  std::printf(", ");
  print_list("rows_scaled", scaled_rows, examples);
  std::printf(", ");
  print_list("rows_other_coefficients", coefficient_rows, examples);
  std::printf(", ");
  print_list("rows_other_columns", support_rows, examples);
  std::printf(", ");
  print_list("cols_other_bounds", bound_cols, examples);
  std::printf(", ");
  print_list("rows_other_sides", side_rows, examples);
  std::printf("}}\n");
  return 0;
}
