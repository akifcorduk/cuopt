/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// gprs_undo_time <model.csr> [--solutions <file.gprssol>]... [--reps <n>] [--json <file>]
// Scratch tool of milestone M0 of the Stage 1 GPU plan (amendment AM-33 (g)): the seconds of the
// crush of one point (postsolve_t::crush) and of the postsolve of one point
// (postsolve_t::postsolve), next to the seconds of the presolve that made the record stack, and
// the size of that stack. Nothing of the engine is changed; the presolve runs at the defaults
// (with GPRS_BATCH in the environment, in that position of the batch prototype).
//
// Points. "synthetic": every column at its lower bound when that is finite, else at its upper
// bound when that is finite, else at 0. It is a point of the box and in general not feasible.
// "solution <k>": the last point (the best one) of the k-th solution file whose column count
// is that of the dump (check/solution_file.hpp). Each point is crushed, and the crushed point
// is postsolved. The postsolved point is tested in the original model (check_point); for a
// solution the violations show that the path is the one a caller runs.
// Each of the two calls is repeated --reps times (default 5) into the same output vector; the
// report holds the first call, which also pays for the pages of the output, and the smallest.
// Exit code 0 when the tool ran, 1 when a file cannot be read, 2 on a usage error.

#include "../check/solution_file.hpp"

#include <gprs/batch_proto.hpp>
#include <gprs/io.hpp>
#include <gprs/presolve.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

double now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct timing_t {
  double first    = 0.;
  double smallest = 0.;
  double largest  = 0.;
};

template <typename call_t>
timing_t timed(int reps, call_t call)
{
  timing_t t;
  for (int k = 0; k < reps; ++k) {
    double begin = now();
    call();
    double s = now() - begin;
    if (k == 0) {
      t.first = t.smallest = t.largest = s;
    } else {
      t.smallest = std::min(t.smallest, s);
      t.largest  = std::max(t.largest, s);
    }
  }
  return t;
}

void write_point(FILE* out,
                 const char* name,
                 const gprs::model_t& model,
                 const gprs::result_t& result,
                 const std::vector<double>& x,
                 int reps,
                 bool last)
{
  std::vector<double> reduced, back;
  timing_t crush         = timed(reps, [&] { result.postsolve.crush(x, reduced); });
  timing_t postsolve     = timed(reps, [&] { result.postsolve.postsolve(reduced, back); });
  gprs::point_check_t in = gprs::check_point(model, x);
  gprs::point_check_t to = gprs::check_point(result.reduced, reduced);
  gprs::point_check_t re = gprs::check_point(model, back);
  int64_t moved          = 0;
  for (int32_t j = 0; j < model.ncols; ++j) {
    moved += back[j] != x[j];
  }
  std::fprintf(
    out,
    "    {\"point\": \"%s\", \"crush_first\": %.9f, \"crush_min\": %.9f, \"crush_max\": %.9f, "
    "\"postsolve_first\": %.9f, \"postsolve_min\": %.9f, \"postsolve_max\": %.9f, "
    "\"in_row_violation\": %.3g, \"in_bound_violation\": %.3g, \"in_integrality_violation\": %.3g, "
    "\"reduced_row_violation\": %.3g, \"reduced_bound_violation\": %.3g, "
    "\"back_row_violation\": %.3g, \"back_bound_violation\": %.3g, "
    "\"back_integrality_violation\": %.3g, \"in_objective\": %.17g, \"back_objective\": %.17g, "
    "\"columns_moved\": %lld}%s\n",
    name,
    crush.first,
    crush.smallest,
    crush.largest,
    postsolve.first,
    postsolve.smallest,
    postsolve.largest,
    in.row_violation,
    in.bound_violation,
    in.integrality_violation,
    to.row_violation,
    to.bound_violation,
    re.row_violation,
    re.bound_violation,
    re.integrality_violation,
    in.objective,
    re.objective,
    (long long)moved,
    last ? "" : ",");
}

void write_report(FILE* out,
                  const std::string& path,
                  const gprs::model_t& model,
                  const gprs::result_t& result,
                  const std::vector<std::vector<double>>& points,
                  const std::vector<std::string>& names,
                  int reps)
{
  const gprs::postsolve_t& ps = result.postsolve;
  int64_t kinds[3]            = {};
  for (const gprs::col_from_rows_record_t& r : ps.col_from_rows) {
    ++kinds[(int)r.kind];
  }
  int64_t removed = 0;
  for (uint8_t r : ps.col_removed) {
    removed += r != 0;
  }
  int64_t bytes = (int64_t)ps.order.size() * sizeof(gprs::record_kind_t) +
                  (int64_t)ps.fixed_cols.size() * sizeof(gprs::fixed_col_record_t) +
                  (int64_t)ps.aliases.size() * sizeof(gprs::alias_record_t) +
                  (int64_t)ps.parallel_rows.size() * sizeof(gprs::parallel_row_record_t) +
                  (int64_t)ps.row_additions.size() * sizeof(gprs::row_addition_record_t) +
                  (int64_t)ps.col_from_rows.size() * sizeof(gprs::col_from_rows_record_t) +
                  (int64_t)ps.record_cols.size() * sizeof(gprs::record_col_t) +
                  (int64_t)ps.saved_rows.size() * sizeof(gprs::saved_row_t) +
                  (int64_t)ps.record_coefficients.size() * sizeof(double) +
                  (int64_t)ps.saved_entries.col.size() * (sizeof(int32_t) + sizeof(double));
  std::string name = path.substr(path.find_last_of('/') + 1);
  if (name.size() > 4 && name.compare(name.size() - 4, 4, ".csr") == 0) {
    name.resize(name.size() - 4);
  }
  std::fprintf(out, "{\n  \"instance\": \"%s\",\n", name.c_str());
  std::fprintf(out, "  \"status\": \"%s\",\n", gprs::status_name(result.status));
  std::fprintf(out, "  \"batch_mode\": %d,\n", gprs::proto::mode());
  std::fprintf(out,
               "  \"original\": {\"rows\": %d, \"cols\": %d, \"nnz\": %lld},\n",
               model.nrows,
               model.ncols,
               (long long)model.nnz());
  std::fprintf(out,
               "  \"reduced\": {\"rows\": %d, \"cols\": %d, \"nnz\": %lld},\n",
               result.reduced.nrows,
               result.reduced.ncols,
               (long long)result.reduced.nnz());
  std::fprintf(out, "  \"hash\": \"%016llx\",\n", (unsigned long long)result.hash);
  std::fprintf(out, "  \"presolve_seconds\": %.6f,\n", result.seconds);
  std::fprintf(out,
               "  \"records\": {\"all\": %zu, \"fixed_col\": %zu, \"alias\": %zu, "
               "\"parallel_row\": %zu, \"row_addition\": %zu, \"col_from_rows\": %zu, "
               "\"defined\": %lld, \"interval\": %lld, \"forcing\": %lld},\n",
               ps.order.size(),
               ps.fixed_cols.size(),
               ps.aliases.size(),
               ps.parallel_rows.size(),
               ps.row_additions.size(),
               ps.col_from_rows.size(),
               (long long)kinds[0],
               (long long)kinds[1],
               (long long)kinds[2]);
  std::fprintf(out,
               "  \"saved\": {\"rows\": %zu, \"entries\": %zu, \"record_cols\": %zu, "
               "\"record_coefficients\": %zu},\n",
               ps.saved_rows.size(),
               ps.saved_entries.col.size(),
               ps.record_cols.size(),
               ps.record_coefficients.size());
  std::fprintf(out,
               "  \"columns_removed_by_records\": %lld,\n  \"stack_bytes\": %lld,\n",
               (long long)removed,
               (long long)bytes);
  std::fprintf(out, "  \"reps\": %d,\n  \"points\": [\n", reps);
  for (size_t k = 0; k < points.size(); ++k) {
    write_point(out, names[k].c_str(), model, result, points[k], reps, k + 1 == points.size());
  }
  std::fprintf(out, "  ]\n}\n");
}

int usage()
{
  std::fprintf(stderr,
               "usage: gprs_undo_time <model.csr> [--solutions <file.gprssol>]... [--reps <n>] "
               "[--json <file>]\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv)
{
  std::string path, json_path;
  std::vector<std::string> solution_paths;
  int reps = 5;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--json" && i + 1 < argc) {
      json_path = argv[++i];
    } else if (arg == "--solutions" && i + 1 < argc) {
      solution_paths.push_back(argv[++i]);
    } else if (arg == "--reps" && i + 1 < argc) {
      reps = std::atoi(argv[++i]);
    } else if (path.empty() && arg[0] != '-') {
      path = arg;
    } else {
      return usage();
    }
  }
  if (path.empty() || reps < 1) { return usage(); }

  gprs::model_t model;
  std::string error;
  if (!gprs::read_csr_dump(path, model, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  gprs::options_t options;
  gprs::result_t result = gprs::presolve(model, options);

  std::vector<std::vector<double>> points;
  std::vector<std::string> names;
  bool has_model = result.status == gprs::status_t::reduced ||
                   result.status == gprs::status_t::unchanged ||
                   result.status == gprs::status_t::reduced_to_empty;
  if (has_model) {
    std::vector<double> x(model.ncols);
    for (int32_t j = 0; j < model.ncols; ++j) {
      x[j] = std::isfinite(model.col_lower[j])   ? model.col_lower[j]
             : std::isfinite(model.col_upper[j]) ? model.col_upper[j]
                                                 : 0.;
    }
    points.push_back(std::move(x));
    names.push_back("synthetic");
    for (size_t k = 0; k < solution_paths.size(); ++k) {
      gprs_check::solution_set_t set;
      if (!gprs_check::read_solutions(solution_paths[k], set, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
      }
      if (set.ncols != model.ncols || set.points.empty()) { continue; }
      points.push_back(set.points.back());
      names.push_back("solution " + std::to_string(k));
    }
  }
  // The report is written once: its calls are the timed ones.
  if (json_path.empty()) {
    write_report(stdout, path, model, result, points, names, reps);
    return 0;
  }
  std::string tmp = json_path + ".tmp";
  FILE* out       = std::fopen(tmp.c_str(), "w");
  if (!out) {
    std::fprintf(stderr, "cannot open %s\n", tmp.c_str());
    return 1;
  }
  write_report(out, path, model, result, points, names, reps);
  if (std::fclose(out) != 0 || std::rename(tmp.c_str(), json_path.c_str()) != 0) {
    std::fprintf(stderr, "cannot write %s\n", json_path.c_str());
    return 1;
  }
  return 0;
}
