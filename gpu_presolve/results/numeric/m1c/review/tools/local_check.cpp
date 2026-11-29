/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The solver-free part of check/gprs_check.cpp on a CSR dump, for a machine without HiGHS (the
// review of step M1c ran it on the Mac): the presolve in default and in primal-only mode, the
// structure check (check/structure_check.hpp) of each result, and the crush check
// (check/crush_check.hpp) with the points of the solution files that are given.
//
//   local_check <dump.csr> [--solutions <file.gprssol>]... [flags of tools/option_flags.hpp]
// Prints one line per mode:
//   <mode> status <s> hash <h> structure <silent|parts> crush points <n> <ok|parts>
//          subtractions <n>
// Exit code 1 when a part fails. Built with
//   c++ -std=c++17 -O2 -ffp-contract=off -I<tree> -I<tree>/include local_check.cpp
//       <build>/libgprs_host.a -o local_check
// (<tree> the gpu_presolve directory, <build> a build of build_host_local.sh).

#include "check/crush_check.hpp"
#include "check/solution_file.hpp"
#include "check/structure_check.hpp"
#include "tools/option_flags.hpp"

#include <gprs/io.hpp>
#include <gprs/presolve.hpp>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
  if (argc < 2) {
    std::fprintf(stderr, "usage: local_check <dump.csr> [--solutions <file>]... [flags]\n");
    return 2;
  }
  gprs::options_t options;
  std::vector<std::string> solutions;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--solutions") && i + 1 < argc) {
      solutions.push_back(argv[++i]);
      continue;
    }
    if (gprs_tools::take_switch(argc, argv, i, options) != 1) {
      std::fprintf(stderr, "local_check: no flag %s\n", argv[i]);
      return 2;
    }
  }
  gprs::model_t model;
  std::string error;
  if (!gprs::read_csr_dump(argv[1], model, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  gprs_check::point_set_t points;
  for (const std::string& path : solutions) {
    gprs_check::solution_set_t file;
    if (!gprs_check::read_solutions(path, file, error) || file.ncols != model.ncols) {
      std::fprintf(stderr, "local_check: %s is not usable (%s)\n", path.c_str(), error.c_str());
      return 2;
    }
    for (std::vector<double>& x : file.points) {
      points.add(model, std::move(x));
    }
  }
  bool bad = false;
  for (bool primal : {false, true}) {
    gprs::options_t o = options;
    o.primal_only     = primal;
    gprs::result_t r  = gprs::presolve(model, o);
    std::string part;
    if (gprs_check::carries_model(r.status)) {
      gprs_check::structure_report_t s = gprs_check::structure_check(model, r, o);
      if (!s.stack_error.empty()) { part += " stack"; }
      if (s.lost_integers) { part += " types"; }
      if (s.bound_failures) { part += " bounds"; }
      if (s.row_failures) { part += " rows"; }
      if (s.kept_failures) { part += " kept_rows"; }
      if (s.added_failures) { part += " added_rows"; }
      if (s.box_failures || s.integral_failures || s.snapshot_failures) { part += " columns"; }
      if (s.objective_failures) { part += " objective"; }
      if (s.postsolve_failures) { part += " postsolve"; }
    }
    std::string crush = "none";
    int32_t crushed   = 0;
    if (!points.empty()) {
      gprs_check::crush_report_t c = gprs_check::crush_check(model, r, primal, points);
      crushed                      = c.points;
      crush                        = "";
      if (!c.has_reduced) { crush += " status"; }
      if (c.failed_reduced) { crush += " reduced_point"; }
      if (c.failed_postsolved) { crush += " postsolved_point"; }
      if (c.failed_objective) { crush += " objective"; }
      if ((primal || c.exact) && c.failed_round_trip) { crush += " round_trip"; }
      if (crush.empty()) { crush = " ok"; }
    }
    bad = bad || !part.empty() || (crush != "none" && crush != " ok");
    std::printf("%s status %s hash %016llx structure%s crush points %d%s subtractions %zu\n",
                primal ? "primal" : "default",
                gprs::status_name(r.status),
                (unsigned long long)r.hash,
                part.empty() ? " silent" : part.c_str(),
                crushed,
                crush == "none" ? " none" : crush.c_str(),
                r.postsolve.row_additions.size());
  }
  return bad ? 1 : 0;
}
