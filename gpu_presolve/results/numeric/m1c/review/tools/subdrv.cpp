/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The driver of the review of step M1c (the attack on the side shift of a subtraction).
// It is no tool of the implementation: it reads models, runs the presolve in named option sets
// and prints, with every double as a hex float, the status, the subtractions (the records of
// the parallel rows) and the rows and columns of the reduced model with the row and column of
// the model that each comes from. scripts of results/numeric/m1c/review/tools recompute the
// kept sides in rationals from that.
//
//   subdrv <name>=<word>,<word>,... [<name>=...] < models > results
// Words of an option set (the defaults where none is given; "default" is a word without
// effect):
//   only:<family>[+<family>]   those families alone      off:<family>[+<family>]
//   factor | exact             options_t::subtraction_shift (not with -DSUBDRV_BASE)
//   rounds:<n>  cascade:<n>    max_rounds, max_cascade_passes
//   budget0:<family>[+...]     a work budget of 0 for those families
//   rebuild0                   rebuild_dead_fraction = rebuild_fixed_fraction = 0
//   norebuild                  both infinite: no rebuild between the phases
//   primal                     primal_only
// Input per model: M <id> <ncols> <nrows>, C <lower> <upper> <integer> <cost> per column,
// R <lower> <upper> <n> (<col> <value>) * n per row, E.
// Output per model and set:
//   RES <id> <set> <status> adds <n> shifted <n> differ <n> rounds <n> rebuilds <n>
//   A <row> <equation row> <factor>           one per subtraction
//   RC <origin> <lower> <upper> <integer> <cost>
//   RR <origin> <lower> <upper> <n> (<origin of the column> <value>) * n
//   END <id> <set>
// Built by build_subdrv.sh against a library of build_host_local.sh.

#include <gprs/presolve.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace gprs;

namespace {

struct set_t {
  std::string name;
  options_t options;
};

int32_t family(const std::string& name)
{
  for (int32_t k = 0; k < rule::count; ++k) {
    if (name == rule_name(k)) { return k; }
  }
  std::fprintf(stderr, "subdrv: no family %s\n", name.c_str());
  std::exit(2);
}

std::vector<int32_t> families(const std::string& list)
{
  std::vector<int32_t> out;
  std::stringstream in(list);
  std::string name;
  while (std::getline(in, name, '+')) {
    out.push_back(family(name));
  }
  return out;
}

set_t parse_set(const std::string& spec)
{
  set_t s;
  size_t eq = spec.find('=');
  s.name    = spec.substr(0, eq);
  std::stringstream in(eq == std::string::npos ? "" : spec.substr(eq + 1));
  std::string word;
  while (std::getline(in, word, ',')) {
    if (word.empty() || word == "default") { continue; }
    if (word.rfind("only:", 0) == 0) {
      s.options.enabled.fill(false);
      for (int32_t k : families(word.substr(5))) {
        s.options.enabled[k] = true;
      }
    } else if (word.rfind("off:", 0) == 0) {
      for (int32_t k : families(word.substr(4))) {
        s.options.enabled[k] = false;
      }
    } else if (word.rfind("rounds:", 0) == 0) {
      s.options.max_rounds = std::atoi(word.c_str() + 7);
    } else if (word.rfind("cascade:", 0) == 0) {
      s.options.max_cascade_passes = std::atoi(word.c_str() + 8);
    } else if (word.rfind("budget0:", 0) == 0) {
      for (int32_t k : families(word.substr(8))) {
        s.options.budget[k] = budget_t{0., 0., 0};
      }
    } else if (word == "rebuild0") {
      s.options.rebuild_dead_fraction  = 0.;
      s.options.rebuild_fixed_fraction = 0.;
    } else if (word == "norebuild") {
      s.options.rebuild_dead_fraction  = inf;
      s.options.rebuild_fixed_fraction = inf;
    } else if (word == "primal") {
      s.options.primal_only = true;
#ifndef SUBDRV_BASE
    } else if (word == "factor") {
      s.options.subtraction_shift = subtraction_shift_t::factor;
    } else if (word == "exact") {
      s.options.subtraction_shift = subtraction_shift_t::exact;
#endif
    } else {
      std::fprintf(stderr, "subdrv: no word %s\n", word.c_str());
      std::exit(2);
    }
  }
  return s;
}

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

}  // namespace

int main(int argc, char** argv)
{
  std::vector<set_t> sets;
  for (int i = 1; i < argc; ++i) {
    sets.push_back(parse_set(argv[i]));
  }
  if (sets.empty()) {
    std::fprintf(stderr, "usage: subdrv <name>=<word>,... < models\n");
    return 2;
  }
  model_t m;
  std::string id, line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string tag;
    in >> tag;
    if (tag == "M") {
      m = model_t();
      in >> id >> m.ncols >> m.nrows;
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
    } else if (tag == "E") {
      if (!well_formed(m)) {
        std::printf("BAD %s\n", id.c_str());
        continue;
      }
      for (const set_t& s : sets) {
        result_t r        = presolve(m, s.options);
        long long shifted = -1, differ = -1;
#ifndef SUBDRV_BASE
        shifted = r.subtractions.shifted;
        differ  = r.subtractions.differ;
#endif
        std::printf("RES %s %s %s adds %zu shifted %lld differ %lld rounds %d rebuilds %d\n",
                    id.c_str(),
                    s.name.c_str(),
                    status_name(r.status),
                    r.postsolve.row_additions.size(),
                    shifted,
                    differ,
                    r.rounds,
                    r.rebuilds);
        for (const row_addition_record_t& a : r.postsolve.row_additions) {
          std::printf("A %d %d", a.row, a.equation_row);
          put(a.factor);
          std::printf("\n");
        }
        bool carries = r.status == status_t::reduced || r.status == status_t::unchanged ||
                       r.status == status_t::reduced_to_empty;
        if (carries) {
          const model_t& q = r.reduced;
          for (int32_t j = 0; j < q.ncols; ++j) {
            std::printf("RC %d", r.postsolve.col_origin[j]);
            put(q.col_lower[j]);
            put(q.col_upper[j]);
            std::printf(" %d", (int)q.col_type[j]);
            put(q.cost[j]);
            std::printf("\n");
          }
          for (int32_t i = 0; i < q.nrows; ++i) {
            std::printf("RR %d", r.postsolve.row_origin[i]);
            put(q.row_lower[i]);
            put(q.row_upper[i]);
            std::printf(" %lld", (long long)(q.row_start[i + 1] - q.row_start[i]));
            for (int64_t e = q.row_start[i]; e < q.row_start[i + 1]; ++e) {
              std::printf(" %d", r.postsolve.col_origin[q.col_index[e]]);
              put(q.value[e]);
            }
            std::printf("\n");
          }
        }
        std::printf("END %s %s\n", id.c_str(), s.name.c_str());
      }
    }
  }
  return 0;
}
