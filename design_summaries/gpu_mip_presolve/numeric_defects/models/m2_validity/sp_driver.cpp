// sp_driver < models.txt > results.txt
// The engine on tiny models, for a judge in exact arithmetic (exact/sp_check.py). Input, per
// model:
//   M <id> <ncols> <nrows>
//   C <lower> <upper> <integer 0|1> <cost>          one per column
//   R <lower> <upper> <n> (<col> <value>) * n       one per row, columns increasing
//   Q <option set> <values of the reduced columns>  a reduced point to postsolve (second pass)
//   P <values of the columns>                       a point of the model to crush (second pass)
//   E
// Output, per model and option set:
//   RES <id> <option set> <status> fp <0|1> dual <n> sp <findings of simple probing>
//       pa <aliases of origin probing> pn <of them without a row> lim <0|1> da <doubleton aliases>
//   SC ...                                                      the structure check
//   RM <ncols> <nrows> <offset>, RC <original column> <lower> <upper> <integer> <cost>,
//   RR <lower> <upper> <n> (<reduced col> <value>) * n          the reduced model
//   AL <col> <rep> <row> <scale> <offset> <origin>              every alias record
//   PS <option set> <values of the original columns>            for every Q of that set
//   CR <option set> <values of the reduced columns>             for every P
//   END <id>
// Hex floats are read (strtod), and values are printed with %a so that nothing is rounded on
// the way.

#include "structure_check.hpp"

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

struct option_set_t {
  const char* name;
  options_t options;
};

std::vector<option_set_t> option_sets()
{
  std::vector<option_set_t> sets;
  options_t o;
  sets.push_back({"default", o});
  o.primal_only = true;
  sets.push_back({"primal", o});
  o = options_t();
  o.enabled.fill(false);
  o.enabled[rule::simple_probing] = true;
  sets.push_back({"sp", o});
  o                               = options_t();
  o.enabled[rule::simple_probing] = false;
  sets.push_back({"nosp", o});
  o = options_t();
  o.enabled.fill(false);
  o.enabled[rule::row_rules] = true;
  sets.push_back({"rows", o});
  o                            = options_t();
  o.enabled[rule::propagation] = false;
  o.enabled[rule::tightening]  = false;
  sets.push_back({"noprop", o});
  o = options_t();
  o.enabled.fill(false);
  o.enabled[rule::simple_probing] = true;
  o.enabled[rule::doubleton]      = true;
  o.primal_only                   = true;
  sets.push_back({"spdbl", o});
#ifndef SP_BASE
  o                 = options_t();
  o.probing_balance = 2.;
  sets.push_back({"bal2", o});
#endif
  return sets;
}

bool carries(status_t s)
{
  return s == status_t::reduced || s == status_t::unchanged || s == status_t::reduced_to_empty ||
         s == status_t::limit;
}

void put(double v) { std::printf(" %a", v); }

}  // namespace

int main(int argc, char** argv)
{
  std::vector<option_set_t> sets = option_sets();
  const char* only               = argc > 1 ? argv[1] : nullptr;
  std::string line;
  model_t m;
  long long id = 0;
  std::vector<std::pair<std::string, std::vector<double>>> reduced_points;
  std::vector<std::vector<double>> points;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string tag;
    in >> tag;
    if (tag == "M") {
      m = model_t();
      reduced_points.clear();
      points.clear();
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
        std::printf("BAD %lld\n", id);
        continue;
      }
      for (const option_set_t& set : sets) {
        if (only != nullptr && std::strcmp(only, set.name) != 0) { continue; }
        result_t r        = presolve(m, set.options);
        long long probing = 0, no_row = 0, doubleton = 0;
        if (carries(r.status)) {
          for (const alias_record_t& a : r.postsolve.aliases) {
            probing += a.origin == alias_origin_t::probing;
            no_row += a.origin == alias_origin_t::probing && a.row == -1;
            doubleton += a.origin == alias_origin_t::doubleton;
          }
        }
        std::printf("RES %lld %s %s fp %d dual %lld sp %lld pa %lld pn %lld da %lld\n",
                    id,
                    set.name,
                    status_name(r.status),
                    (int)r.fixed_point,
                    (long long)r.dual_findings,
                    (long long)r.stats[rule::simple_probing].findings,
                    probing,
                    no_row,
                    doubleton);
        if (!carries(r.status)) { continue; }
        const model_t& q = r.reduced;
        gprs_check::structure_report_t s =
          gprs_check::structure_check(m, r, set.options.primal_only);
        bool silent = s.composed && s.lost_integers == 0 && s.bound_failures == 0 &&
                      s.row_failures == 0 && s.kept_failures == 0 && s.added_failures == 0 &&
                      s.box_failures == 0 && s.integral_failures == 0 &&
                      s.snapshot_failures == 0 && s.objective_failures == 0 &&
                      s.postsolve_failures == 0;
        std::printf("SC %s %d stack '%s' bounds %lld rows %lld kept %lld added %lld box %lld "
                    "integral %lld snapshot %lld objective %lld postsolve %lld\n",
                    set.name,
                    (int)silent,
                    s.stack_error.c_str(),
                    (long long)s.bound_failures,
                    (long long)s.row_failures,
                    (long long)s.kept_failures,
                    (long long)s.added_failures,
                    (long long)s.box_failures,
                    (long long)s.integral_failures,
                    (long long)s.snapshot_failures,
                    (long long)s.objective_failures,
                    (long long)s.postsolve_failures);
        std::printf("RM %d %d %a\n", q.ncols, q.nrows, q.objective_offset);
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
        for (const alias_record_t& a : r.postsolve.aliases) {
          std::printf("AL %d %d %d", a.col, a.rep, a.row);
          put(a.scale);
          put(a.offset);
          std::printf(" %d\n", (int)a.origin);
        }
        for (const auto& p : reduced_points) {
          if (p.first != set.name || p.second.size() != (size_t)q.ncols) { continue; }
          std::vector<double> x;
          r.postsolve.postsolve(p.second, x);
          std::printf("PS %s", set.name);
          for (double v : x) {
            put(v);
          }
          std::printf("\n");
        }
        for (const std::vector<double>& p : points) {
          std::vector<double> x;
          r.postsolve.crush(p, x);
          std::printf("CR %s", set.name);
          for (double v : x) {
            put(v);
          }
          std::printf("\n");
        }
      }
      std::printf("END %lld\n", id);
    }
  }
  return 0;
}
