// Verifier (validity): today's order on tolerance crossings in the alias transfer and the parallel-row merge.
#include <gprs/presolve.hpp>
#include <cstdio>
#include <cmath>
#include <vector>
using namespace gprs;
static void add_row(model_t& m, std::vector<int32_t> cols, std::vector<double> vals, double lo, double up)
{
  for (size_t k = 0; k < cols.size(); ++k) { m.col_index.push_back(cols[k]); m.value.push_back(vals[k]); }
  m.row_start.push_back(m.col_index.size());
  m.row_lower.push_back(lo); m.row_upper.push_back(up); ++m.nrows;
}
static void add_col(model_t& m, double lo, double up, double c, uint8_t type)
{
  m.col_lower.push_back(lo); m.col_upper.push_back(up); m.cost.push_back(c); m.col_type.push_back(type); ++m.ncols;
}
static void report(const char* name, const model_t& m, const options_t& opt)
{
  result_t r = presolve(m, opt);
  std::printf("%s: status %s, reduced %d rows %d cols\n", name, status_name(r.status), r.reduced.nrows, r.reduced.ncols);
  if (r.status == status_t::infeasible || r.status == status_t::unbounded_or_infeasible) return;
  for (int corner = 0; corner < 2; ++corner) {
    std::vector<double> xr(r.reduced.ncols), x;
    for (int j = 0; j < r.reduced.ncols; ++j) {
      double b = corner ? r.reduced.col_upper[j] : r.reduced.col_lower[j];
      xr[j] = std::isfinite(b) ? b : 0.;
    }
    r.postsolve.postsolve(xr, x);
    point_check_t chk = check_point(m, x);
    std::printf("  reduced point at %s bounds: row violation %.3g bound violation %.3g |", corner ? "upper" : "lower", chk.row_violation, chk.bound_violation);
    for (int j = 0; j < m.ncols; ++j) std::printf(" x%d=%.10g", j, x[j]);
    std::printf("\n");
    if (r.reduced.ncols == 0) break;
  }
  for (int i = 0; i < r.reduced.nrows; ++i) std::printf("  reduced row %d sides [%.10g, %.10g]\n", i, r.reduced.row_lower[i], r.reduced.row_upper[i]);
  for (int j = 0; j < r.reduced.ncols; ++j) std::printf("  reduced col %d bounds [%.10g, %.10g]\n", j, r.reduced.col_lower[j], r.reduced.col_upper[j]);
}
static model_t alias_model(bool swap)
{
  model_t m; m.row_start.push_back(0);
  add_col(m, -1., 1., 0., 0);    // r
  add_col(m, 5e-3, 1., 0., 0);   // c1
  add_col(m, -1., 0., 0., 0);    // c2
  if (!swap) { add_row(m, {0, 1}, {1e4, -1.}, 0., 0.); add_row(m, {0, 2}, {1., -1.}, 0., 0.); }
  else       { add_row(m, {0, 2}, {1., -1.}, 0., 0.); add_row(m, {0, 1}, {1e4, -1.}, 0., 0.); }
  return m;
}
static model_t merge_model(bool swap)
{
  model_t m; m.row_start.push_back(0);
  add_col(m, 0., 10., 0., 0);
  add_col(m, 0., 10., 0., 0);
  if (!swap) { add_row(m, {0, 1}, {1., 1.}, -inf, 5.); add_row(m, {0, 1}, {1e6, 1e6}, 5e6 + 0.4, inf); }
  else       { add_row(m, {0, 1}, {1e6, 1e6}, 5e6 + 0.4, inf); add_row(m, {0, 1}, {1., 1.}, -inf, 5.); }
  return m;
}
int main_old()
{
  options_t all;
  options_t only_doubleton;
  only_doubleton.enabled.fill(false);
  only_doubleton.enabled[rule::doubleton] = true;
  options_t only_parallel;
  only_parallel.enabled.fill(false);
  only_parallel.enabled[rule::parallel_rows] = true;
  report("alias crossing, big row first, all rules", alias_model(false), all);
  report("alias crossing, big row second, all rules", alias_model(true), all);
  report("alias crossing, big row first, doubleton only", alias_model(false), only_doubleton);
  report("alias crossing, big row second, doubleton only", alias_model(true), only_doubleton);
  report("merge crossing, small row first, all rules", merge_model(false), all);
  report("merge crossing, big row first, all rules", merge_model(true), all);
  report("merge crossing, small row first, parallel rows only", merge_model(false), only_parallel);
  report("merge crossing, big row first, parallel rows only", merge_model(true), only_parallel);
  return 0;
}
int main()
{
  options_t all;
  {  // integer column, one singleton row with a large coefficient: exact answer x >= 3
    model_t m; m.row_start.push_back(0);
    add_col(m, 0., 10., 1., 1);
    add_row(m, {0}, {1e4}, 20000.004, inf);
    report("integer singleton row 1e4 x >= 20000.004", m, all);
  }
  {  // the same through a second column so that the row is not a singleton row at the start
    model_t m; m.row_start.push_back(0);
    add_col(m, 0., 10., 1., 1);
    add_col(m, 0., 1., 0., 1);
    add_row(m, {0, 1}, {1e4, 1.}, 20000.004, inf);
    add_row(m, {1}, {1.}, -inf, 0.);
    report("integer row 1e4 x + y >= 20000.004, y <= 0", m, all);
  }
  {  // two forcing columns chain for K3: only for status
    model_t m; m.row_start.push_back(0);
    add_col(m, 0., 10., 1., 1);
    add_row(m, {0}, {1.}, 2.0000004, inf);
    report("integer singleton row x >= 2.0000004", m, all);
  }
  return 0;
}
