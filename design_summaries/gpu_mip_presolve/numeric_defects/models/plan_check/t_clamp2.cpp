// Verifier (code side): the singleton row's crossing clamp in the units of the row
// (rules_rows.cpp:107-115) reads the bound that an earlier row of the same call wrote.
#include <gprs/presolve.hpp>
#include <cmath>
#include <cstdio>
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
static void report(const char* name, const model_t& m)
{
  options_t opt;
  result_t r = presolve(m, opt);
  std::printf("%s: status %s, reduced %d rows %d cols\n", name, status_name(r.status), r.reduced.nrows, r.reduced.ncols);
  if (r.status == status_t::infeasible || r.status == status_t::unbounded_or_infeasible) return;
  std::vector<double> xr(r.reduced.ncols), x;
  for (int j = 0; j < r.reduced.ncols; ++j) xr[j] = std::isfinite(r.reduced.col_lower[j]) ? r.reduced.col_lower[j] : 0.;
  r.postsolve.postsolve(xr, x);
  double worst = 0;
  for (int i = 0; i < m.nrows; ++i) {
    double act = 0;
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) act += m.value[e] * x[m.col_index[e]];
    double v = std::fmax(m.row_lower[i] - act, act - m.row_upper[i]);
    if (v > worst) worst = v;
  }
  for (int j = 0; j < m.ncols; ++j) std::printf("  x[%d] = %.10g\n", j, x[j]);
  std::printf("  worst row violation %.3g (feasibility tolerance %.3g)\n", worst, opt.tol.feasibility);
}
int main()
{
  {  // x <= 5 from a row with coefficient 1e-3; x >= 5.0005 from a row with coefficient 1e-3:
     // the second row is violated by 5e-7 in its own units at x = 5.
    model_t m; m.row_start.push_back(0);
    add_col(m, -10., 10., 0., 0);
    add_row(m, {0}, {1e-3}, -inf, 5e-3);
    add_row(m, {0}, {1e-3}, 5.0005e-3, inf);
    report("small coefficients, upper row first", m);
  }
  {
    model_t m; m.row_start.push_back(0);
    add_col(m, -10., 10., 0., 0);
    add_row(m, {0}, {1e-3}, 5.0005e-3, inf);
    add_row(m, {0}, {1e-3}, -inf, 5e-3);
    report("small coefficients, lower row first", m);
  }
  {  // the same with an integer column: x <= 5.4 and x >= 5.6 in column units, 2e-7 apart in row units
    model_t m; m.row_start.push_back(0);
    add_col(m, -10., 10., 0., 0);
    add_row(m, {0}, {1e-6}, -inf, 5.4e-6);
    add_row(m, {0}, {1e-6}, 5.6e-6, inf);
    report("coefficient 1e-6, continuous, bounds 0.2 apart in column units", m);
  }
  {  // two forcing rows that want the integer column x at 0 and at 1; the second holds x with 1e-7
    model_t m; m.row_start.push_back(0);
    add_col(m, 0., 1., 0., 1);  // x
    add_col(m, 0., 1., 0., 1);  // y
    add_col(m, 0., 1., 0., 1);  // z
    add_row(m, {0, 1}, {1., 1.}, -inf, 0.);         // x + y <= 0: forcing, x = 0, y = 0
    add_row(m, {0, 2}, {-1e-7, 1.}, -inf, -1e-7);   // -1e-7 x + z <= -1e-7: forcing, x = 1, z = 0
    report("two forcing rows, coefficient 1e-7 in the second", m);
  }
  return 0;
}
