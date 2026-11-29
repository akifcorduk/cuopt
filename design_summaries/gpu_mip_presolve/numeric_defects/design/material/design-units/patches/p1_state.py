import re,sys,io
T='tree/gpu_presolve/'
def sub(path, old, new, count=1):
    s=open(T+path).read()
    assert s.count(old)>=1, (path, old[:60])
    assert count==0 or s.count(old)==count, (path, old[:60], s.count(old))
    s=s.replace(old,new)
    open(T+path,'w').write(s)

# ---- numerics.hpp: the prototype switches
sub('include/gprs/numerics.hpp', '''#include <cmath>
#include <cstdint>
#include <limits>
''', '''#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
''')
sub('include/gprs/numerics.hpp', '''struct tolerances_t {
  double feasibility = 1e-6;''', '''// Prototype of the units repair: one bit per change, read once from GPRS_NUM (0: the engine as
// it is). The design gives each an option of its own.
namespace num {
constexpr uint32_t row_rounding   = 1;    // singleton row: integer rounding in row units
constexpr uint32_t prop_rounding  = 2;    // propagation: integer rounding in row units
constexpr uint32_t prop_crossing  = 4;    // propagation: crossing verdict in row units
constexpr uint32_t row_mass       = 8;    // cancellation against the mass of the row
constexpr uint32_t side_off       = 16;   // the error of a side is carried and read
constexpr uint32_t transfer_units = 32;   // alias transfer: crossing in row units, cut maps
constexpr uint32_t owed           = 64;   // one tolerance budget per row
constexpr uint32_t band_growth    = 128;  // band of the implied-bound test over the growth
constexpr uint32_t par_units      = 256;  // parallel rows: shares in integer-column units
inline uint32_t from_env()
{
  static const uint32_t bits = [] {
    const char* text = std::getenv("GPRS_NUM");
    return text ? (uint32_t)std::strtoul(text, nullptr, 0) : 0u;
  }();
  return bits;
}
}  // namespace num

struct tolerances_t {
  uint32_t numeric = num::from_env();
  bool on(uint32_t bit) const { return (numeric & bit) != 0; }
  // Share of the feasibility tolerance that the error of a stored side may reach (num::side_off).
  double side_share = 0.1;
  double feasibility = 1e-6;''')

# ---- state.hpp: three arrays by row
sub('include/gprs/state.hpp', '''  std::vector<int32_t> row_singletons;
  activity_t min_act;''', '''  std::vector<int32_t> row_singletons;
  // Units repair. row_side_off: what the stored sides can be off the sides they stand for,
  // either way, in the units of the row (rounding of shifts, dropped rounding terms, images).
  // row_owed: the tolerance that has been taken for the row and the rows it stands for; a test
  // that takes more has feasibility - row_owed left, in the units of the row as it is.
  // row_mass: the largest |old| + |moved| of a sum that a substitution formed in the row.
  std::vector<double> row_side_off;
  std::vector<double> row_owed;
  std::vector<double> row_mass;
  // What a take on the row has left: the tolerance less what the row owes and is off by.
  double tolerance_left(int32_t row) const
  {
    double left = tol.feasibility - row_owed[row] - row_side_off[row];
    return left > 0. ? left : 0.;
  }
  activity_t min_act;''')
sub('include/gprs/state.hpp', '''  void shift_row_sides(int32_t row, double a, double b);''',
 '''  void shift_row_sides(int32_t row, double a, double b, double b_error = 0.);''')
sub('src/state_build.cpp', '''  row_version.assign(nrows, 0);
''', '''  row_version.assign(nrows, 0);
  row_side_off.assign(nrows, 0.);
  row_owed.assign(nrows, 0.);
  row_mass.assign(nrows, 0.);
''')

# ---- state_ops.cpp: the shift carries its rounding; scale_row rescales
sub('src/state_ops.cpp', '''inline double shifted_side(double side, double a, double b)
{
  dd_t product;
  product.hi = two_prod(a, b, product.lo);
  return dd_residual(side, product);
}
''', '''inline double shifted_side(double side, double a, double b)
{
  dd_t product;
  product.hi = two_prod(a, b, product.lo);
  return dd_residual(side, product);
}

// What shifted_side rounds away: the last addition of dd_residual and the difference before it.
inline double shifted_side_rounding(double side, double a, double b)
{
  dd_t product;
  product.hi = two_prod(a, b, product.lo);
  double error, last;
  double d    = two_sum(side, -product.hi, error);
  double tail = error - product.lo;
  two_sum(d, tail, last);
  return std::fabs(last) + rounding_unit * std::fabs(tail);
}
''')
sub('src/state_ops.cpp', '''void state_t::shift_row_sides(int32_t row, double a, double b)
{
  gprs_assert(row_alive[row]);
  gprs_assert(std::isfinite(a * b));
  bool ordered = row_lower[row] <= row_upper[row];
  if (row_lower[row] > -inf) {
''', '''void state_t::shift_row_sides(int32_t row, double a, double b, double b_error)
{
  gprs_assert(row_alive[row]);
  gprs_assert(std::isfinite(a * b));
  bool ordered = row_lower[row] <= row_upper[row];
  if (tol.on(num::side_off)) {
    double rounding = 0.;
    if (row_lower[row] > -inf) { rounding = shifted_side_rounding(row_lower[row], a, b); }
    if (row_upper[row] < inf) {
      rounding = std::fmax(rounding, shifted_side_rounding(row_upper[row], a, b));
    }
    row_side_off[row] += rounding + std::fabs(a) * b_error;
  }
  if (row_lower[row] > -inf) {
''')
sub('src/state_ops.cpp', '''  if (row_lower[row] > -inf) {
    row_lower[row] *= factor;
    gprs_assert(std::isfinite(row_lower[row]));
    ++side_changes;
  }
  if (row_upper[row] < inf) {
    row_upper[row] *= factor;
    gprs_assert(std::isfinite(row_upper[row]));
    ++side_changes;
  }
''', '''  if (tol.numeric != 0) {
    // The units of the row change: an error of a side and the mass of its sums scale with it,
    // and of the tolerance that is left the row keeps the part that is no larger in the units
    // of the rows it stands for.
    double rounding = 0.;
    for (double side : {row_lower[row], row_upper[row]}) {
      if (!std::isinf(side) && std::fma(side, factor, -(side * factor)) != 0.) {
        rounding = std::fmax(rounding, rounding_unit * std::fabs(side * factor));
      }
    }
    row_side_off[row] = row_side_off[row] * factor + rounding;
    row_mass[row] *= factor;
    if (factor < 1.) { row_owed[row] = tol.feasibility - (tol.feasibility - row_owed[row]) * factor; }
  }
  if (row_lower[row] > -inf) {
    row_lower[row] *= factor;
    gprs_assert(std::isfinite(row_lower[row]));
    ++side_changes;
  }
  if (row_upper[row] < inf) {
    row_upper[row] *= factor;
    gprs_assert(std::isfinite(row_upper[row]));
    ++side_changes;
  }
''')
print('ok')
