T='tree/gpu_presolve/'
def sub(path, old, new, count=1):
    s=open(T+path).read()
    assert s.count(old)>=1, (path, old[:70])
    assert count==0 or s.count(old)==count, (path, old[:70], s.count(old))
    s=s.replace(old,new)
    open(T+path,'w').write(s)

# ---- implied.hpp: the error of a candidate holds the error of the side
sub('src/implied.hpp', '''  k.error = activity_error(updates, act.max_term[row]);
  if (k.error > tol.activity_error_share * tol.feasibility * std::fabs(k.a)) {
    guarded = true;
    return false;
  }
  k.bound = dd_residual(k.side, k.rest) / k.a;
  return std::isfinite(k.bound);''', '''  k.error = activity_error(updates, act.max_term[row]);
  if (k.error > tol.activity_error_share * tol.feasibility * std::fabs(k.a)) {
    guarded = true;
    return false;
  }
  // The side is off by a known amount: no candidate for a coefficient that is small against
  // it, and no fresh sum helps (guarded stays).
  double side_off = st.row_side_off[row];
  if (side_off != 0.) {
    k.error += side_off;
    if (k.error > tol.activity_error_share * tol.feasibility * std::fabs(k.a)) { return false; }
  }
  k.bound = dd_residual(k.side, k.rest) / k.a;
  return std::isfinite(k.bound);''')
sub('src/implied.hpp', '''  rest.error = activity_error(updates, act.max_term[row]);
  return true;''', '''  rest.error = activity_error(updates, act.max_term[row]) + st.row_side_off[row];
  return true;''')

# ---- rules_rows.cpp
sub('src/rules_rows.cpp', '''  double value = dd_value(constant);
  if (value > st.row_upper[row] + c.tol.feasibility ||
      value < st.row_lower[row] - c.tol.feasibility) {
    return rule_outcome_t::infeasible;
  }''', '''  double value = dd_value(constant);
  double allowed = c.tol.feasibility + st.row_side_off[row];
  if (value > st.row_upper[row] + allowed || value < st.row_lower[row] - allowed) {
    return rule_outcome_t::infeasible;
  }''')
sub('src/rules_rows.cpp', '''  if (st.is_integer(col)) {
    if (std::isfinite(lower)) { lower -= bound_rounding_units * rounding_unit * std::fabs(lower); }
    if (std::isfinite(upper)) { upper += bound_rounding_units * rounding_unit * std::fabs(upper); }
  }''', '''  if (st.is_integer(col)) {
    if (std::isfinite(lower)) { lower -= bound_rounding_units * rounding_unit * std::fabs(lower); }
    if (std::isfinite(upper)) { upper += bound_rounding_units * rounding_unit * std::fabs(upper); }
  }
  double side_off = st.row_side_off[row];
  if (side_off != 0.) {
    // A coefficient that is small against what the side is off by gives no integer bound: the
    // row stays. A continuous bound is moved outward by it.
    if (st.is_integer(col)) {
      if (side_off > c.tol.activity_error_share * c.tol.feasibility * std::fabs(a)) {
        c.result.limited = true;
        return rule_outcome_t::ok;
      }
    }
    lower -= side_off / std::fabs(a);
    upper += side_off / std::fabs(a);
  }
  if (st.is_integer(col) && c.tol.on(num::row_rounding)) {
    // The row leaves: the rounding takes its tolerance in the units of the row, and of the
    // tolerance only what the row has left.
    double left  = c.tol.on(num::owed) ? st.tolerance_left(row) : c.tol.feasibility;
    double slack = left / std::fmax(1., std::fabs(a));
    if (std::isfinite(lower)) { lower = std::ceil(lower - slack); }
    if (std::isfinite(upper)) { upper = std::floor(upper + slack); }
  }''')
# forcing: what the row owes comes on top of a gap that is taken
sub('src/rules_rows.cpp', '''  c.budget.spend(st.csr.used[row]);
  if (!forcing(c.tol, entries, gap, error, at_minimum)) { return false; }
''', '''  c.budget.spend(st.csr.used[row]);
  if (!forcing(c.tol, entries, gap, error, at_minimum)) { return false; }
  if (c.tol.on(num::owed) && st.row_owed[row] != 0.) {
    // An activity beyond the side is a take on top of what the row owes.
    double taken = at_minimum ? -gap : gap;
    if (taken > 0. && !(taken + error <= st.tolerance_left(row))) { return false; }
  }
''')
sub('src/rules_rows.cpp', '''  double min_error = st.min_activity_error(row);
  double max_error = st.max_activity_error(row);''', '''  double side_off  = st.row_side_off[row];
  double min_error = st.min_activity_error(row) + side_off;
  double max_error = st.max_activity_error(row) + side_off;
  // What a deletion within the tolerance may still take of the row.
  double take = c.tol.on(num::owed) ? std::fmax(0., feas - st.row_owed[row]) : feas;''')
sub('src/rules_rows.cpp', '''  bool upper_redundant =
    upper == inf || (max_finite && dd_residual(upper, max_sum) >= max_error - feas);
  bool lower_redundant =
    lower == -inf || (min_finite && dd_residual(lower, min_sum) <= feas - min_error);''', '''  bool upper_redundant =
    upper == inf || (max_finite && dd_residual(upper, max_sum) >= max_error - take);
  bool lower_redundant =
    lower == -inf || (min_finite && dd_residual(lower, min_sum) <= take - min_error);''')
print('ok')
