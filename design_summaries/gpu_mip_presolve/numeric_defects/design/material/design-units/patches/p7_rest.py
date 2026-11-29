T='tree/gpu_presolve/'
def sub(path, old, new, count=1):
    s=open(T+path).read()
    assert s.count(old)>=1, (path, old[:70])
    assert count==0 or s.count(old)==count, (path, old[:70], s.count(old))
    s=s.replace(old,new)
    open(T+path,'w').write(s)

# ---- simple probing: a gap that is taken comes on top of what the row owes
sub('src/rules_simple_probing.cpp', '''  if (!forcing(c.tol, at_min, g.low, g.low_error, true) ||
      !forcing(c.tol, at_max, -g.high, g.high_error, false)) {
    return probe_t::no;
  }''', '''  if (!forcing(c.tol, at_min, g.low, g.low_error, true) ||
      !forcing(c.tol, at_max, -g.high, g.high_error, false)) {
    return probe_t::no;
  }
  if (c.tol.on(num::owed)) {
    // An activity that does not reach the side is a take, on top of what the row owes.
    double left = st.tolerance_left(row);
    double low  = std::fmax(-g.low, 0.), high = std::fmax(-g.high, 0.);
    if ((low > 0. && low + g.low_error > left) || (high > 0. && high + g.high_error > left)) {
      return probe_t::no;
    }
  }''')

# ---- start step: a closed crossing is owed
sub('src/presolve.cpp', '''    if (lower - upper > feasibility) { return false; }
    st.set_row_lower(i, upper);''', '''    if (lower - upper > feasibility) { return false; }
    if (st.tol.on(num::owed)) { st.row_owed[i] = lower - upper; }
    st.set_row_lower(i, upper);''')

# ---- singleton columns: the band over the growth factor of the column
sub('src/rules_singleton_cols.cpp', '''  const state_t& st = c.st;
  double lower = st.col_lower[s.col], upper = st.col_upper[s.col];
  candidate_t k;
  c.upper_end = true;
  if (upper < inf) {
    if (!range_end(c, row, s.slot, side, s.a > 0, k)) { return false; }
    if (!(k.bound + candidate_slack(k) <= upper + implied_tolerance(c.tol, upper))) {
      return false;
    }
  }
  c.upper_end = false;
  if (lower > -inf) {
    if (!range_end(c, row, s.slot, side, s.a < 0, k)) { return false; }
    if (!(k.bound - candidate_slack(k) >= lower - implied_tolerance(c.tol, lower))) {
      return false;
    }
  }
  return true;''', '''  const state_t& st = c.st;
  double lower = st.col_lower[s.col], upper = st.col_upper[s.col];
  candidate_t k;
  // A column restored after this one multiplies what it passes its bound by with the growth
  // factor that earlier substitutions gave it: the band is taken in the units of that column.
  double shrink = c.tol.on(num::band_growth) ? std::fmax(1., c.w.growth[s.col]) : 1.;
  c.upper_end   = true;
  if (upper < inf) {
    if (!range_end(c, row, s.slot, side, s.a > 0, k)) { return false; }
    if (!(k.bound + candidate_slack(k) <= upper + implied_tolerance(c.tol, upper) / shrink)) {
      if (shrink > 1. && k.bound + candidate_slack(k) <= upper + implied_tolerance(c.tol, upper)) {
        c.result.limited = true;
      }
      return false;
    }
  }
  c.upper_end = false;
  if (lower > -inf) {
    if (!range_end(c, row, s.slot, side, s.a < 0, k)) { return false; }
    if (!(k.bound - candidate_slack(k) >= lower - implied_tolerance(c.tol, lower) / shrink)) {
      if (shrink > 1. && k.bound - candidate_slack(k) >= lower - implied_tolerance(c.tol, lower)) {
        c.result.limited = true;
      }
      return false;
    }
  }
  return true;''')
print('ok')
