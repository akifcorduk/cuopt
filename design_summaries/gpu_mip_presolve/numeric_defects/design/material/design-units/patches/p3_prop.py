T='tree/gpu_presolve/'
def sub(path, old, new, count=1):
    s=open(T+path).read()
    assert s.count(old)>=1, (path, old[:70])
    assert count==0 or s.count(old)==count, (path, old[:70], s.count(old))
    s=s.replace(old,new)
    open(T+path,'w').write(s)

sub('src/rules_propagation.cpp', '''  double rounding       = st.is_integer(col) ? bound_rounding(bound) : 0.;
  bound_change_t change = is_upper ? tighten_upper(st, c.ps, col, bound + rounding)
                                   : tighten_lower(st, c.ps, col, bound - rounding);''', '''  double rounding = st.is_integer(col) ? bound_rounding(bound) : 0.;
  double value    = is_upper ? bound + rounding : bound - rounding;
  double a_size   = std::fabs(k.a);
  if (c.tol.on(num::prop_crossing)) {
    // A candidate beyond the opposite bound: the row is the judge, in its own units. Within
    // its tolerance the column goes to that bound; the row rules report a row that is beyond.
    double opposite = is_upper ? st.col_lower[col] : st.col_upper[col];
    double crossing = is_upper ? opposite - value : value - opposite;
    if (crossing > 0.) {
      if (a_size * crossing > c.tol.feasibility + k.error) { return rule_outcome_t::infeasible; }
      value = opposite;
    }
  }
  if (st.is_integer(col) && c.tol.on(num::prop_rounding)) {
    double slack = c.tol.feasibility / std::fmax(1., a_size);
    value        = is_upper ? std::floor(value + slack) : std::ceil(value - slack);
  }
  bound_change_t change =
    is_upper ? tighten_upper(st, c.ps, col, value) : tighten_lower(st, c.ps, col, value);''')
print('ok')
