T='tree/gpu_presolve/'
def sub(path, old, new, count=1):
    s=open(T+path).read()
    assert s.count(old)>=1, (path, old[:70])
    assert count==0 or s.count(old)==count, (path, old[:70], s.count(old))
    s=s.replace(old,new)
    open(T+path,'w').write(s)

P='src/rules_tightening.cpp'
sub(P, '''bool integral_factor(
  const context_t& c, int32_t row, double& scale, int64_t& divisor, bool& rounding)
{''', '''bool integral_factor(
  const context_t& c, int32_t row, double& scale, int64_t& divisor, bool& rounding, double& drift)
{''')
sub(P, '''  rounding     = false;
  double drift = 0.;''', '''  rounding     = false;
  drift        = 0.;''')
sub(P, '''struct rounded_side_t {
  double value = 0.;''', '''struct rounded_side_t {
  // Units repair: what the first rounding gave away of the scaled side.
  double taken = 0.;
  double value = 0.;''')
sub(P, '''  double integral = is_lower ? std::ceil(scaled - feas) : std::floor(scaled + feas);
  r.exact         = std::fabs(integral) <= max_exact_side;''', '''  double integral = is_lower ? std::ceil(scaled - feas) : std::floor(scaled + feas);
  r.taken         = std::fmax(0., is_lower ? scaled - integral : integral - scaled);
  r.exact         = std::fabs(integral) <= max_exact_side;''')
sub(P, '''  c.budget.spend(2 * (int64_t)st.csr.used[row]);
  if (!integral_factor(c, row, scale, divisor, rounding)) { return rule_outcome_t::ok; }
''', '''  c.budget.spend(2 * (int64_t)st.csr.used[row]);
  double drift;
  if (!integral_factor(c, row, scale, divisor, rounding, drift)) { return rule_outcome_t::ok; }
  // The rounding of the sides and the drift of the coefficients share what the row has left
  // of its tolerance.
  double feas = c.tol.feasibility;
  if (c.tol.on(num::owed)) {
    feas = std::fmin(feas, st.tolerance_left(row)) - drift;
    if (!(feas >= 0.)) { return rule_outcome_t::ok; }
  }
''')
sub(P, '''    low = round_side(st.row_lower[row], scan.fixed_terms, scale, divisor, true, c.tol.feasibility);''',
 '''    low = round_side(st.row_lower[row], scan.fixed_terms, scale, divisor, true, feas);''')
sub(P, '''    up = round_side(st.row_upper[row], scan.fixed_terms, scale, divisor, false, c.tol.feasibility);''',
 '''    up = round_side(st.row_upper[row], scan.fixed_terms, scale, divisor, false, feas);''')
sub(P, '''  if (!round_sides) { return rule_outcome_t::ok; }

  // Without fixed terms the sides become the integers.''', '''  if (c.tol.on(num::owed) && (drift > 0. || (round_sides && (low.taken > 0. || up.taken > 0.)))) {
    double taken = drift + (round_sides ? std::fmax(low.taken, up.taken) : 0.);
    st.row_owed[row] += taken / (double)divisor;
  }
  if (!round_sides) { return rule_outcome_t::ok; }

  // Without fixed terms the sides become the integers.''')

P='src/rules_parallel_rows.cpp'
# the family's carried data is the state's when the budget is shared
sub(P, '''        carried_t after;
        merge_t step = merge(st,
                             ps,
                             tol,
                             kept,
                             removed,
                             drift,
                             w.carried[removed.row],
                             w.carried[kept.row],
                             limit,
                             opt.parallel_unequal_sides,
                             after);''', '''        carried_t after;
        merge_t step = merge(st,
                             ps,
                             tol,
                             kept,
                             removed,
                             drift,
                             carried_of(removed.row),
                             carried_of(kept.row),
                             limit,
                             opt.parallel_unequal_sides,
                             after);''')
sub(P, '''        carried_t& stays = w.carried[kept.row];
        stays.owed       = std::fmax(stays.owed, after.owed);
        stays.side_off   = std::fmax(stays.side_off, after.side_off);''', '''        carried_t stays = carried_of(kept.row);
        stays.owed      = std::fmax(stays.owed, after.owed);
        stays.side_off  = std::fmax(stays.side_off, after.side_off);
        set_carried(kept.row, stays);''')
sub(P, '''                                    w.carried[target.row],
                                    limit,
                                    used);''', '''                                    carried_of(target.row),
                                    limit,
                                    used);''')
sub(P, '''      carried_t& of_target   = w.carried[target.row];
      carried_t& of_equation = w.carried[equation.row];
      of_equation.owed       = std::fmax(of_equation.owed, of_target.owed + used);
      of_target.owed         = std::fmax(of_target.owed + used, limit.owed);
      of_target.side_off += used;''', '''      carried_t of_target   = carried_of(target.row);
      carried_t of_equation = carried_of(equation.row);
      of_equation.owed      = std::fmax(of_equation.owed, of_target.owed + used);
      of_target.owed        = std::fmax(of_target.owed + used, limit.owed);
      of_target.side_off += used;
      set_carried(target.row, of_target);
      set_carried(equation.row, of_equation);''')
sub(P, '''  const list_mask_t own_list       = list_bit(row_list::parallel_rows);
  const list_mask_t singleton_list = list_bit(row_list::singletons);
  rule_result_t result;
''', '''  const list_mask_t own_list       = list_bit(row_list::parallel_rows);
  const list_mask_t singleton_list = list_bit(row_list::singletons);
  rule_result_t result;
  // Units repair: what a row carries is the state's, which every family reads and writes.
  const bool shared = tol.on(num::owed);
  auto carried_of   = [&](int32_t row) {
    return shared ? carried_t{st.row_owed[row], st.row_side_off[row]} : w.carried[row];
  };
  auto set_carried = [&](int32_t row, const carried_t& value) {
    if (shared) {
      st.row_owed[row]     = value.owed;
      st.row_side_off[row] = value.side_off;
    } else {
      w.carried[row] = value;
    }
  };
''')
# merge: the side share in the units of the integer columns of the kept row
sub(P, '''    after.side_off  = (behind.side_off + drift) / scale + rounding;
    if (!(after.side_off <= limit.side_off)) {''', '''    after.side_off  = (behind.side_off + drift) / scale + rounding;
    double unit     = 1.;
    if (tol.on(num::par_units) && after.side_off > 0.) {
      // A column of the kept row reads the side divided by its coefficient, and an integer
      // one is rounded there.
      for (int64_t e = st.csr.begin(kept.row); e < st.csr.end(kept.row); ++e) {
        if (!st.csr.live(e)) { continue; }
        int32_t col = st.csr.index[e];
        if (st.is_live(col) && st.is_integer(col)) {
          unit = std::fmin(unit, std::fabs(st.csr.value[e]));
        }
      }
    }
    if (!(after.side_off <= limit.side_off * unit)) {''')
# subtraction: the drift in the units of the columns that read the target afterwards
sub(P, '''    if (!(drift <= drift_limit)) { return subtraction_t::left_to_the_bounds; }
    if (!(behind.owed + drift <= limit.owed) ||''', '''    double unit = 1.;
    if (tol.on(num::par_units)) {
      unit = std::fmin(unit, target.single_min);
      if (equation.singles == 1) { unit = std::fmin(unit, std::fabs(value)); }
    }
    if (!(drift <= drift_limit * unit)) { return subtraction_t::left_to_the_bounds; }
    if (!(behind.owed + drift <= limit.owed) ||''')
print('ok')
