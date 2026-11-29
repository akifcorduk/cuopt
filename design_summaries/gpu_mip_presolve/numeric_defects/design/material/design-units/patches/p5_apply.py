T='tree/gpu_presolve/'
def sub(path, old, new, count=1):
    s=open(T+path).read()
    assert s.count(old)>=1, (path, old[:70])
    assert count==0 or s.count(old)==count, (path, old[:70], s.count(old))
    s=s.replace(old,new)
    open(T+path,'w').write(s)

P='src/alias_apply.hpp'
# batch scratch
sub(P, '''  std::vector<int64_t> root_slot;

  // Before the first edge of a call.''', '''  std::vector<int64_t> root_slot;

  // Units repair, the dry pass of apply_aliases. By map: the map is not applied. By row: the
  // index of its scratch entry, -1 without one; the maps of the batch that name the row.
  std::vector<uint8_t> refused;
  std::vector<int32_t> scratch_of;
  std::vector<int32_t> maps_of_row;
  struct scratch_t {
    int32_t row;
    // Over the whole batch: what the accepted maps add to row_side_off, and the mass.
    double off;
    double mass;
    // Per root: 0 not read, 1 the row has an entry of the root with the value sum, 2 it has none.
    uint8_t state;
    double sum;
  };
  std::vector<scratch_t> scratch;
  struct undo_t {
    int32_t index;
    scratch_t before;
  };
  std::vector<undo_t> undo;
  int64_t refusals = 0;

  // Before the first edge of a call.''')
sub(P, '''    if (root_slot.size() != (size_t)st.nrows) {
      root_slot.assign(st.nrows, -1);
      open_edges.assign(st.nrows, 0);
    }''', '''    if (root_slot.size() != (size_t)st.nrows) {
      root_slot.assign(st.nrows, -1);
      open_edges.assign(st.nrows, 0);
      scratch_of.assign(st.nrows, -1);
      maps_of_row.assign(st.nrows, 0);
    }''')

# transferred bounds as a function
sub(P, '''  int32_t root = map.root;
  gprs_assert(st.col_status[root] != col_status_t::removed);
  double lower = (st.col_lower[map.col] - map.offset) / map.scale;
  double upper = (st.col_upper[map.col] - map.offset) / map.scale;
  if (map.scale < 0) { std::swap(lower, upper); }
  if (st.is_integer(root)) {
    // An integer root is rounded here with the tolerance in the units of the column: a value of
    // the root that the rounding of tighten_lower / tighten_upper would let through moves the
    // column by |scale| times the distance to its bound.
    double slack = tol.feasibility / std::fmax(1., std::fabs(map.scale));
    double error = transfer_error_units * rounding_unit;
    if (std::isfinite(lower)) { lower = std::ceil(lower - slack - error * std::fabs(lower)); }
    if (std::isfinite(upper)) { upper = std::floor(upper + slack + error * std::fabs(upper)); }
  }
  if (lower > -inf) {''', '''  int32_t root = map.root;
  gprs_assert(st.col_status[root] != col_status_t::removed);
  double lower, upper;
  transferred(st, tol, map, lower, upper);
  if (lower > -inf) {''')
sub(P, '''// The bounds of map.col as explicit bounds of the root, which is live or was fixed by an earlier
// map of the batch.
inline rule_outcome_t transfer_bounds(''', '''// The bounds of map.col in the units of the root, rounded for an integer root.
inline void transferred(
  const state_t& st, const tolerances_t& tol, const alias_map_t& map, double& lower, double& upper)
{
  int32_t root = map.root;
  lower        = (st.col_lower[map.col] - map.offset) / map.scale;
  upper        = (st.col_upper[map.col] - map.offset) / map.scale;
  if (map.scale < 0) { std::swap(lower, upper); }
  if (st.is_integer(root)) {
    // An integer root is rounded here with the tolerance in the units of the column: a value of
    // the root that the rounding of tighten_lower / tighten_upper would let through moves the
    // column by |scale| times the distance to its bound.
    double slack = tol.feasibility / std::fmax(1., std::fabs(map.scale));
    double error = transfer_error_units * rounding_unit;
    if (std::isfinite(lower)) { lower = std::ceil(lower - slack - error * std::fabs(lower)); }
    if (std::isfinite(upper)) { upper = std::floor(upper + slack + error * std::fabs(upper)); }
  }
}

// The bounds of map.col as explicit bounds of the root, which is live or was fixed by an earlier
// map of the batch.
inline rule_outcome_t transfer_bounds(''')

# substitute: shift with the offset error, cancellation against the mass of the row
sub(P, '''    if (map.offset != 0.) { st.shift_row_sides(row, a, map.offset); }
    int64_t at = root_slot[row];''', '''    if (map.offset != 0.) { st.shift_row_sides(row, a, map.offset, map.offset_error); }
    int64_t at = root_slot[row];''')
sub(P, '''    double old = st.csr.value[at];
    double sum = old + moved;
    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) {
      st.delete_entry(at);
      root_slot[row] = -1;
    } else {''', '''    double old  = st.csr.value[at];
    double sum  = old + moved;
    double mass = std::fabs(old) + std::fabs(moved);
    if (tol.on(num::row_mass)) {
      // Against everything that entered a coefficient of the row. The dry pass has refused the
      // map of a sum that is rounding and cannot be dropped within the tolerance.
      mass              = std::fmax(mass, st.row_mass[row]);
      st.row_mass[row] = mass;
      if (sum != 0. && std::fabs(sum) <= tol.cancellation * mass && tol.on(num::side_off)) {
        st.row_side_off[row] +=
          std::fabs(sum) * std::fmax(std::fabs(st.col_lower[root]), std::fabs(st.col_upper[root]));
      }
    }
    if (std::fabs(sum) <= tol.cancellation * mass) {
      st.delete_entry(at);
      root_slot[row] = -1;
    } else {''')

# the dry pass and the new apply
sub(P, '''inline rule_outcome_t apply_aliases(state_t& st,
                                    postsolve_t& ps,
                                    const tolerances_t& tol,
                                    alias_batch_t& batch,
                                    alias_origin_t origin,
                                    work_budget_t& budget,
                                    rule_result_t& result)
{
  batch.forest.freeze(st, batch.maps);
  for (const alias_map_t& map : batch.maps) {
    gprs_assert(batch.open_edges[map.row] > 0);
    if (--batch.open_edges[map.row] == 0) { st.delete_row(map.row); }
  }
  rule_outcome_t outcome = rule_outcome_t::ok;
  size_t k               = 0;
  while (k < batch.maps.size() && outcome == rule_outcome_t::ok) {
    int32_t root = batch.maps[k].root;
    bool marked  = false;
    for (; k < batch.maps.size() && batch.maps[k].root == root; ++k) {
      const alias_map_t& map = batch.maps[k];
      gprs_assert(st.is_live(map.col));
      outcome = transfer_bounds(st, ps, tol, map);''', '''// The smallest size of a coefficient of the row in a live integer column other than the two
// named ones, and at most 1: a move of the row by d moves such a column by d over it.
inline double integer_unit(const state_t& st, int32_t row, int32_t skip_a, int32_t skip_b)
{
  double unit = 1.;
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!st.csr.live(e)) { continue; }
    int32_t col = st.csr.index[e];
    if (col == skip_a || col == skip_b || !st.is_live(col) || !st.is_integer(col)) { continue; }
    unit = std::fmin(unit, std::fabs(st.csr.value[e]));
  }
  return unit;
}

// The dry pass of the units repair over the maps [begin, end) of one root: which of them are
// not applied. It reads the state and changes the scratch of the batch only. A map is refused
// - when the bounds it transfers cross those of the root and of the maps before it by more
//   than the rows of the maps tolerate, each in its own units (num::transfer_units);
// - when a shift would leave a side off by more than tol.side_share of the tolerance, with
//   what the side is off by already (num::side_off);
// - when a sum of two coefficients is rounding of what entered the coefficients of the row
//   and the term cannot be dropped within the drift share of the tolerance, in the units of
//   the row and of its integer columns (num::row_mass).
// fix_value: with crossing bounds that the rows tolerate, the value at which the root is fixed.
struct group_plan_t {
  bool fix = false;
  double fix_value = 0.;
};

inline group_plan_t plan_group(const state_t& st,
                               const tolerances_t& tol,
                               alias_batch_t& batch,
                               size_t begin,
                               size_t end)
{
  int32_t root      = batch.maps[begin].root;
  double feas       = tol.feasibility;
  bool integer_root = st.is_integer(root);
  double reach      = std::fmax(std::fabs(st.col_lower[root]), std::fabs(st.col_upper[root]));
  size_t batch_mark = batch.scratch.size();
  // What the scratch of the rows held before this root, for the passes that start again.
  std::vector<alias_batch_t::undo_t> entry;
  group_plan_t plan;
  for (bool again = true; again;) {
    again = false;
    // The rows of the maps that are applied leave before the substitutions.
    for (size_t k = begin; k < end; ++k) {
      if (!batch.refused[k]) { ++batch.maps_of_row[batch.maps[k].row]; }
    }
    auto leaves = [&](int32_t row) {
      return batch.maps_of_row[row] != 0 && batch.maps_of_row[row] == batch.open_edges[row];
    };
    double lower = st.col_lower[root], upper = st.col_upper[root];
    double soft_lower = lower, soft_upper = upper;
    for (size_t k = begin; k < end && !again; ++k) {
      if (batch.refused[k]) { continue; }
      const alias_map_t& map = batch.maps[k];
      bool refuse            = false;
      double new_lower = lower, new_upper = upper;
      double new_soft_lower = soft_lower, new_soft_upper = soft_upper;
      if (tol.on(num::transfer_units)) {
        double low, up;
        transferred(st, tol, map, low, up);
        // A move of the root by d moves the row of the map by this much times d.
        double unit    = map.child_coef * std::fabs(map.scale);
        double slack   = integer_root ? 0. : feas / unit;
        new_lower      = std::fmax(lower, low);
        new_upper      = std::fmin(upper, up);
        new_soft_lower = std::fmax(soft_lower, low - slack);
        new_soft_upper = std::fmin(soft_upper, up + slack);
        if (new_lower > new_upper && !(new_soft_lower <= new_soft_upper)) { refuse = true; }
      }
      batch.undo.clear();
      for (int64_t p = st.csc.begin(map.col); p < st.csc.end(map.col) && !refuse; ++p) {
        if (!st.csc.live(p)) { continue; }
        int32_t row = st.csc.index[p];
        if (leaves(row)) { continue; }
        double a = st.csc.value[p];
        if (batch.scratch_of[row] < 0) {
          batch.scratch_of[row] = batch.scratch.size();
          batch.scratch.push_back({row, st.row_side_off[row], st.row_mass[row], 0, 0.});
        }
        alias_batch_t::scratch_t& s = batch.scratch[batch.scratch_of[row]];
        batch.undo.push_back({batch.scratch_of[row], s});
        if (s.state == 0) {
          int64_t at = batch.root_slot[row];
          s.state    = at >= 0 ? 1 : 2;
          s.sum      = at >= 0 ? st.csr.value[at] : 0.;
        }
        if (map.offset != 0. && tol.on(num::side_off)) {
          double size = std::fabs(a * map.offset);
          if (st.row_lower[row] > -inf) { size = std::fmax(size, std::fabs(st.row_lower[row])); }
          if (st.row_upper[row] < inf) { size = std::fmax(size, std::fabs(st.row_upper[row])); }
          bool has_side = st.row_lower[row] > -inf || st.row_upper[row] < inf;
          if (has_side) {
            s.off += 2. * rounding_unit * size + std::fabs(a) * map.offset_error;
            if (s.off > tol.side_share * feas) { refuse = true; }
          }
        }
        double moved = a * map.scale;
        if (s.state == 2) {
          s.state = 1;
          s.sum   = moved;
          continue;
        }
        double old = s.sum, sum = old + moved;
        double mass = std::fabs(old) + std::fabs(moved);
        if (!tol.on(num::row_mass)) {
          if (std::fabs(sum) <= tol.cancellation * mass) {
            s.state = 2;
          } else {
            s.sum = sum;
          }
          continue;
        }
        mass   = std::fmax(mass, s.mass);
        s.mass = mass;
        if (sum == 0.) {
          s.state = 2;
        } else if (std::fabs(sum) <= tol.cancellation * mass) {
          double drift = std::fabs(sum) * reach;
          double unit  = integer_unit(st, row, root, map.col);
          if (!(drift <= tol.integral_drift_share * feas * unit) ||
              (tol.on(num::side_off) && s.off + drift > tol.side_share * feas)) {
            refuse = true;
          } else {
            s.off += drift;
            s.state = 2;
          }
        } else {
          s.sum = sum;
        }
      }
      if (refuse) {
        for (size_t u = batch.undo.size(); u-- > 0;) {
          batch.scratch[batch.undo[u].index] = batch.undo[u].before;
        }
        batch.refused[k] = 1;
        ++batch.refusals;
        // The row of the map stays: the maps before it were planned as if it left.
        again = true;
      } else {
        lower = new_lower, upper = new_upper;
        soft_lower = new_soft_lower, soft_upper = new_soft_upper;
      }
    }
    for (size_t k = begin; k < end; ++k) {
      batch.maps_of_row[batch.maps[k].row] = 0;
    }
    if (again) {
      // Start again on the scratch as the roots before left it.
      for (size_t i = batch.scratch.size(); i-- > batch_mark;) {
        batch.scratch_of[batch.scratch[i].row] = -1;
      }
      batch.scratch.resize(batch_mark);
      for (size_t i = 0; i < batch_mark; ++i) {
        batch.scratch[i].state = 0;
      }
      // off and mass of the rows that earlier roots touched are restored from `entry`.
      for (const alias_batch_t::undo_t& u : entry) {
        batch.scratch[u.index].off  = u.before.off;
        batch.scratch[u.index].mass = u.before.mass;
      }
      continue;
    }
    if (lower > upper) {
      plan.fix       = true;
      plan.fix_value = upper >= soft_lower ? upper : lower <= soft_upper ? lower
                                                   : 0.5 * (soft_lower + soft_upper);
    }
  }
  // The coefficient of the next root is another one.
  for (alias_batch_t::scratch_t& s : batch.scratch) {
    s.state = 0;
  }
  (void)entry;
  return plan;
}

inline rule_outcome_t apply_aliases(state_t& st,
                                    postsolve_t& ps,
                                    const tolerances_t& tol,
                                    alias_batch_t& batch,
                                    alias_origin_t origin,
                                    work_budget_t& budget,
                                    rule_result_t& result)
{
  batch.forest.freeze(st, batch.maps);
  bool units = tol.on(num::row_mass) || tol.on(num::side_off) || tol.on(num::transfer_units);
  std::vector<group_plan_t> plans;
  batch.refused.assign(batch.maps.size(), 0);
  if (units) {
    for (size_t k = 0; k < batch.maps.size();) {
      size_t end = k;
      while (end < batch.maps.size() && batch.maps[end].root == batch.maps[k].root) {
        ++end;
      }
      set_root_slots(st, batch.maps[k].root, batch.root_slot, true);
      plans.push_back(plan_group(st, tol, batch, k, end));
      set_root_slots(st, batch.maps[k].root, batch.root_slot, false);
      k = end;
    }
    for (const alias_batch_t::scratch_t& s : batch.scratch) {
      batch.scratch_of[s.row] = -1;
    }
    batch.scratch.clear();
  }
  for (size_t k = 0; k < batch.maps.size(); ++k) {
    const alias_map_t& map = batch.maps[k];
    if (batch.refused[k]) {
      result.limited = true;
      continue;
    }
    gprs_assert(batch.open_edges[map.row] > 0);
    if (--batch.open_edges[map.row] == 0) { st.delete_row(map.row); }
  }
  rule_outcome_t outcome = rule_outcome_t::ok;
  size_t k               = 0;
  size_t group           = 0;
  while (k < batch.maps.size() && outcome == rule_outcome_t::ok) {
    int32_t root = batch.maps[k].root;
    bool marked  = false;
    if (units && plans[group].fix && st.is_live(root)) {
      // Bounds that cross within the tolerances of their rows: the root goes to the value
      // that every one of them tolerates.
      fix_column(st, ps, root, plans[group].fix_value);
    }
    bool planned_fix = units && plans[group].fix;
    ++group;
    for (; k < batch.maps.size() && batch.maps[k].root == root; ++k) {
      const alias_map_t& map = batch.maps[k];
      if (batch.refused[k]) { continue; }
      gprs_assert(st.is_live(map.col));
      outcome = planned_fix ? rule_outcome_t::ok : transfer_bounds(st, ps, tol, map);''')
print('ok')
