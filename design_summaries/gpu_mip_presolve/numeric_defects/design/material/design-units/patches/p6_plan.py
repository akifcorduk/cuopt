T='tree/gpu_presolve/'
P=T+'src/alias_apply.hpp'
s=open(P).read()
a=s.index('struct group_plan_t {')
b=s.index('inline rule_outcome_t apply_aliases(')
new='''struct group_plan_t {
  bool fix         = false;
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
  group_plan_t plan;
  // The scratch of the rows as the roots before left it: a pass that refuses a map starts
  // again from there, since the row of that map stays and the maps before it were planned as
  // if it left.
  std::vector<alias_batch_t::undo_t>& touched = batch.undo;
  for (bool again = true; again;) {
    again = false;
    for (size_t u = touched.size(); u-- > 0;) {
      batch.scratch[touched[u].index] = touched[u].before;
    }
    touched.clear();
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
      if (tol.on(num::transfer_units)) {
        double low, up;
        transferred(st, tol, map, low, up);
        // A move of the root by d moves the row of the map by this much times d.
        double unit  = map.child_coef * std::fabs(map.scale);
        double slack = integer_root ? 0. : feas / unit;
        double new_lower = std::fmax(lower, low), new_upper = std::fmin(upper, up);
        double new_soft_lower = std::fmax(soft_lower, low - slack);
        double new_soft_upper = std::fmin(soft_upper, up + slack);
        if (new_lower > new_upper && !(new_soft_lower <= new_soft_upper)) {
          refuse = true;
        } else {
          lower = new_lower, upper = new_upper;
          soft_lower = new_soft_lower, soft_upper = new_soft_upper;
        }
      }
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
        if (s.state == 0) {
          touched.push_back({batch.scratch_of[row], s});
          int64_t at = batch.root_slot[row];
          s.state    = at >= 0 ? 1 : 2;
          s.sum      = at >= 0 ? st.csr.value[at] : 0.;
        }
        bool has_side = st.row_lower[row] > -inf || st.row_upper[row] < inf;
        if (map.offset != 0. && has_side && tol.on(num::side_off)) {
          double size = std::fabs(a * map.offset);
          if (st.row_lower[row] > -inf) { size = std::fmax(size, std::fabs(st.row_lower[row])); }
          if (st.row_upper[row] < inf) { size = std::fmax(size, std::fabs(st.row_upper[row])); }
          // What the shift can round away, at most, and what the offset is off by.
          bool exact = map.offset_error == 0. && size <= 0x1p52 && a == std::round(a) &&
                       map.offset == std::round(map.offset) &&
                       (st.row_lower[row] == -inf || st.row_lower[row] == std::round(st.row_lower[row])) &&
                       (st.row_upper[row] == inf || st.row_upper[row] == std::round(st.row_upper[row]));
          if (!exact) {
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
        batch.refused[k] = 1;
        ++batch.refusals;
        again = true;
      }
    }
    for (size_t k = begin; k < end; ++k) {
      batch.maps_of_row[batch.maps[k].row] = 0;
    }
    if (!again && lower > upper) {
      plan.fix       = true;
      plan.fix_value = upper >= soft_lower ? upper
                       : lower <= soft_upper ? lower
                                             : 0.5 * (soft_lower + soft_upper);
    }
  }
  // The rows keep what the maps of this root add; the coefficient of the next root is another.
  for (const alias_batch_t::undo_t& u : touched) {
    batch.scratch[u.index].state = 0;
  }
  touched.clear();
  return plan;
}

'''
s=s[:a]+new+s[b:]
open(P,'w').write(s)
print('ok')
