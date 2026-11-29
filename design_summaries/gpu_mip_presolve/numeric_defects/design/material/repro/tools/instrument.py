"""instrument.py <gpu_presolve tree>

Adds the counters of tools/numcount.hpp to a scratch copy of the engine tree at 897d43eb0. Every
edit is an exact text replacement that must match once; the engine's decisions are not touched
(tools/run_counts.py compares the reduced-model hashes with those of the engine).
"""

import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
tree = sys.argv[1]


def edit(path, pairs):
    full = os.path.join(tree, path)
    text = open(full).read()
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit("%s: %d matches of:\n%s" % (path, text.count(old), old))
        text = text.replace(old, new)
    if "#include <gprs/numcount.hpp>" not in text:
        marker = "#include <gprs/"
        at = text.index(marker)
        text = text[:at] + "#include <gprs/numcount.hpp>\n" + text[at:]
    open(full, "w").write(text)


shutil.copy(os.path.join(HERE, "numcount.hpp"), os.path.join(tree, "include/gprs/numcount.hpp"))
shutil.copy(os.path.join(HERE, "numcount.cpp"), os.path.join(tree, "src/numcount.cpp"))

# ---- substitution and transfer of bounds ----
edit(
    "src/alias_apply.hpp",
    [
        (
            """  int32_t root = map.root;
  gprs_assert(st.col_status[root] != col_status_t::removed);
  double lower = (st.col_lower[map.col] - map.offset) / map.scale;
  double upper = (st.col_upper[map.col] - map.offset) / map.scale;
  if (map.scale < 0) { std::swap(lower, upper); }
""",
            """  int32_t root = map.root;
  gprs_assert(st.col_status[root] != col_status_t::removed);
  double lower = (st.col_lower[map.col] - map.offset) / map.scale;
  double upper = (st.col_upper[map.col] - map.offset) / map.scale;
  if (map.scale < 0) { std::swap(lower, upper); }
  nc::scope_t nc_scope(nc::src_alias, map.scale);
  double nc_raw_lower = lower, nc_raw_upper = upper;
""",
        ),
        (
            """    if (std::isfinite(upper)) { upper = std::floor(upper + slack + error * std::fabs(upper)); }
  }
""",
            """    if (std::isfinite(upper)) { upper = std::floor(upper + slack + error * std::fabs(upper)); }
  }
  nc::on_transfer(st.is_integer(root), map.scale, nc_raw_lower, lower, nc_raw_upper, upper);
  if (!st.is_live(root)) {
    nc::on_fixed_root(lower - st.col_lower[root], st.col_upper[root] - upper, map.scale);
  }
""",
        ),
        (
            """    if (at < 0) {
      st.move_entry(slot, root, moved);
      root_slot[row] = slot;
      continue;
    }
    double old = st.csr.value[at];
    double sum = old + moved;
    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) {
      st.delete_entry(at);
      root_slot[row] = -1;
    } else {
      st.set_coefficient(at, sum);
    }
    st.delete_entry(slot);
  }
""",
            """    if (at < 0) {
      nc::on_move(row, col, root, a, map.scale);
      nc::in_substitute = true;
      st.move_entry(slot, root, moved);
      nc::in_substitute = false;
      root_slot[row] = slot;
      continue;
    }
    double old = st.csr.value[at];
    double sum = old + moved;
    nc::on_sum(st, row, col, root, a, map.scale, old, sum,
               std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved)));
    nc::in_substitute = true;
    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) {
      st.delete_entry(at);
      root_slot[row] = -1;
    } else {
      st.set_coefficient(at, sum);
    }
    st.delete_entry(slot);
    nc::in_substitute = false;
  }
""",
        ),
        (
            """    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) { sum = 0.; }
    st.set_cost(root, sum);
""",
            """    nc::on_cost(old, moved, sum,
                std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved)));
    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) { sum = 0.; }
    st.set_cost(root, sum);
""",
        ),
        (
            """  batch.forest.freeze(st, batch.maps);
""",
            """  batch.forest.freeze(st, batch.maps);
  nc::origin = origin == alias_origin_t::probing ? 1 : 0;
""",
        ),
    ],
)

# ---- explicit bounds ----
edit(
    "src/rules_bounds.cpp",
    [
        (
            """  if (st.is_integer(col)) { lower = round_lower_integer(lower, st.tol); }
  if (!(lower > st.col_lower[col])) { return {}; }
""",
            """  double nc_raw = lower;
  if (st.is_integer(col)) { lower = round_lower_integer(lower, st.tol); }
  nc::on_tighten(st.is_integer(col), nc_raw, lower, st.col_lower[col], st.col_upper[col], true);
  if (!(lower > st.col_lower[col])) { return {}; }
""",
        ),
        (
            """  if (st.is_integer(col)) { upper = round_upper_integer(upper, st.tol); }
  if (!(upper < st.col_upper[col])) { return {}; }
""",
            """  double nc_raw = upper;
  if (st.is_integer(col)) { upper = round_upper_integer(upper, st.tol); }
  nc::on_tighten(st.is_integer(col), nc_raw, upper, st.col_lower[col], st.col_upper[col], false);
  if (!(upper < st.col_upper[col])) { return {}; }
""",
        ),
    ],
)

# ---- row rules ----
edit(
    "src/rules_rows.cpp",
    [
        (
            """    return rule_outcome_t::infeasible;
  }
  st.delete_row(row);
  c.finding();
  return rule_outcome_t::ok;
}

rule_outcome_t singleton_row""",
            """    return rule_outcome_t::infeasible;
  }
  nc::on_empty(value, st.row_lower[row], st.row_upper[row]);
  st.delete_row(row);
  c.finding();
  return rule_outcome_t::ok;
}

rule_outcome_t singleton_row""",
        ),
        (
            """  double magnitude = std::fabs(a);
  if (lower > st.col_upper[col] && magnitude * (lower - st.col_upper[col]) <= c.tol.feasibility) {
    lower = st.col_upper[col];
  }
  if (upper < st.col_lower[col] && magnitude * (st.col_lower[col] - upper) <= c.tol.feasibility) {
    upper = st.col_lower[col];
  }
""",
            """  double magnitude = std::fabs(a);
  nc::on_singleton_row(st, row, col, a, lower, upper);
  nc::scope_t nc_scope(nc::src_singleton_row, a);
  if (lower > st.col_upper[col] && magnitude * (lower - st.col_upper[col]) <= c.tol.feasibility) {
    nc::on_singleton_closed(a, lower - st.col_upper[col]);
    lower = st.col_upper[col];
  }
  if (upper < st.col_lower[col] && magnitude * (st.col_lower[col] - upper) <= c.tol.feasibility) {
    nc::on_singleton_closed(a, st.col_lower[col] - upper);
    upper = st.col_lower[col];
  }
""",
        ),
        (
            """  if (!forcing(c.tol, entries, gap, error, at_minimum)) { return false; }

  st.delete_row(row);
""",
            """  if (!forcing(c.tol, entries, gap, error, at_minimum)) { return false; }
  nc::on_forcing(st, row, entries.smallest, entries.largest, (double)c.work.cols.size(), gap,
                 at_minimum, at_minimum ? st.row_upper[row] : st.row_lower[row]);

  st.delete_row(row);
""",
        ),
        (
            """  if (upper_redundant && lower_redundant) {
    st.delete_row(row);
""",
            """  if (upper_redundant && lower_redundant) {
    nc::on_redundant(st, row,
                     upper < inf && max_finite ? -dd_residual(upper, max_sum) : -inf,
                     lower > -inf && min_finite ? dd_residual(lower, min_sum) : -inf);
    st.delete_row(row);
""",
        ),
    ],
)

# ---- bound propagation ----
edit(
    "src/rules_propagation.cpp",
    [
        (
            """  int32_t col   = st.csr.index[e];
  bool is_upper = (st.csr.value[e] > 0) == upper_side;
  bool pending  = false;
  double bound  = k.bound;
""",
            """  int32_t col   = st.csr.index[e];
  bool is_upper = (st.csr.value[e] > 0) == upper_side;
  bool pending  = false;
  double bound  = k.bound;
  nc::prop_t nc_p = nc::on_candidate(st, row, col, k.a, k.side);
  nc::scope_t nc_scope(nc::src_propagation, k.a);
""",
        ),
        (
            """        st.record_implied_upper(col, bound, row);
        c.record();
""",
            """        st.record_implied_upper(col, bound, row);
        c.record();
        nc::on_prop_record(nc_p);
""",
        ),
        (
            """        st.record_implied_lower(col, bound, row);
        c.record();
""",
            """        st.record_implied_lower(col, bound, row);
        c.record();
        nc::on_prop_record(nc_p);
""",
        ),
        (
            """  if (change.changed) {
    c.budget.spend(st.csc.used[col]);
    c.finding();
  }
  return change.outcome;
}

rule_outcome_t propagate_side""",
            """  if (change.changed) {
    nc::on_prop_tightened(nc_p);
    c.budget.spend(st.csc.used[col]);
    c.finding();
  }
  return change.outcome;
}

rule_outcome_t propagate_side""",
        ),
        (
            """    uint8_t marks = pending[col];
    pending[col]  = 0;
""",
            """    uint8_t marks = pending[col];
    pending[col]  = 0;
    nc::scope_t nc_scope(nc::src_explicit, 0.);
""",
        ),
    ],
)

# ---- parallel rows ----
edit(
    "src/rules_parallel_rows.cpp",
    [
        (
            """  double new_lower = kept_lower, new_upper = kept_upper;
  if (lower.value > kept_lower) {
    new_lower = lower.value;
    if (lower.value > kept_upper) {
      merge_t step = closes(lower.value - kept_upper, lower.error);
      if (step != merge_t::made) { return step; }
      new_lower = kept_upper;
    }
  }
  if (upper.value < kept_upper) {
    new_upper = upper.value;
    if (upper.value < new_lower) {
      merge_t step = closes(new_lower - upper.value, upper.error);
      if (step != merge_t::made) { return step; }
      new_upper = new_lower;
    }
  }
""",
            """  double new_lower = kept_lower, new_upper = kept_upper;
  double nc_crossing = 0.;
  if (lower.value > kept_lower) {
    new_lower = lower.value;
    if (lower.value > kept_upper) {
      merge_t step = closes(lower.value - kept_upper, lower.error);
      if (step != merge_t::made) { return step; }
      nc_crossing = std::fmax(nc_crossing, lower.value - kept_upper);
      new_lower = kept_upper;
    }
  }
  if (upper.value < kept_upper) {
    new_upper = upper.value;
    if (upper.value < new_lower) {
      merge_t step = closes(new_lower - upper.value, upper.error);
      if (step != merge_t::made) { return step; }
      nc_crossing = std::fmax(nc_crossing, new_lower - upper.value);
      new_upper = new_lower;
    }
  }
""",
        ),
        (
            """  if (new_lower != kept_lower) { st.set_row_lower(kept.row, new_lower); }
  if (new_upper != kept_upper) { st.set_row_upper(kept.row, new_upper); }
  st.delete_row(removed.row);
""",
            """  nc::on_merge(nc_crossing, scale, drift, used, takes_lower || takes_upper);
  if (new_lower != kept_lower) { st.set_row_lower(kept.row, new_lower); }
  if (new_upper != kept_upper) { st.set_row_upper(kept.row, new_upper); }
  st.delete_row(removed.row);
""",
        ),
        (
            """  ps.push_row_addition(target.row, equation.row, factor);
  return subtraction_t::made;
""",
            """  nc::on_subtract(cores.identical, used);
  ps.push_row_addition(target.row, equation.row, factor);
  return subtraction_t::made;
""",
        ),
    ],
)

# ---- start step ----
edit(
    "src/presolve.cpp",
    [
        (
            """    if (lower - upper > feasibility) { return false; }
    st.set_row_lower(i, upper);
""",
            """    if (lower - upper > feasibility) { return false; }
    nc::on_start_row(lower - upper);
    st.set_row_lower(i, upper);
""",
        ),
        (
            """      lower = round_lower_integer(lower, st.tol);
      upper = round_upper_integer(upper, st.tol);
    }
    if (lower > upper) {
      if (lower - upper > feasibility) { return false; }
      lower = upper;
    }
""",
            """      lower = round_lower_integer(lower, st.tol);
      upper = round_upper_integer(upper, st.tol);
      nc::on_start_integer(old_lower, lower, old_upper, upper);
    }
    if (lower > upper) {
      if (lower - upper > feasibility) { return false; }
      nc::add(nc::start_col_cross);
      lower = upper;
    }
""",
        ),
    ],
)

# ---- free singleton columns: the band of the implied-bound test ----
edit(
    "src/rules_singleton_cols.cpp",
    [
        (
            """  double lower = st.col_lower[s.col], upper = st.col_upper[s.col];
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
  return true;
""",
            """  double lower = st.col_lower[s.col], upper = st.col_upper[s.col];
  candidate_t k;
  nc::band_reset();
  c.upper_end = true;
  if (upper < inf) {
    if (!range_end(c, row, s.slot, side, s.a > 0, k)) { return false; }
    if (!(k.bound + candidate_slack(k) <= upper + implied_tolerance(c.tol, upper))) {
      return false;
    }
    nc::band_note(k.bound + candidate_slack(k) - upper);
  }
  c.upper_end = false;
  if (lower > -inf) {
    if (!range_end(c, row, s.slot, side, s.a < 0, k)) { return false; }
    if (!(k.bound - candidate_slack(k) >= lower - implied_tolerance(c.tol, lower))) {
      return false;
    }
    nc::band_note(lower - (k.bound - candidate_slack(k)));
  }
  return true;
""",
        ),
        (
            """  c.cause = column_count::refused_new_cost;
  return substitute(c, row, s, free_side, !equation, growth, largest_other);
""",
            """  c.cause = column_count::refused_new_cost;
  nc::on_pivot(c.w.growth[s.col]);
  return substitute(c, row, s, free_side, !equation, growth, largest_other);
""",
        ),
    ],
)

# ---- the state: which rows had an entry written ----
edit(
    "src/state_ops.cpp",
    [
        (
            """void state_t::scale_row(int32_t row, double factor, bool integral)
{
  gprs_assert(row_alive[row]);
""",
            """void state_t::scale_row(int32_t row, double factor, bool integral)
{
  gprs_assert(row_alive[row]);
  nc::entry_changed(row, true);
""",
        ),
        (
            """  int32_t col = csr.index[row_slot];
  int32_t row = row_of(*this, row_slot);
  gprs_assert(is_live(col));
  double old = csr.value[row_slot];
""",
            """  int32_t col = csr.index[row_slot];
  int32_t row = row_of(*this, row_slot);
  gprs_assert(is_live(col));
  nc::entry_changed(row, true);
  double old = csr.value[row_slot];
""",
        ),
        (
            """  int32_t col = csr.index[row_slot];
  int32_t row = row_of(*this, row_slot);
  gprs_assert(is_live(col));
  double a = csr.value[row_slot];
""",
            """  int32_t col = csr.index[row_slot];
  int32_t row = row_of(*this, row_slot);
  gprs_assert(is_live(col));
  nc::entry_changed(row, false);
  double a = csr.value[row_slot];
""",
        ),
        (
            """  int32_t from = csr.index[row_slot];
  int32_t row  = row_of(*this, row_slot);
""",
            """  int32_t from = csr.index[row_slot];
  int32_t row  = row_of(*this, row_slot);
  nc::entry_changed(row, true);
""",
        ),
    ],
)
edit(
    "src/state_storage.cpp",
    [
        (
            """void state_t::absorb_fixed_terms()
{
""",
            """void state_t::absorb_fixed_terms()
{
  nc::state_rebuilt();
""",
        ),
        (
            """void state_t::rebuild()
{
""",
            """void state_t::rebuild()
{
  nc::state_rebuilt();
""",
        ),
    ],
)
print("instrumented", tree)
