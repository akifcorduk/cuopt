/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/rules.cuh>

namespace cuopt::mathematical_optimization::presolve_core {

// The column rules of the LP presolve. One pass over the columns whose rows or cost changed
// counts, per column, the live entries and the locks: a row side that stops the column from
// going up or from going down.
//
//  - Dual fixing. A column with cost >= 0 that no row stops from going down sits at its lower
//    bound in some optimal solution; with cost <= 0 and nothing that stops it from going up, at
//    its upper bound. A column without entries is the simplest case. The column leaves like a
//    fixed column. When the bound it wants is infinite and the cost is not zero, the problem is
//    unbounded or infeasible.
//  - Slack columns. A column with one entry, a x_j in row r, is removed when r is an equation or
//    the cost of x_j is zero: the row keeps what the other columns must satisfy,
//    lo - max(a x_j) <= R <= hi - min(a x_j). In an equation x_j = (b - R) / a, so its cost moves
//    onto the other columns of the row and into the objective offset. An x_j with a cost in an
//    inequality is the same case when the bound it moves towards is infinite or implied by
//    the row: the row holds at the side its dual c / a points at.
//  - Ray columns. A column without a cost that no row and no bound stops from going up (or
//    down) satisfies each of its rows by going far enough. Its rows leave; the column is left
//    without entries and is fixed in the next round. The postsolve moves it as far as the
//    rows ask.
//
// Returns false when a column shows that the problem is unbounded or infeasible.
template <typename X, typename i_t, typename f_t>
bool detect_columns(state_t<X, i_t, f_t>& s, const options_t& options, stats_t& stats)
{
  const X& x                = s.exec;
  auto v                    = s.view();
  const f_t inf             = std::numeric_limits<f_t>::infinity();
  const f_t min_coef        = (f_t)options.min_singleton_coefficient;
  const bool do_dual_fix    = options.dual_fixing;
  const bool do_slack       = options.slack_columns;
  const bool do_costed      = options.costed_slack_columns;
  const bool do_implied     = options.implied_free_columns;
  const bool do_inequality  = options.costed_inequality_slacks;
  const bool do_ray         = options.ray_columns && s.dual;
  const f_t implied_tol     = (f_t)options.implied_tolerance;
  const f_t side_limit      = (f_t)options.slack_side_limit;
  const f_t cost_side_limit = (f_t)options.slack_cost_side_limit;
  const uint8_t* row_claim  = s.row_claim.data();
  const uint8_t* col_claim  = s.col_claim.data();
  uint8_t* col_dirty        = s.col_dirty.data();
  i_t* col_row              = s.col_row.data();
  f_t* col_coef             = s.col_coef.data();

  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    if (!v.col_alive[j] || col_claim[j] || !col_dirty[j] || v.col_tag[j] == COL_FIXED) { return; }
    col_dirty[j] = 0;
    i_t live     = 0;
    i_t up       = 0;
    i_t down     = 0;
    i_t row      = -1;
    f_t coef     = 0;
    bool claimed = false;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r]) { continue; }
      claimed          = claimed || row_claim[r];
      const f_t a      = v.cval[k];
      const bool lower = v.row_lo[r] > -inf;
      const bool upper = v.row_hi[r] < inf;
      ++live;
      row  = r;
      coef = a;
      if (a > 0) {
        up += upper;
        down += lower;
      } else if (a < 0) {
        up += lower;
        down += upper;
      }
    }
    const f_t c    = v.cost[j];
    const f_t lb   = v.lb[j];
    const f_t ub   = v.ub[j];
    const bool ray = do_ray && live > 0 && c == 0 && !v.is_int[j] &&
                     ((up == 0 && ub == inf) || (down == 0 && lb == -inf));
    // A row that waits for a rebuild cannot leave now: the column is looked at again.
    if (ray && claimed) { col_dirty[j] = 1; }
    // A column without entries is in no row: where it sits is its own matter, also for a
    // caller that keeps every feasible point of the rows.
    const bool fix = do_dual_fix || live == 0;
    if (fix && down == 0 && c >= 0 && lb > -inf) {
      v.col_value[j] = lb;
      v.col_tag[j]   = COL_FIXED;
    } else if (fix && up == 0 && c <= 0 && ub < inf) {
      v.col_value[j] = ub;
      v.col_tag[j]   = COL_FIXED;
    } else if (fix && live == 0 && c == 0) {
      v.col_value[j] = 0;
      v.col_tag[j]   = COL_FIXED;
    } else if (fix && ((down == 0 && c > 0) || (up == 0 && c < 0))) {
      v.col_tag[j] = COL_INFEASIBLE;
    } else if (ray && !claimed) {
      v.col_tag[j] = up == 0 && ub == inf ? COL_RAY_UP : COL_RAY_DOWN;
    } else if (do_slack && live == 1 && !v.is_int[j] && !row_claim[row] &&
               (coef < 0 ? -coef : coef) >= min_coef) {
      const bool equation = v.row_lo[row] == v.row_hi[row];
      bool take           = c == 0 || (equation && (do_costed || (lb == -inf && ub == inf)));
      if (!take && !equation && do_inequality) {
        // The column pays to move away from one side of the row, so that side holds unless
        // a bound of the column stops it first. It cannot when that bound is infinite or
        // the row already implies it: lower <= (side - rest) / a for every value of the rest.
        const bool lower_side = (c > 0) == (coef > 0);
        const f_t side        = lower_side ? v.row_lo[row] : v.row_hi[row];
        const f_t bound       = c > 0 ? lb : ub;
        if (side > -inf && side < inf) {
          if (bound == -inf || bound == inf) {
            take = true;
          } else if (do_implied) {
            // The rest of the row at the activity that asks the most of the column. The
            // activity is the one the row rule left; bounds have only tightened since.
            f_t rest         = 0;
            bool rest_finite = false;
            if (lower_side) {
              const bool own_inf = coef > 0 ? ub == inf : lb == -inf;
              rest_finite        = v.max_inf[row] == (own_inf ? 1 : 0);
              rest = v.act_max[row] - (own_inf ? (f_t)0 : coef * (coef > 0 ? ub : lb));
            } else {
              const bool own_inf = coef > 0 ? lb == -inf : ub == inf;
              rest_finite        = v.min_inf[row] == (own_inf ? 1 : 0);
              rest = v.act_min[row] - (own_inf ? (f_t)0 : coef * (coef > 0 ? lb : ub));
            }
            if (rest_finite) {
              const f_t limit = (side - v.row_fixed[row] - rest) / coef;
              take            = c > 0 ? lb <= limit + implied_tol * scale_of(limit)
                                      : ub >= limit - implied_tol * scale_of(limit);
            }
          }
        }
      }
      if (take) {
        // The sides the row would get. With a cost in an inequality the row is first the
        // equation at one side and the bound the column moves away from does not count.
        f_t lo      = v.row_lo[row];
        f_t hi      = v.row_hi[row];
        f_t into_lo = coef > 0 ? ub : lb;
        f_t into_hi = coef > 0 ? lb : ub;
        if (c != 0 && !equation) {
          if ((c > 0) == (coef > 0)) {
            hi = lo;
          } else {
            lo = hi;
          }
          if ((c > 0) == (coef > 0)) {
            into_hi = c > 0 ? -inf : inf;
          } else {
            into_lo = c > 0 ? -inf : inf;
          }
        }
        const f_t mag_coef = coef < 0 ? -coef : coef;
        if (c != 0) {
          // With a cost the row is an equation at one side by now. The column's value is of
          // the size of that side over its entry, and its cost times that goes into the
          // objective as a constant that the other columns' new costs have to cancel.
          const f_t side = lo > -inf && lo < inf ? lo : hi;
          const f_t part = side - v.row_fixed[row];
          take           = take && (part < 0 ? -part : part) <= cost_side_limit * mag_coef;
        }
        if (lo > -inf && lo < inf && into_lo > -inf && into_lo < inf) {
          const f_t part = mag_coef * (into_lo < 0 ? -into_lo : into_lo);
          take           = take && part <= side_limit * scale_of(lo);
        }
        if (hi > -inf && hi < inf && into_hi > -inf && into_hi < inf) {
          const f_t part = mag_coef * (into_hi < 0 ? -into_hi : into_hi);
          take           = take && part <= side_limit * scale_of(hi);
        }
      }
      if (take) {
        col_row[j]     = row;
        col_coef[j]    = coef;
        v.col_tag[j]   = COL_SLACK;
        v.row_tag[row] = ROW_SLACK;
      }
    }
  });

  const i_t unbounded =
    first_index_if(x, s.n_cols, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_INFEASIBLE; });
  if (unbounded < s.n_cols) {
    stats.unbounded_col = unbounded;
    return false;
  }
  return true;
}

// The rows of the ray columns leave, each with a record of its entries and of one ray column
// of the row, the one the postsolve moves. Returns the number of rows removed.
template <typename X, typename i_t, typename f_t>
int64_t commit_ray_columns(state_t<X, i_t, f_t>& s, stats_t& stats)
{
  const X& x       = s.exec;
  auto v           = s.view();
  const i_t n_rows = s.n_rows;
  const i_t n_ray  = count_index_if(x, s.n_cols, [=] PSC_HD(i_t j) {
    return v.col_tag[j] == COL_RAY_UP || v.col_tag[j] == COL_RAY_DOWN;
  });
  if (n_ray == 0) { return 0; }
  uint8_t* col_dirty = s.col_dirty.data();

  // Several columns can mark one row; they all write the same mark.
  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    if (v.col_tag[j] != COL_RAY_UP && v.col_tag[j] != COL_RAY_DOWN) { return; }
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (v.row_alive[r]) { v.row_tag[r] = ROW_RAY_UP; }
    }
  });
  // Each marked row takes its first ray column and the part of its fixed columns.
  for_each_index(x, n_rows, [=] PSC_HD(i_t r) {
    if (!v.row_alive[r] || v.row_tag[r] != ROW_RAY_UP) { return; }
    f_t fixed = 0;
    i_t j     = -1;
    f_t a     = 0;
    for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
      const i_t q = v.col_idx[k];
      if (!v.col_alive[q]) {
        fixed += v.val[k] * v.col_value[q];
      } else if (j < 0 && (v.col_tag[q] == COL_RAY_UP || v.col_tag[q] == COL_RAY_DOWN)) {
        j = q;
        a = v.val[k];
      }
    }
    v.row_fixed[r] = fixed;
    v.sing_col[r]  = j;
    v.sing_coef[r] = a;
    v.row_tag[r]   = v.col_tag[j] == COL_RAY_UP ? ROW_RAY_UP : ROW_RAY_DOWN;
  });

  const i_t base  = s.n_row_rec;
  const i_t count = copy_index_if(x, n_rows, s.rec_row.data() + base, [=] PSC_HD(i_t r) {
    return v.row_alive[r] && (v.row_tag[r] == ROW_RAY_UP || v.row_tag[r] == ROW_RAY_DOWN);
  });
  auto lengths    = x.template make<i_t>((size_t)count + 1);
  i_t* ln         = lengths.data();
  for_each_index(x, count + 1, [=] PSC_HD(i_t i) {
    i_t n = 0;
    if (i < count) {
      const i_t r = v.rec_row[base + i];
      for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
        n += v.col_alive[v.col_idx[k]];
      }
    }
    ln[i] = n;
  });
  const i_t total = lengths_to_starts<X, i_t>(x, lengths);
  reserve_arena(s, total);
  const i_t at   = s.arena_size;
  i_t* arena_idx = s.arena_row.data();
  f_t* arena_val = s.arena_val.data();
  i_t* rec_begin = s.rec_row_begin.data();
  i_t* rec_end   = s.rec_row_end.data();
  f_t* from_l    = s.rec_row_from_l.data();
  f_t* from_u    = s.rec_row_from_u.data();
  f_t* bound_l   = s.rec_row_bound_l.data();
  f_t* bound_u   = s.rec_row_bound_u.data();
  for_each_index(x, count, [=] PSC_HD(i_t i) {
    const i_t r              = v.rec_row[base + i];
    v.rec_row_kind[base + i] = v.row_tag[r];
    v.rec_row_col[base + i]  = v.sing_col[r];
    v.rec_row_coef[base + i] = v.sing_coef[r];
    v.rec_row_lo[base + i]   = v.row_lo[r] - v.row_fixed[r];
    v.rec_row_hi[base + i]   = v.row_hi[r] - v.row_fixed[r];
    from_l[base + i]         = 0;
    from_u[base + i]         = 0;
    bound_l[base + i]        = 0;
    bound_u[base + i]        = 0;
    i_t pos                  = at + ln[i];
    rec_begin[base + i]      = pos;
    for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
      const i_t q  = v.col_idx[k];
      col_dirty[q] = 1;
      if (!v.col_alive[q]) { continue; }
      arena_idx[pos] = q;
      arena_val[pos] = v.val[k];
      ++pos;
    }
    rec_end[base + i] = pos;
    v.row_alive[r]    = 0;
    v.row_tag[r]      = ROW_NONE;
  });
  s.arena_size += total;
  s.n_row_rec += count;
  s.layers.push_back({base, base + count, s.n_col_rec, s.n_col_rec});
  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    if (v.col_tag[j] != COL_RAY_UP && v.col_tag[j] != COL_RAY_DOWN) { return; }
    v.col_tag[j] = COL_NONE;
    col_dirty[j] = 1;
  });

  stats.rows_ray += count;
  return count;
}

// Dominated columns, by the price of the rows.
//
// A covering column is one that every one of its rows only asks to be large (no row stops it
// from going up) and that has no upper bound a row could ask it to exceed. At an optimum its
// reduced cost is not negative, and the duals of its rows all pull in the same direction, so
// each of them alone is bounded: |y_i| <= c_k / |a_ik|. The smallest such bound over the
// covering columns of row i is the price of the row: what one unit of the row can be bought
// for.
//
// A column whose cost is more than its rows can pay, c_j > sum of |a_ij| * price_i over the rows
// that want it large, has a positive reduced cost at every optimum and stays at its lower
// bound. A column is not judged by its own price: where it is the cheapest of a row, the
// second cheapest counts. With that, the cheapest column of a row is never removed, so all
// findings of one pass hold together. Set covering is the classic case (Beasley's column
// domination); nothing here needs unit entries.
//
// The dominated columns are tagged as fixed at their lower bound; the next round removes them
// like any fixed column. Returns their number.
// The two cheapest covering columns of a row, by cost per unit of entry.
template <typename i_t, typename f_t>
struct row_price_t {
  f_t best;
  f_t next;
  i_t column;
};

template <typename X, typename i_t, typename f_t>
int64_t detect_dominated_columns(state_t<X, i_t, f_t>& s, const options_t& options, stats_t& stats)
{
  const X& x               = s.exec;
  auto v                   = s.view();
  const f_t inf            = std::numeric_limits<f_t>::infinity();
  const f_t margin         = (f_t)options.domination_margin;
  const uint8_t* row_claim = s.row_claim.data();
  const uint8_t* col_claim = s.col_claim.data();
  const f_t* cost          = s.cost.data();
  auto covering            = x.template make<uint8_t>(s.n_cols);
  auto price               = x.template make<f_t>(s.n_rows);
  auto second              = x.template make<f_t>(s.n_rows);
  auto cheapest            = x.template make<i_t>(s.n_rows);
  uint8_t* cov             = covering.data();
  f_t* p1                  = price.data();
  f_t* p2                  = second.data();
  i_t* who                 = cheapest.data();

  // The covering columns.
  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    cov[j] = 0;
    if (!v.col_alive[j] || col_claim[j] || v.is_int[j] || v.col_tag[j] != COL_NONE ||
        !(cost[j] >= 0)) {
      return;
    }
    i_t live = 0;
    f_t need = -inf;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r]) { continue; }
      const f_t a      = v.cval[k];
      const bool lower = v.row_lo[r] > -inf;
      const bool upper = v.row_hi[r] < inf;
      // The row must only push the column up, and its data must be current.
      if (row_claim[r] || v.row_changed[r] || a == 0 ||
          (a > 0 ? upper || !lower : lower || !upper)) {
        return;
      }
      ++live;
      // What the row can ask of the column at most: its side minus the least the others
      // give. The column gives the row the least at its lower bound, whatever the sign.
      const f_t side       = (a > 0 ? v.row_lo[r] : v.row_hi[r]) - v.row_fixed[r];
      const f_t own        = v.lb[j];
      const bool finite    = own > -inf;
      const i_t others_inf = (a > 0 ? v.min_inf[r] : v.max_inf[r]) - (finite ? 0 : 1);
      const f_t others     = (a > 0 ? v.act_min[r] : v.act_max[r]) - (finite ? a * own : (f_t)0);
      const f_t asked      = others_inf == 0 ? (side - others) / a : inf;
      if (asked > need) { need = asked; }
    }
    if (live > 0 && (v.ub[j] == inf || v.ub[j] >= need)) { cov[j] = 1; }
  });

  // The price of each row: the two smallest c / |a| over its covering columns.
  using price_t = row_price_t<i_t, f_t>;
  for_each_index(x, s.n_rows, [=] PSC_HD(i_t r) {
    p1[r]  = inf;
    p2[r]  = inf;
    who[r] = -1;
  });
  reduce_ranges(
    x,
    s.row_pieces,
    s.n_rows,
    v.row_start,
    price_t{inf, inf, -1},
    [=] PSC_HD(i_t r) { return !v.row_alive[r]; },
    [=] PSC_HD(price_t & w, i_t k) {
      const i_t j = v.col_idx[k];
      if (!v.col_alive[j] || !cov[j]) { return; }
      const f_t a     = v.val[k];
      const f_t ratio = cost[j] / (a < 0 ? -a : a);
      if (ratio < w.best) {
        w.next   = w.best;
        w.best   = ratio;
        w.column = j;
      } else if (ratio < w.next) {
        w.next = ratio;
      }
    },
    [=] PSC_HD(price_t & w, const price_t& later) {
      if (later.best < w.best) {
        w.next   = w.best < later.next ? w.best : later.next;
        w.best   = later.best;
        w.column = later.column;
      } else if (later.best < w.next) {
        w.next = later.best;
      }
    },
    [=] PSC_HD(i_t r, const price_t& w) {
      p1[r]  = w.best;
      p2[r]  = w.next;
      who[r] = w.column;
    });

  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    if (!v.col_alive[j] || col_claim[j] || v.is_int[j] || v.col_tag[j] != COL_NONE ||
        !(v.lb[j] > -inf)) {
      return;
    }
    // The least the reduced cost can be: the cost minus the most the rows can pay.
    f_t least  = cost[j];
    f_t scale  = cost[j] < 0 ? -cost[j] : cost[j];
    bool known = true;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1] && known; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r]) { continue; }
      const f_t a      = v.cval[k];
      const bool lower = v.row_lo[r] > -inf;
      const bool upper = v.row_hi[r] < inf;
      if (row_claim[r] || v.row_changed[r] || (lower && upper)) {
        known = false;
        break;
      }
      // A row with a lower side has a dual >= 0 and pays for a positive entry; a row with an
      // upper side has a dual <= 0 and pays for a negative one.
      const bool pays = lower ? a > 0 : (upper ? a < 0 : false);
      if (!pays) { continue; }
      const f_t unit = who[r] == j ? p2[r] : p1[r];
      if (!(unit < inf)) {
        known = false;
        break;
      }
      const f_t part = (a < 0 ? -a : a) * unit;
      least -= part;
      scale += part;
    }
    if (known && least > margin * (scale > 1 ? scale : (f_t)1)) {
      v.col_value[j] = v.lb[j];
      v.col_tag[j]   = COL_FIXED;
    }
  });
  const i_t found =
    count_index_if(x, s.n_cols, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_FIXED; });
  stats.cols_dominated += found;
  return found;
}

// Removes one slack column per tagged row. Rows are independent: each writes its own sides. A
// column that is in several tagged rows collects the cost that moves onto it in the order of
// its rows. Returns the number of columns removed.
template <typename X, typename i_t, typename f_t>
int64_t commit_slack_columns(state_t<X, i_t, f_t>& s, stats_t& stats)
{
  const X& x               = s.exec;
  auto v                   = s.view();
  const i_t n_rows         = s.n_rows;
  const uint8_t* col_claim = s.col_claim.data();
  uint8_t* col_dirty       = s.col_dirty.data();
  const i_t* col_row       = s.col_row.data();
  i_t* slack_col           = s.slack_col.data();
  f_t* slack_a             = s.slack_a.data();
  f_t* slack_ratio         = s.slack_ratio.data();
  f_t* slack_lo            = s.slack_lo.data();
  f_t* slack_hi            = s.slack_hi.data();
  f_t* slack_offset        = s.slack_offset.data();
  f_t* row_lo              = s.row_lo.data();
  f_t* row_hi              = s.row_hi.data();
  f_t* cost                = s.cost.data();

  const i_t count = count_index_if(
    x, n_rows, [=] PSC_HD(i_t r) { return v.row_alive[r] && v.row_tag[r] == ROW_SLACK; });
  if (count == 0) { return 0; }

  // Each row takes its first slack column, moves the column's range into its sides and marks
  // the columns whose cost or locks change.
  for_each_index(x, n_rows, [=] PSC_HD(i_t r) {
    if (!v.row_alive[r] || v.row_tag[r] != ROW_SLACK) { return; }
    f_t fixed = 0;
    i_t j     = -1;
    f_t a     = 0;
    for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
      const i_t q = v.col_idx[k];
      if (!v.col_alive[q]) {
        fixed += v.val[k] * v.col_value[q];
      } else if (j < 0 && v.col_tag[q] == COL_SLACK && col_row[q] == r && !col_claim[q]) {
        j = q;
        a = v.val[k];
      }
    }
    const f_t c     = cost[j];
    const f_t ratio = c / a;
    // A free column with a cost in an inequality: its reduced cost is zero, so the row's dual
    // is c / a and the row holds at the side that dual points at. The row is that equation.
    // The bound the column moves away from is infinite or implied by the row, so it is not
    // part of what the row keeps.
    f_t lb_j = v.lb[j];
    f_t ub_j = v.ub[j];
    if (c != 0 && row_lo[r] != row_hi[r]) {
      if (ratio > 0) {
        row_hi[r] = row_lo[r];
      } else {
        row_lo[r] = row_hi[r];
      }
      if (c > 0) {
        lb_j = -std::numeric_limits<f_t>::infinity();
      } else {
        ub_j = std::numeric_limits<f_t>::infinity();
      }
    }
    const f_t lo    = row_lo[r] - fixed;
    const f_t hi    = row_hi[r] - fixed;
    slack_col[r]    = j;
    slack_a[r]      = a;
    slack_ratio[r]  = ratio;
    slack_lo[r]     = lo;
    slack_hi[r]     = hi;
    slack_offset[r] = c != 0 ? ratio * lo : (f_t)0;
    row_lo[r] -= a * (a > 0 ? ub_j : lb_j);
    row_hi[r] -= a * (a > 0 ? lb_j : ub_j);
    v.row_changed[r] = 1;
    for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
      const i_t q = v.col_idx[k];
      if (!v.col_alive[q] || q == j) { continue; }
      col_dirty[q] = 1;
      if (c != 0) { v.col_tag[q] = COL_TOUCHED; }
    }
  });

  // The cost of a slack in an equation moves onto the other columns of its row.
  for_each_index(x, s.n_cols, [=] PSC_HD(i_t q) {
    if (v.col_tag[q] != COL_TOUCHED) { return; }
    v.col_tag[q] = COL_NONE;
    f_t c        = cost[q];
    for (i_t k = v.col_start[q]; k < v.col_start[q + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r] || v.row_tag[r] != ROW_SLACK || slack_col[r] == q) { continue; }
      c -= slack_ratio[r] * v.cval[k];
    }
    cost[q] = c;
  });
  s.obj_offset += blocked_sum<X, i_t, f_t>(x, n_rows, [=] PSC_HD(i_t r) -> f_t {
    return v.row_tag[r] == ROW_SLACK ? slack_offset[r] : (f_t)0;
  });

  // The records: the row, the column, the entry, the cost, the sides and bounds as they were,
  // and the other entries of the row, from which the postsolve gets the value of the column.
  const i_t base = s.n_slk_rec;
  i_t* rec_row   = s.rec_slk_row.data();
  copy_index_if(x, n_rows, rec_row + base, [=] PSC_HD(i_t r) { return v.row_tag[r] == ROW_SLACK; });
  auto lengths = x.template make<i_t>((size_t)count + 1);
  i_t* ln      = lengths.data();
  for_each_index(x, count + 1, [=] PSC_HD(i_t i) {
    i_t n = 0;
    if (i < count) {
      const i_t r = rec_row[base + i];
      for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
        const i_t q = v.col_idx[k];
        n += v.col_alive[q] && q != slack_col[r];
      }
    }
    ln[i] = n;
  });
  const i_t total = lengths_to_starts<X, i_t>(x, lengths);
  reserve_arena(s, total);
  const i_t at   = s.arena_size;
  i_t* arena_idx = s.arena_row.data();
  f_t* arena_val = s.arena_val.data();
  i_t* rec_col   = s.rec_slk_col.data();
  f_t* rec_a     = s.rec_slk_a.data();
  f_t* rec_cost  = s.rec_slk_cost.data();
  f_t* rec_lo    = s.rec_slk_lo.data();
  f_t* rec_hi    = s.rec_slk_hi.data();
  f_t* rec_lb    = s.rec_slk_lb.data();
  f_t* rec_ub    = s.rec_slk_ub.data();
  i_t* rec_begin = s.rec_slk_begin.data();
  i_t* rec_end   = s.rec_slk_end.data();
  for_each_index(x, count, [=] PSC_HD(i_t i) {
    const i_t r         = rec_row[base + i];
    const i_t j         = slack_col[r];
    rec_col[base + i]   = j;
    rec_a[base + i]     = slack_a[r];
    rec_cost[base + i]  = cost[j];
    rec_lo[base + i]    = slack_lo[r];
    rec_hi[base + i]    = slack_hi[r];
    rec_lb[base + i]    = v.lb[j];
    rec_ub[base + i]    = v.ub[j];
    i_t pos             = at + ln[i];
    rec_begin[base + i] = pos;
    for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
      const i_t q = v.col_idx[k];
      if (!v.col_alive[q] || q == j) { continue; }
      arena_idx[pos] = q;
      arena_val[pos] = v.val[k];
      ++pos;
    }
    rec_end[base + i] = pos;
  });
  s.arena_size += total;

  // The columns leave. A slack column that was not taken by its row stays for a later round.
  for_each_index(x, count, [=] PSC_HD(i_t i) {
    const i_t r    = rec_row[base + i];
    const i_t j    = slack_col[r];
    v.col_alive[j] = 0;
    v.col_value[j] = 0;
    cost[j]        = 0;
    v.row_tag[r]   = ROW_NONE;
  });
  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    if (v.col_tag[j] != COL_SLACK) { return; }
    v.col_tag[j] = COL_NONE;
    if (v.col_alive[j]) { col_dirty[j] = 1; }
  });
  s.n_slk_rec += count;
  typename postsolve_t<i_t, f_t>::layer_t layer{};
  layer.slk_begin = base;
  layer.slk_end   = base + count;
  s.layers.push_back(layer);

  stats.slack_columns += count;
  return count;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
