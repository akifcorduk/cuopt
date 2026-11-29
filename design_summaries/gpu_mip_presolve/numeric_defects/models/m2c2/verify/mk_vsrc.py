#!/usr/bin/env python3
"""mk_vsrc.py <src tree (gpu_presolve)> <out tree>

Own instrumentation of the verifier (not the triage's instrument.py):
  VTRACE=1   prints, to stderr, every family call with its findings, the state after each call
             that found something, and the arithmetic of compare / core_drift / subtract /
             shifted_side / move_fixed_terms of the parallel rows.
  VSHIFT=1   CONTROL: the side shift of a subtraction computed from the cross products
             (side * E.first - rhs * T.first) / E.first with the numerator carried as a pair
             (own formulation, not the triage's candidate A).
  VCOUNT=1   at exit: how many subtractions shifted a side, how many of those sides differ from
             the control, the largest difference in row units and divided by the smallest
             singleton coefficient of the target.
Without a variable the tree is the engine (checked by vcheck_equal.sh).
"""
import shutil
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists():
    shutil.rmtree(out)
shutil.copytree(src, out)


def edit(rel, anchor, new, where="after", count=1):
    p = out / rel
    t = p.read_text()
    assert t.count(anchor) == count, (rel, anchor, t.count(anchor))
    if where == "after":
        t = t.replace(anchor, anchor + new)
    elif where == "before":
        t = t.replace(anchor, new + anchor)
    else:
        t = t.replace(anchor, new)
    p.write_text(t)


# ---- numerics.hpp: the switches
edit("include/gprs/numerics.hpp", "#include <limits>\n", """#include <cstdio>
#include <cstdlib>

namespace gprs {
inline int v_trace()
{
  static int v = std::getenv("VTRACE") ? std::atoi(std::getenv("VTRACE")) : 0;
  return v;
}
inline int v_shift()
{
  static int v = std::getenv("VSHIFT") ? std::atoi(std::getenv("VSHIFT")) : 0;
  return v;
}
inline int v_count()
{
  static int v = std::getenv("VCOUNT") ? std::atoi(std::getenv("VCOUNT")) : 0;
  return v;
}
}  // namespace gprs
""")

# ---- state.hpp: the control's setter
edit("include/gprs/state.hpp", "  void shift_row_sides(int32_t row, double a, double b);\n",
     "  void v_set_row_sides(int32_t row, double lower, double upper);\n")

# ---- state_ops.cpp
edit("src/state_ops.cpp", """  product.hi = two_prod(a, b, product.lo);
  return dd_residual(side, product);
""", """  product.hi = two_prod(a, b, product.lo);
  double v_result = dd_residual(side, product);
  if (v_trace()) {
    double v_err;
    double v_d = two_sum(side, -product.hi, v_err);
    std::fprintf(stderr, "VT shifted_side side %.17g (%a) a %.17g (%a) b %.17g (%a) | prod hi %.17g (%a) lo %.17g (%a) | "
                 "two_sum d %.17g (%a) err %.17g (%a) | result %.17g (%a)\\n",
                 side, side, a, a, b, b, product.hi, product.hi, product.lo, product.lo, v_d, v_d, v_err, v_err,
                 v_result, v_result);
  }
  return v_result;
""", where="replace")
edit("src/state_ops.cpp", "void state_t::scale_row(int32_t row, double factor, bool integral)\n", """void state_t::v_set_row_sides(int32_t row, double lower, double upper)
{
  gprs_assert(row_alive[row]);
  if (row_lower[row] > -inf) {
    row_lower[row] = lower;
    ++side_changes;
  }
  if (row_upper[row] < inf) {
    row_upper[row] = upper;
    ++side_changes;
  }
  ++row_version[row];
  row_frontier.push(row_event::side, row);
}

""", where="before")

# ---- state_storage.cpp: move_fixed_terms
edit("src/state_storage.cpp", "    double moved = dd_residual(*side, fixed_terms);\n", """    if (v_trace()) {
      std::fprintf(stderr, "VT move_fixed_terms row %d side %.17g (%a) fixed hi %.17g (%a) lo %.17g -> %.17g (%a) two_sum error %.17g\\n",
                   row, *side, *side, fixed_terms.hi, fixed_terms.hi, fixed_terms.lo, moved, moved, error);
    }
""")

# ---- rules_parallel_rows.cpp
f = "src/rules_parallel_rows.cpp"
edit(f, """    double off = std::fabs(b - result.ratio * a);
""", """    if (v_trace()) {
      std::fprintf(stderr, "VT compare scattered row %d other row %d col %d a %.17g (%a) b %.17g (%a) ratio %.17g (%a) "
                   "off %.17g limit %.17g\\n",
                   s.self.row, other, csr.index[e], a, a, b, b, result.ratio, result.ratio, off,
                   tol.zero * std::fabs(b));
    }
""")
edit(f, """    if (difference == 0.) { continue; }
    double size = std::ldexp(""", """    if (v_trace()) {
      std::fprintf(stderr, "VT core_drift col %d of_removed %a err %a of_kept %a err %a shift %d difference %.17g\\n", col,
                   of_removed, removed_error, of_kept, kept_error, shift, difference);
    }
""", where="before")
edit(f, """  double factor           = target.first / equation.first;
""", """  if (v_trace()) {
    std::fprintf(stderr, "VT subtract equation row %d (first %.17g (%a) singles %d) target row %d (first %.17g (%a) singles %d "
                 "single_min %.17g) factor %.17g (%a)\\n",
                 equation.row, equation.first, equation.first, equation.singles, target.row, target.first,
                 target.first, target.singles, target.single_min, factor, factor);
  }
""")
edit(f, """  double lower = st.row_lower[target.row], upper = st.row_upper[target.row];
""", """  if (v_trace()) {
    std::fprintf(stderr, "VT subtract grow_equation %.17g grow_target %.17g rhs %.17g (%a) [equation side %.17g fixed hi %.17g lo %.17g] "
                 "target lower %.17g (%a) upper %.17g (%a) target fixed hi %.17g | factor*rhs %.17g limit %.17g\\n",
                 grow_equation, grow_target, rhs, rhs, st.row_upper[equation.row], equation.fixed_terms.hi,
                 equation.fixed_terms.lo, lower, lower, upper, upper, target.fixed_terms.hi, factor * rhs,
                 tol.feasibility / tol.side_error);
  }
""")
edit(f, """    if (!(drift <= drift_limit)) { return subtraction_t::left_to_the_bounds; }
""", """    if (v_trace()) { std::fprintf(stderr, "VT subtract core_drift %.17g limit %.17g skew %.17g\\n", drift, drift_limit, skew); }
""", where="before")
edit(f, """  if (factor * rhs != 0. && (lower > -inf || upper < inf)) {
    st.shift_row_sides(target.row, factor, rhs);
  }
""", """  if (v_trace()) {
    std::fprintf(stderr, "VT subtract MADE target row %d: %zu core entries deleted, shift %d\\n", target.row, slots.size(),
                 (int)(factor * rhs != 0. && (lower > -inf || upper < inf)));
  }
  if (factor * rhs != 0. && (lower > -inf || upper < inf)) {
    // CONTROL (own): side - rhs * T.first / E.first = (side * E.first - rhs * T.first) / E.first, the
    // numerator as the difference of two products read without rounding.
    auto v_control = [&](double side) {
      double e1, e2;
      double p1 = two_prod(side, equation.first, e1);
      double p2 = two_prod(rhs, target.first, e2);
      double se;
      double s  = two_sum(p1, -p2, se);
      double lo = se + (e1 - e2);
      // (s + lo) / E.first, with the remainder of the first quotient
      double q  = (s + lo) / equation.first;
      double r1 = std::fma(-q, equation.first, s) + lo;
      return q + r1 / equation.first;
    };
    double v_low = lower > -inf ? v_control(lower) : lower, v_up = upper < inf ? v_control(upper) : upper;
    if (v_shift() == 1) {
      st.v_set_row_sides(target.row, v_low, v_up);
    } else {
      st.shift_row_sides(target.row, factor, rhs);
    }
    if (v_count()) {
      struct counts_t {
        long long made = 0, differ = 0, above9 = 0, above8 = 0, zero_control = 0, zero_differ = 0;
        long long col_above9 = 0, col_above8 = 0, col_above7 = 0;
        double worst = 0., worst_col = 0.;
        ~counts_t()
        {
          std::fprintf(stderr, "VCOUNT shifted %lld | engine side differs from control %lld | by > 1e-9 %lld | by > 1e-8 %lld | "
                       "largest %.6g | control side 0: %lld, engine side not 0 there: %lld | divided by the smallest "
                       "singleton coefficient: > 1e-9 %lld, > 1e-8 %lld, > 1e-7 %lld, largest %.6g\\n",
                       made, differ, above9, above8, worst, zero_control, zero_differ, col_above9, col_above8,
                       col_above7, worst_col);
        }
      };
      static counts_t counts;
      double side = lower > -inf ? lower : upper;
      dd_t product;
      product.hi   = two_prod(factor, rhs, product.lo);
      double today = dd_residual(side, product), control = v_control(side);
      double d     = std::fabs(today - control), dc = d / target.single_min;
      ++counts.made;
      counts.differ += d != 0.;
      counts.above9 += d > 1e-9;
      counts.above8 += d > 1e-8;
      counts.worst = std::fmax(counts.worst, d);
      counts.zero_control += control == 0.;
      counts.zero_differ += control == 0. && today != 0.;
      counts.col_above9 += dc > 1e-9;
      counts.col_above8 += dc > 1e-8;
      counts.col_above7 += dc > 1e-7;
      counts.worst_col = std::fmax(counts.worst_col, dc);
    }
    if (v_trace()) {
      std::fprintf(stderr, "VT subtract new sides of row %d: lower %.17g (%a) upper %.17g (%a) | control lower %.17g (%a) upper %.17g (%a)\\n",
                   target.row, st.row_lower[target.row], st.row_lower[target.row], st.row_upper[target.row],
                   st.row_upper[target.row], v_low, v_low, v_up, v_up);
    }
  }
""", where="replace")

# ---- presolve.cpp: family calls and the state
g = "src/presolve.cpp"
edit(g, """// The start step of presolve(). False when a row or a column admits no value.
""", """void v_dump(const state_t& st, const char* title)
{
  std::fprintf(stderr, "VT STATE %s\\n", title);
  for (int32_t i = 0; i < st.nrows; ++i) {
    if (!st.row_alive[i]) { continue; }
    std::fprintf(stderr, "VT   row %d: %.17g (%a) <=", i, st.row_lower[i], st.row_lower[i]);
    for (int64_t e = st.csr.begin(i); e < st.csr.end(i); ++e) {
      if (!st.csr.live(e)) { continue; }
      int32_t j = st.csr.index[e];
      std::fprintf(stderr, " %+.17g (%a) x%d%s", st.csr.value[e], st.csr.value[e], j, st.is_live(j) ? "" : "[fixed]");
    }
    std::fprintf(stderr, " <= %.17g (%a)\\n", st.row_upper[i], st.row_upper[i]);
  }
  for (int32_t j = 0; j < st.ncols; ++j) {
    const char* s = st.col_status[j] == col_status_t::live ? "live" : st.col_status[j] == col_status_t::fixed ? "fixed" : "removed";
    std::fprintf(stderr, "VT   col %d %s %s [%.17g, %.17g] cost %.17g entries %d\\n", j, st.is_integer(j) ? "int" : "cont", s,
                 st.col_lower[j], st.col_upper[j], st.cost[j], (int)st.csc.size[j]);
  }
}

""", where="before")
edit(g, """    rule_result_t r                  = family.run(st, budget, result.postsolve, opt);
""", """    if (v_trace()) {
      std::fprintf(stderr, "VT CALL round %d %s: findings %lld outcome %d stopped %d limited %d\\n", result.rounds,
                   rule_name(rule), (long long)r.findings, (int)r.outcome, (int)r.stopped, (int)r.limited);
      if (r.findings > 0 || v_trace() > 1) { v_dump(st, rule_name(rule)); }
    }
""")
edit(g, """      st.rebuild();
      ++result.rebuilds;
    } else {""", """      st.rebuild();
      ++result.rebuilds;
      if (v_trace()) { v_dump(st, "after a rebuild at the end of a phase"); }
    } else {""", where="replace")
edit(g, """    bool feasible                    = start_step(st, result.postsolve);
""", """    if (v_trace()) { v_dump(st, "after the start step"); }
""")
edit(g, """        rule_result_t r                  = row_rules.remove_empty_rows(st, result.postsolve, opt);
""", """        if (v_trace()) { std::fprintf(stderr, "VT remove_empty_rows at extraction: findings %lld\\n", (long long)r.findings); }
""")
edit(g, """    engine_clock_t::time_point finish_begin = engine_clock_t::now();
""", """    if (v_trace()) {
      std::fprintf(stderr, "VT END rounds %d fixed_point %d settled %d limited %d\\n", result.rounds, (int)result.fixed_point,
                   (int)settled, (int)limited);
      v_dump(st, "before the extraction");
    }
""", where="before")
print("wrote", out)
