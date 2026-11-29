#!/usr/bin/env python3
"""instrument.py <engine tree (a copy of gpu_presolve)>

Adds trace output to a scratch copy of the engine of 20f600536. Nothing else changes: every
inserted statement is a TRI(...) print behind the environment variable GPRS_TRACE, or a call of
a function that only reads the state. The trace goes to stderr.
"""
import sys, pathlib

tree = pathlib.Path(sys.argv[1])


def patch(rel, pairs):
    p = tree / rel
    s = p.read_text()
    for old, new in pairs:
        if s.count(old) != 1:
            raise SystemExit(f"{rel}: anchor found {s.count(old)} times:\n{old}")
        s = s.replace(old, new)
    p.write_text(s)


# ---- the macro ----
patch("include/gprs/numerics.hpp", [(
    "#include <limits>\n",
    "#include <limits>\n#include <cstdio>\n#include <cstdlib>\n\n"
    "namespace gprs {\ninline bool tri_on()\n{\n  static int on = std::getenv(\"GPRS_TRACE\") ? 1 : 0;\n"
    "  return on != 0;\n}\n}  // namespace gprs\n"
    "#define TRI(...) do { if (::gprs::tri_on()) { std::fprintf(stderr, __VA_ARGS__); } } while (0)\n",
)])

D = "%.17g (%a)"

# ---- state mutators ----
patch("src/state_ops.cpp", [
    ("  double old     = col_lower[col];\n  col_lower[col] = lower;\n",
     f"  double old     = col_lower[col];\n  TRI(\"      set_col_lower x%d: {D} -> {D}\\n\", col, old, old, lower, lower);\n  col_lower[col] = lower;\n"),
    ("  double old     = col_upper[col];\n  col_upper[col] = upper;\n",
     f"  double old     = col_upper[col];\n  TRI(\"      set_col_upper x%d: {D} -> {D}\\n\", col, old, old, upper, upper);\n  col_upper[col] = upper;\n"),
    ("  double lower    = col_lower[col];\n  double upper    = col_upper[col];\n  col_lower[col]  = value;\n",
     f"  double lower    = col_lower[col];\n  double upper    = col_upper[col];\n"
     f"  TRI(\"      fix_col x%d = {D}; bounds were [%.17g, %.17g], cost %.17g\\n\", col, value, value, lower, upper, cost[col]);\n"
     "  col_lower[col]  = value;\n"),
    ("  col_status[col] = col_status_t::removed;\n  --live_cols;\n}\n",
     "  col_status[col] = col_status_t::removed;\n  --live_cols;\n  TRI(\"      remove_col x%d\\n\", col);\n}\n"),
    ("  gprs_assert(std::isfinite(value));\n  cost[col] = value;\n",
     f"  gprs_assert(std::isfinite(value));\n  TRI(\"      set_cost x%d: {D} -> {D}\\n\", col, cost[col], cost[col], value, value);\n  cost[col] = value;\n"),
    ("  dd_add_product(objective_offset, a, b);\n}\n",
     f"  dd_add_product(objective_offset, a, b);\n"
     f"  TRI(\"      objective_offset += {D} * {D}: now hi {D} lo {D}\\n\", a, a, b, b, objective_offset.hi, objective_offset.hi, objective_offset.lo, objective_offset.lo);\n}}\n"),
    ("void state_t::delete_row(int32_t row)\n{\n  gprs_assert(row_alive[row]);\n",
     f"void state_t::delete_row(int32_t row)\n{{\n  gprs_assert(row_alive[row]);\n"
     f"  TRI(\"      delete_row r%d: sides [{D}, {D}]\\n\", row, row_lower[row], row_lower[row], row_upper[row], row_upper[row]);\n"),
    ("  bool is_finite  = lower > -inf;\n  row_lower[row]  = lower;\n",
     f"  bool is_finite  = lower > -inf;\n  TRI(\"      set_row_lower r%d: {D} -> {D}\\n\", row, row_lower[row], row_lower[row], lower, lower);\n  row_lower[row]  = lower;\n"),
    ("  bool is_finite  = upper < inf;\n  row_upper[row]  = upper;\n",
     f"  bool is_finite  = upper < inf;\n  TRI(\"      set_row_upper r%d: {D} -> {D}\\n\", row, row_upper[row], row_upper[row], upper, upper);\n  row_upper[row]  = upper;\n"),
    ("  bool ordered = row_lower[row] <= row_upper[row];\n  if (row_lower[row] > -inf) {\n    row_lower[row] = shifted_side(row_lower[row], a, b);\n",
     f"  bool ordered = row_lower[row] <= row_upper[row];\n  double tri_lower = row_lower[row], tri_upper = row_upper[row];\n"
     "  if (row_lower[row] > -inf) {\n    row_lower[row] = shifted_side(row_lower[row], a, b);\n"),
    ("  gprs_assert(!ordered || row_lower[row] <= row_upper[row]);\n  ++row_version[row];\n  row_frontier.push(row_event::side, row);\n}\n",
     "  gprs_assert(!ordered || row_lower[row] <= row_upper[row]);\n"
     f"  TRI(\"      shift_row_sides r%d by -({D}) * ({D}): lower {D} -> {D}, upper {D} -> {D}\\n\", row, a, a, b, b,\n"
     "      tri_lower, tri_lower, row_lower[row], row_lower[row], tri_upper, tri_upper, row_upper[row], row_upper[row]);\n"
     "  ++row_version[row];\n  row_frontier.push(row_event::side, row);\n}\n"),
    ("  gprs_assert(factor > 0 && factor < inf);\n",
     f"  gprs_assert(factor > 0 && factor < inf);\n  TRI(\"      scale_row r%d by {D} integral %d\\n\", row, factor, factor, (int)integral);\n"),
    ("  double old = csr.value[row_slot];\n  remove_entry_terms(*this, row, row_slot, old, col_lower[col], col_upper[col]);\n  change_locks(*this, row, col, old, -1);\n  csr.value[row_slot]           = value;\n",
     f"  double old = csr.value[row_slot];\n  TRI(\"      set_coefficient r%d x%d: {D} -> {D}\\n\", row, col, old, old, value, value);\n"
     "  remove_entry_terms(*this, row, row_slot, old, col_lower[col], col_upper[col]);\n  change_locks(*this, row, col, old, -1);\n  csr.value[row_slot]           = value;\n"),
    ("  double a = csr.value[row_slot];\n  remove_entry_terms(*this, row, row_slot, a, col_lower[col], col_upper[col]);\n",
     f"  double a = csr.value[row_slot];\n  TRI(\"      delete_entry r%d x%d (was {D})\\n\", row, col, a, a);\n"
     "  remove_entry_terms(*this, row, row_slot, a, col_lower[col], col_upper[col]);\n"),
    ("  double old = csr.value[row_slot];\n  remove_entry_terms(*this, row, row_slot, old, col_lower[from], col_upper[from]);\n",
     f"  double old = csr.value[row_slot];\n  TRI(\"      move_entry r%d: x%d ({D}) becomes x%d ({D})\\n\", row, from, old, old, col, value, value);\n"
     "  remove_entry_terms(*this, row, row_slot, old, col_lower[from], col_upper[from]);\n"),
    ("  gprs_assert(!is_integer(col) && row_alive[row] && !std::isnan(lower));\n",
     f"  gprs_assert(!is_integer(col) && row_alive[row] && !std::isnan(lower));\n  TRI(\"      record_implied_lower x%d >= {D} from r%d\\n\", col, lower, lower, row);\n"),
    ("  gprs_assert(!is_integer(col) && row_alive[row] && !std::isnan(upper));\n",
     f"  gprs_assert(!is_integer(col) && row_alive[row] && !std::isnan(upper));\n  TRI(\"      record_implied_upper x%d <= {D} from r%d\\n\", col, upper, upper, row);\n"),
])

patch("src/state_storage.cpp", [
    ("    double moved = dd_residual(*side, fixed_terms);\n    gprs_assert(std::isfinite(moved));\n",
     "    double moved = dd_residual(*side, fixed_terms);\n    gprs_assert(std::isfinite(moved));\n"
     f"    TRI(\"      move_fixed_terms r%d: side {D} less fixed terms (hi {D} lo {D}) = {D}\\n\", row, *side, *side, fixed_terms.hi, fixed_terms.hi, fixed_terms.lo, fixed_terms.lo, moved, moved);\n"),
    ("void state_t::rebuild()\n{\n", "void state_t::rebuild()\n{\n  TRI(\"    rebuild\\n\");\n"),
    ("void state_t::absorb_fixed_terms()\n{\n", "void state_t::absorb_fixed_terms()\n{\n  TRI(\"    absorb_fixed_terms\\n\");\n"),
    # the extraction reads the fixed terms out of the sides without changing the state
    ("        if (lower > -inf) { lower = dd_residual(lower, fixed_terms); }\n        if (upper < inf) { upper = dd_residual(upper, fixed_terms); }\n",
     "        double tri_l = lower, tri_u = upper;\n"
     "        if (lower > -inf) { lower = dd_residual(lower, fixed_terms); }\n        if (upper < inf) { upper = dd_residual(upper, fixed_terms); }\n"
     f"        TRI(\"    reduced_model r%d: sides [{D}, {D}] less fixed terms (hi {D} lo {D}) = [{D}, {D}]\\n\", i, tri_l, tri_l, tri_u, tri_u, fixed_terms.hi, fixed_terms.hi, fixed_terms.lo, fixed_terms.lo, lower, lower, upper, upper);\n"),
])

# ---- the driver: every call, the state after it ----
dump = r'''
// Trace only: the state as it is, read and not changed.
inline void tri_dump(const state_t& st, const char* when)
{
  if (!tri_on()) { return; }
  std::fprintf(stderr, "  STATE %s: live rows %d, live cols %d, free nnz %lld, fixed nnz %lld, offset hi %.17g lo %.17g\n",
               when, st.live_rows, st.live_cols, (long long)st.free_nnz(), (long long)st.fixed_nnz,
               st.objective_offset.hi, st.objective_offset.lo);
  for (int32_t i = 0; i < st.nrows; ++i) {
    if (!st.row_alive[i]) { std::fprintf(stderr, "    r%d deleted\n", i); continue; }
    std::fprintf(stderr, "    r%d: %.17g (%a) <=", i, st.row_lower[i], st.row_lower[i]);
    for (int64_t e = st.csr.begin(i); e < st.csr.end(i); ++e) {
      if (!st.csr.live(e)) { continue; }
      int32_t j = st.csr.index[e];
      const char* tag = st.col_status[j] == col_status_t::fixed ? "[fixed]" : "";
      std::fprintf(stderr, " %+.17g (%a) x%d%s", st.csr.value[e], st.csr.value[e], j, tag);
    }
    std::fprintf(stderr, " <= %.17g (%a)   | free size %d, min act %.17g (inf %d), max act %.17g (inf %d)\n",
                 st.row_upper[i], st.row_upper[i], st.row_free_size[i], st.min_activity(i),
                 st.min_act.inf_count[i], st.max_activity(i), st.max_act.inf_count[i]);
  }
  for (int32_t j = 0; j < st.ncols; ++j) {
    const char* status = st.col_status[j] == col_status_t::live ? "live"
                         : st.col_status[j] == col_status_t::fixed ? "fixed" : "removed";
    std::fprintf(stderr, "    x%d %s %s: [%.17g (%a), %.17g (%a)] cost %.17g (%a)", j, status,
                 st.is_integer(j) ? "int" : "cont", st.col_lower[j], st.col_lower[j], st.col_upper[j],
                 st.col_upper[j], st.cost[j], st.cost[j]);
    if (st.implied_lower_row[j] >= 0) { std::fprintf(stderr, " implied lower %.17g from r%d%s", st.implied_lower[j], st.implied_lower_row[j], st.implied_lower_valid(j) ? "" : " (void)"); }
    if (st.implied_upper_row[j] >= 0) { std::fprintf(stderr, " implied upper %.17g from r%d%s", st.implied_upper[j], st.implied_upper_row[j], st.implied_upper_valid(j) ? "" : " (void)"); }
    std::fprintf(stderr, "\n");
  }
}
'''
patch("src/presolve.cpp", [
    ("// The start step of presolve(). False when a row or a column admits no value.\n",
     dump + "\n// The start step of presolve(). False when a row or a column admits no value.\n"),
    ("    if (!active(rule) || !pending(rule)) { return true; }\n    if (seconds_since(start) >= opt.time_limit) {\n",
     "    if (!active(rule) || !pending(rule)) {\n"
     "      TRI(\"  round %d: %s not called (%s)\\n\", result.rounds, rule_name(rule), !active(rule) ? \"switched off\" : \"empty list\");\n"
     "      return true;\n    }\n"
     "    TRI(\"  round %d: CALL %s\\n\", result.rounds, rule_name(rule));\n"
     "    if (seconds_since(start) >= opt.time_limit) {\n"),
    ("    rule_result_t r                  = family.run(st, budget, result.postsolve, opt);\n",
     "    rule_result_t r                  = family.run(st, budget, result.postsolve, opt);\n"
     "    TRI(\"  round %d: %s returned findings %lld records %lld outcome %d stopped %d limited %d\\n\", result.rounds, rule_name(rule),\n"
     "        (long long)r.findings, (long long)r.records, (int)r.outcome, (int)r.stopped, (int)r.limited);\n"
     "    if (r.findings > 0) { tri_dump(st, rule_name(rule)); }\n"),
    ("        st.fixed_terms_absorbable()) {\n      st.rebuild();\n      ++result.rebuilds;\n",
     "        st.fixed_terms_absorbable()) {\n      TRI(\"  end of phase: rebuild\\n\");\n      st.rebuild();\n      ++result.rebuilds;\n      tri_dump(st, \"after rebuild\");\n"),
    ("    bool feasible                    = start_step(st, result.postsolve);\n",
     "    tri_dump(st, \"input\");\n    TRI(\"START STEP\\n\");\n"
     "    bool feasible                    = start_step(st, result.postsolve);\n    tri_dump(st, \"after the start step\");\n"),
    ("      rule_result_t r = propagation.make_explicit(st, result.postsolve, opt);\n",
     "      TRI(\"MAKE EXPLICIT\\n\");\n      rule_result_t r = propagation.make_explicit(st, result.postsolve, opt);\n"
     "      TRI(\"  make_explicit findings %lld\\n\", (long long)r.findings);\n      if (r.findings > 0) { tri_dump(st, \"make_explicit\"); }\n"),
    ("      absorb_fixed_terms();\n      renewed = cascade_pending() || waiting(rule::parallel_rows) || column_rules_waiting();\n",
     "      TRI(\"ABSORB FIXED TERMS (settled, a row holds a fixed term, a reading family is on)\\n\");\n"
     "      absorb_fixed_terms();\n      tri_dump(st, \"after absorb_fixed_terms\");\n"
     "      renewed = cascade_pending() || waiting(rule::parallel_rows) || column_rules_waiting();\n"),
    ("    if (opt.enabled[rule::row_rules]) {\n      if (result.fixed_point) {\n",
     "    TRI(\"END OF ROUNDS: settled %d limited %d fixed_terms_matter %d absorbable %d fixed_point %d row_rules on %d\\n\", (int)settled, (int)limited,\n"
     "        (int)fixed_terms_matter(), (int)st.fixed_terms_absorbable(), (int)result.fixed_point, (int)opt.enabled[rule::row_rules]);\n"
     "    if (opt.enabled[rule::row_rules]) {\n      if (result.fixed_point) {\n"),
    ("    result.reduced = reduced_model(st, result.postsolve.row_origin, result.postsolve.col_origin);\n",
     "    tri_dump(st, \"before the extraction\");\n    TRI(\"EXTRACTION (reduced_model)\\n\");\n"
     "    result.reduced = reduced_model(st, result.postsolve.row_origin, result.postsolve.col_origin);\n"),
    ("      ++result.rounds;\n      result.explicit_rounds += explicit_bounds;\n",
     "      ++result.rounds;\n      TRI(\"ROUND %d\\n\", result.rounds);\n      result.explicit_rounds += explicit_bounds;\n"),
])

# ---- the alias batch ----
patch("src/alias_apply.hpp", [
    ("  double lower = (st.col_lower[map.col] - map.offset) / map.scale;\n  double upper = (st.col_upper[map.col] - map.offset) / map.scale;\n  if (map.scale < 0) { std::swap(lower, upper); }\n",
     "  double lower = (st.col_lower[map.col] - map.offset) / map.scale;\n  double upper = (st.col_upper[map.col] - map.offset) / map.scale;\n  if (map.scale < 0) { std::swap(lower, upper); }\n"
     f"  TRI(\"    transfer_bounds x%d [%.17g, %.17g] -> root x%d (%s): raw [{D}, {D}], root bounds [%.17g, %.17g]\\n\", map.col, st.col_lower[map.col], st.col_upper[map.col], root,\n"
     "      st.is_integer(root) ? \"int\" : \"cont\", lower, lower, upper, upper, st.col_lower[root], st.col_upper[root]);\n"),
    ("    if (std::isfinite(upper)) { upper = std::floor(upper + slack + error * std::fabs(upper)); }\n  }\n",
     "    if (std::isfinite(upper)) { upper = std::floor(upper + slack + error * std::fabs(upper)); }\n"
     f"    TRI(\"    transfer_bounds: integer root, slack {D}: rounded [%.17g, %.17g]\\n\", slack, slack, lower, upper);\n  }}\n"),
    ("    double a     = st.csc.value[p];\n    double moved = a * map.scale;\n",
     "    double a     = st.csc.value[p];\n    double moved = a * map.scale;\n"
     f"    TRI(\"    substitute x%d in r%d: a {D}, moved = a * scale = {D}\\n\", col, row, a, a, moved, moved);\n"),
    ("    double old = st.csr.value[at];\n    double sum = old + moved;\n",
     "    double old = st.csr.value[at];\n    double sum = old + moved;\n"
     f"    TRI(\"    substitute: root entry {D} + moved = {D}; cancellation limit {D}\\n\", old, old, sum, sum, tol.cancellation * (std::fabs(old) + std::fabs(moved)), tol.cancellation * (std::fabs(old) + std::fabs(moved)));\n"),
    ("    double moved = cost * map.scale;\n    double old   = st.cost[root];\n    double sum   = old + moved;\n",
     "    double moved = cost * map.scale;\n    double old   = st.cost[root];\n    double sum   = old + moved;\n"
     f"    TRI(\"    substitute cost: cost {D} * scale = {D}; root cost {D} + it = {D}\\n\", cost, cost, moved, moved, old, old, sum, sum);\n"),
    ("  batch.forest.freeze(st, batch.maps);\n",
     "  batch.forest.freeze(st, batch.maps);\n"
     "  for (const alias_edge_t& edge : batch.forest.edges) {\n"
     f"    TRI(\"    edge r%d: {D} x%d + {D} x%d = {D}\\n\", edge.row, edge.a, edge.a, edge.col_a, edge.b, edge.b, edge.col_b, edge.rhs, edge.rhs);\n  }}\n"
     "  for (const alias_map_t& map : batch.maps) {\n"
     f"    TRI(\"    map x%d = {D} * x%d + {D}  (row r%d)\\n\", map.col, map.scale, map.scale, map.root, map.offset, map.offset, map.row);\n  }}\n"),
    ("        double value = map.scale * st.col_lower[root] + map.offset;\n",
     "        double value = map.scale * st.col_lower[root] + map.offset;\n"
     f"        TRI(\"    root x%d is fixed at %.17g: x%d = scale * root + offset = {D}, bounds [%.17g, %.17g]\\n\", root, st.col_lower[root], map.col, value, value, lower, upper);\n"),
])

patch("src/rules_doubleton.cpp", [
    ("  edge.rhs = dd_residual(st.row_upper[row], fixed_terms);\n",
     "  edge.rhs = dd_residual(st.row_upper[row], fixed_terms);\n"
     f"  TRI(\"    read_edge r%d: side {D} less fixed terms (hi {D} lo {D}) = rhs {D}\\n\", row, st.row_upper[row], st.row_upper[row], fixed_terms.hi, fixed_terms.hi, fixed_terms.lo, fixed_terms.lo, edge.rhs, edge.rhs);\n"),
])

# ---- bound propagation: every candidate that it acts on ----
patch("src/rules_propagation.cpp", [
    ("  int32_t col   = st.csr.index[e];\n  bool is_upper = (st.csr.value[e] > 0) == upper_side;\n  bool pending  = false;\n  double bound  = k.bound;\n",
     "  int32_t col   = st.csr.index[e];\n  bool is_upper = (st.csr.value[e] > 0) == upper_side;\n  bool pending  = false;\n  double bound  = k.bound;\n"
     f"  TRI(\"    candidate r%d (%s side {D}) x%d %s: (side - rest) / a, rest hi {D} lo {D}, a {D}: {D}; bounds [%.17g, %.17g]\\n\", row, upper_side ? \"upper\" : \"lower\", k.side, k.side, col,\n"
     "      is_upper ? \"<=\" : \">=\", k.rest.hi, k.rest.hi, k.rest.lo, k.rest.lo, k.a, k.a, k.bound, k.bound, st.col_lower[col], st.col_upper[col]);\n"),
    ("  double rounding       = st.is_integer(col) ? bound_rounding(bound) : 0.;\n",
     "  double rounding       = st.is_integer(col) ? bound_rounding(bound) : 0.;\n"
     f"  TRI(\"    propagate x%d %s {D} (rounding allowance {D})\\n\", col, is_upper ? \"<=\" : \">=\", bound, bound, rounding, rounding);\n"),
])

print("instrumented", tree)
