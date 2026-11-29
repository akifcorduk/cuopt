#!/usr/bin/env python3
"""The verifier's own trace prints (VTRACE=1) in a copy of the engine sources.
usage: vtrace_patch.py <gpu_presolve tree>.  Every edit is one exact anchor; a missing anchor stops the script."""
import sys, pathlib
root = pathlib.Path(sys.argv[1])

def edit(rel, anchor, new, count=1, before=False):
    p = root / rel
    s = p.read_text()
    n = s.count(anchor)
    if n != count:
        sys.exit(f"{rel}: anchor found {n} times, expected {count}: {anchor!r}")
    s = s.replace(anchor, (new + anchor) if before else (anchor + new))
    p.write_text(s)

# the switch
edit("include/gprs/numerics.hpp", "#include <limits>\n",
     "#include <cstdio>\n#include <cstdlib>\n"
     "namespace gprs { inline bool vtrace_on() { static int on = std::getenv(\"VTRACE\") ? 1 : 0; return on != 0; } }\n"
     "#define VTRACE(...) do { if (::gprs::vtrace_on()) { std::fprintf(stderr, __VA_ARGS__); } } while (0)\n")

# row rules
edit("src/rules_rows.cpp", "  double value = dd_value(constant);\n",
     "  VTRACE(\"[rows] empty row %d: constant %.17g (%a), sides %.17g %.17g\\n\", row, value, value, st.row_lower[row], st.row_upper[row]);\n")
edit("src/rules_rows.cpp", "  st.delete_row(row);\n  c.finding();\n  bound_change_t change = tighten_lower(st, c.ps, col, lower);\n",
     "  VTRACE(\"[rows] singleton row %d: col %d a %.17g bounds from the row %.17g (%a) .. %.17g (%a)\\n\", row, col, a, lower, lower, upper, upper);\n", before=True)
edit("src/rules_rows.cpp", "  if (!forcing(c.tol, entries, gap, error, at_minimum)) { return false; }\n",
     "  VTRACE(\"[rows] forcing row %d at %s: gap %.17g (%a) error %.3g\\n\", row, at_minimum ? \"minimum\" : \"maximum\", gap, gap, error);\n")
edit("src/rules_rows.cpp", "  if (upper_redundant && lower_redundant) {\n",
     "    VTRACE(\"[rows] redundant row %d: sides %.17g %.17g, activity %.17g .. %.17g\\n\", row, lower, upper, min_finite ? st.min_activity(row) : -inf, max_finite ? st.max_activity(row) : inf);\n")
edit("src/rules_rows.cpp", "  if (upper_gap < -(feas + min_error) || lower_gap > feas + max_error) {\n",
     "    VTRACE(\"[rows] infeasible row %d: upper_gap %.17g lower_gap %.17g\\n\", row, upper_gap, lower_gap);\n")
edit("src/rules_rows.cpp", "  double min_error = st.min_activity_error(row);\n",
     "  VTRACE(\"[rows] visit row %d free %d: sides %.17g (%a) %.17g (%a)\\n\", row, st.row_free_size[row], lower, lower, upper, upper);\n", before=True)

# bounds
edit("src/rules_bounds.cpp", "  if (!(lower > st.col_lower[col])) { return {}; }\n",
     "  VTRACE(\"[bound] lower of col %d: %.17g -> %.17g (%a), upper %.17g\\n\", col, st.col_lower[col], lower, lower, st.col_upper[col]);\n")
edit("src/rules_bounds.cpp", "  if (!(upper < st.col_upper[col])) { return {}; }\n",
     "  VTRACE(\"[bound] upper of col %d: %.17g -> %.17g (%a), lower %.17g\\n\", col, st.col_upper[col], upper, upper, st.col_lower[col]);\n")
edit("src/rules_bounds.cpp", "  st.fix_col(col, value);\n",
     "  VTRACE(\"[bound] fix col %d = %.17g (%a)\\n\", col, value, value);\n", before=True)

# side shift
edit("src/state_ops.cpp", "  bool ordered = row_lower[row] <= row_upper[row];\n",
     "  VTRACE(\"[shift] row %d: sides %.17g (%a) %.17g (%a) minus %.17g (%a) * %.17g (%a)\\n\", row, row_lower[row], row_lower[row], row_upper[row], row_upper[row], a, a, b, b);\n")
edit("src/state_ops.cpp", "  gprs_assert(!ordered || row_lower[row] <= row_upper[row]);\n  ++row_version[row];\n",
     "  VTRACE(\"[shift] row %d: new sides %.17g (%a) %.17g (%a)\\n\", row, row_lower[row], row_lower[row], row_upper[row], row_upper[row]);\n", before=True)

# aliases
edit("src/alias_apply.hpp", "  batch.forest.freeze(st, batch.maps);\n",
     "  for (const alias_edge_t& e : batch.forest.edges) { VTRACE(\"[alias] edge row %d: %.17g x%d + %.17g x%d = %.17g (%a)\\n\", e.row, e.a, e.col_a, e.b, e.col_b, e.rhs, e.rhs); }\n"
     "  for (const alias_map_t& m : batch.maps) { VTRACE(\"[alias] map x%d = %.17g (%a) * x%d + %.17g (%a), row %d\\n\", m.col, m.scale, m.scale, m.root, m.offset, m.offset, m.row); }\n")
edit("src/alias_apply.hpp", "  if (lower > -inf) {\n    if (st.is_live(root)) {\n",
     "  VTRACE(\"[alias] transfer to root x%d: %.17g (%a) .. %.17g (%a); root has %.17g .. %.17g\\n\", root, lower, lower, upper, upper, st.col_lower[root], st.col_upper[root]);\n", before=True)
edit("src/alias_apply.hpp", "    double moved = a * map.scale;\n    if (map.offset != 0.) { st.shift_row_sides(row, a, map.offset); }\n",
     "    VTRACE(\"[alias] substitute x%d in row %d: a %.17g (%a), a * scale %.17g (%a)\\n\", col, row, a, a, moved, moved);\n")
edit("src/alias_apply.hpp", "    st.set_cost(root, sum);\n",
     "    VTRACE(\"[alias] cost of root x%d: %.17g + %.17g * scale = %.17g (%a)\\n\", root, old, cost, sum, sum);\n")

# the driver
edit("src/presolve.cpp", "    rule_result_t r                  = family.run(st, budget, result.postsolve, opt);\n",
     "    VTRACE(\"[call] round %d %s: findings %lld stopped %d limited %d outcome %d\\n\", result.rounds, rule_name(rule), (long long)r.findings, (int)r.stopped, (int)r.limited, (int)r.outcome);\n")
edit("src/presolve.cpp", "  void end_phase()\n  {\n",
     "    bool vt_rebuild = (st.dead_fraction() > opt.rebuild_dead_fraction || st.fixed_nnz > opt.rebuild_fixed_fraction * st.live_nnz) && st.fixed_terms_absorbable();\n"
     "    VTRACE(\"[phase] end of phase, rebuild %d\\n\", (int)vt_rebuild);\n")
edit("src/presolve.cpp", "    record_phase();\n    result.seconds_storage += seconds_since(begin);\n  }\n",
     "    vdump(\"after end_phase\");\n", before=True)
edit("src/presolve.cpp", "  bool cascade_pending() const\n",
     "  void vdump(const char* where)\n  {\n"
     "    if (!vtrace_on()) { return; }\n"
     "    std::fprintf(stderr, \"[state] %s: live rows %d cols %d, offset %.17g (%a + %a)\\n\", where, st.live_rows, st.live_cols, st.objective_offset.hi + st.objective_offset.lo, st.objective_offset.hi, st.objective_offset.lo);\n"
     "    for (int32_t row = 0; row < st.nrows; ++row) {\n"
     "      if (!st.row_alive[row]) { continue; }\n"
     "      std::fprintf(stderr, \"[state]   row %d: %.17g (%a) <=\", row, st.row_lower[row], st.row_lower[row]);\n"
     "      for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {\n"
     "        if (!st.csr.live(e)) { continue; }\n"
     "        int32_t j = st.csr.index[e];\n"
     "        std::fprintf(stderr, \" %.17g x%d%s\", st.csr.value[e], j, st.is_live(j) ? \"\" : \"(fixed)\");\n"
     "      }\n"
     "      std::fprintf(stderr, \" <= %.17g (%a)\\n\", st.row_upper[row], st.row_upper[row]);\n"
     "    }\n"
     "    for (int32_t j = 0; j < st.ncols; ++j) {\n"
     "      if (!st.is_live(j)) { continue; }\n"
     "      std::fprintf(stderr, \"[state]   col %d %s: [%.17g, %.17g] cost %.17g (%a) implied [%.17g (%a), %.17g (%a)]\\n\", j, st.is_integer(j) ? \"int\" : \"cont\", st.col_lower[j], st.col_upper[j], st.cost[j], st.cost[j], st.implied_lower[j], st.implied_lower[j], st.implied_upper[j], st.implied_upper[j]);\n"
     "    }\n"
     "  }\n\n", before=True)
edit("src/presolve.cpp", "    rounds();\n    if (outcome != rule_outcome_t::ok) { return ended_status(outcome); }\n\n    engine_clock_t::time_point explicit_begin",
     "", count=1)
edit("src/presolve.cpp", "    engine_clock_t::time_point explicit_begin = engine_clock_t::now();\n",
     "    VTRACE(\"[rounds] ended after round %d (max_rounds %d), settled %d\\n\", result.rounds, opt.max_rounds, (int)settled);\n", before=True)
edit("src/presolve.cpp", "        rule_result_t r                  = row_rules.remove_empty_rows(st, result.postsolve, opt);\n",
     "        VTRACE(\"[extract] remove_empty_rows\\n\");\n", before=True)
edit("src/presolve.cpp", "    result.reduced = reduced_model(st, result.postsolve.row_origin, result.postsolve.col_origin);\n",
     "    VTRACE(\"[extract] fixed_point %d\\n\", (int)result.fixed_point);\n    vdump(\"before extraction\");\n", before=True)
print("patched", root)
