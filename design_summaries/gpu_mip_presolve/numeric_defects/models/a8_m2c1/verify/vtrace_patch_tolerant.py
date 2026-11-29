# Verifier's trace patch (own code): inserts prints into a copy of the sources. Each replacement must match exactly once.
import sys, pathlib
root = pathlib.Path(sys.argv[1])
def patch(rel, pairs, include=True):
    p = root / rel
    s = p.read_text()
    for old, new in pairs:
        if s.count(old) != 1:
            print('SKIPPED in', rel, ':', old[:60].replace(chr(10), ' '))
            continue
        s = s.replace(old, new)
    if include:
        # after the first #include line
        k = s.index('#include')
        s = s[:k] + '#include <gprs/vtrace.hpp>\n' + s[k:]
    p.write_text(s)

patch('src/presolve.cpp', [
 ("    rule_result_t r                  = family.run(st, budget, result.postsolve, opt);\n",
  "    VT(\"== round %d: %s\\n\", result.rounds, rule_name(rule));\n"
  "    rule_result_t r                  = family.run(st, budget, result.postsolve, opt);\n"
  "    VT(\"   -> findings %lld records %lld\\n\", (long long)r.findings, (long long)r.records);\n"
  "    vtrace_state(st, rule_name(rule));\n"),
 ("      rule_result_t r = propagation.make_explicit(st, result.postsolve, opt);\n",
  "      VT(\"== make_explicit\\n\");\n"
  "      rule_result_t r = propagation.make_explicit(st, result.postsolve, opt);\n"
  "      VT(\"   -> findings %lld\\n\", (long long)r.findings);\n"
  "      vtrace_state(st, \"make_explicit\");\n"),
 ("    bool feasible                    = start_step(st, result.postsolve);\n",
  "    bool feasible                    = start_step(st, result.postsolve);\n"
  "    vtrace_state(st, \"start\");\n"),
 ("      st.rebuild();\n      ++result.rebuilds;\n",
  "      st.rebuild();\n      ++result.rebuilds;\n      vtrace_state(st, \"rebuild\");\n"),
])
patch('src/rules_bounds.cpp', [
 ("  if (st.is_integer(col)) { lower = round_lower_integer(lower, st.tol); }\n",
  "  VT(\"     tighten_lower x%d asked %.17g [%a]\", col, lower, lower);\n"
  "  if (st.is_integer(col)) { lower = round_lower_integer(lower, st.tol); }\n"
  "  VT(\" -> %.17g (now [%.17g, %.17g])\\n\", lower, st.col_lower[col], st.col_upper[col]);\n"),
 ("  if (st.is_integer(col)) { upper = round_upper_integer(upper, st.tol); }\n",
  "  VT(\"     tighten_upper x%d asked %.17g [%a]\", col, upper, upper);\n"
  "  if (st.is_integer(col)) { upper = round_upper_integer(upper, st.tol); }\n"
  "  VT(\" -> %.17g (now [%.17g, %.17g])\\n\", upper, st.col_lower[col], st.col_upper[col]);\n"),
 ("  st.fix_col(col, value);\n",
  "  VT(\"     fix x%d = %.17g\\n\", col, value);\n  st.fix_col(col, value);\n"),
 ("  if (stale) { st.recompute_row_activity(row); }\n",
  "  if (stale) { VT(\"     refresh_activity row %d: summed again\\n\", row); st.recompute_row_activity(row); }\n"),
])
patch('src/rules_propagation.cpp', [
 ("  if (!candidate_of_finite_rest(st, c.tol, row, e, upper_side, k, c.guarded)) {\n    return rule_outcome_t::ok;\n  }\n",
  "  if (!candidate_of_finite_rest(st, c.tol, row, e, upper_side, k, c.guarded)) {\n"
  "    VT(\"     prop row %d x%d %s side: no candidate (guarded %d)\\n\", row, st.csr.index[e], upper_side ? \"upper\" : \"lower\", (int)c.guarded);\n"
  "    return rule_outcome_t::ok;\n  }\n"
  "  { const activity_t& va = upper_side ? st.min_act : st.max_act;\n"
  "    VT(\"     prop row %d x%d %s side: a %a side %a rest hi %a lo %a error %.6g (updates %u max_term %.6g) candidate %.17g [%a] slack %.6g\\n\", row, st.csr.index[e],\n"
  "       upper_side ? \"upper\" : \"lower\", k.a, k.side, k.rest.hi, k.rest.lo, k.error, va.updates[row], va.max_term[row], k.bound, k.bound, candidate_slack(k)); }\n"),
 ("    c.budget.spend(st.csr.used[row]);\n    st.recompute_row_activity(row);\n",
  "    c.budget.spend(st.csr.used[row]);\n    VT(\"     prop row %d: guard dropped a candidate, summed again\\n\", row);\n    st.recompute_row_activity(row);\n"),
])
patch('src/rules_tightening.cpp', [
 ("  double magnitude = d + error;\n",
  "  double magnitude = d + error;\n"
  "  VT(\"     strengthen row %d: side %a act hi %a lo %a d %.17g [%a] error %.6g (updates %u max_term %.6g) magnitude %.17g [%a]\\n\", row, side, act.hi[row], act.lo[row], d, d, error, act.updates[row], act.max_term[row], magnitude, magnitude);\n"),
 ("  double value = dd_value(new_side);\n",
  "  double value = dd_value(new_side);\n  VT(\"     strengthen row %d: new side %.17g [%a]\\n\", row, value, value);\n"),
])
patch('src/alias_apply.hpp', [
 ("  if (map.scale < 0) { std::swap(lower, upper); }\n",
  "  if (map.scale < 0) { std::swap(lower, upper); }\n"
  "  VT(\"     alias x%d = %a x%d + %a (row %d): transfer bounds of x%d [%a, %a] -> root raw [%.17g, %.17g]\\n\", map.col, map.scale, map.root, map.offset, map.row, map.col, st.col_lower[map.col], st.col_upper[map.col], lower, upper);\n"),
 ("    double sum = old + moved;\n    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) {\n      st.delete_entry(at);\n",
  "    double sum = old + moved;\n"
  "    VT(\"     substitute in row %d: old %a moved %a sum %.17g [%a]; test |sum| <= %.6g: %s; sides now [%.17g, %.17g [%a]]\\n\", row, old, moved, sum, sum, tol.cancellation * (std::fabs(old) + std::fabs(moved)),\n"
  "       std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved)) ? \"dropped\" : \"kept\", st.row_lower[row], st.row_upper[row], st.row_upper[row]);\n"
  "    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) {\n      st.delete_entry(at);\n"),
])
patch('src/rules_rows.cpp', [
 ("  if (upper_redundant && lower_redundant) {\n",
  "  VT(\"     row_rules row %d: upper_gap %.17g lower_gap %.17g min_error %.6g max_error %.6g redundant %d %d\\n\", row, upper_gap, lower_gap, min_error, max_error, (int)upper_redundant, (int)lower_redundant);\n"
  "  if (upper_redundant && lower_redundant) {\n"),
 ("  st.delete_row(row);\n  c.finding();\n  return rule_outcome_t::ok;\n}\n\nrule_outcome_t singleton_row",
  "  VT(\"     row_rules row %d: empty row deleted (value %.17g, sides [%.17g, %.17g])\\n\", row, value, st.row_lower[row], st.row_upper[row]);\n"
  "  st.delete_row(row);\n  c.finding();\n  return rule_outcome_t::ok;\n}\n\nrule_outcome_t singleton_row"),
])
patch('src/rules_dual_fixing.cpp', [], include=False)
print('patched')
