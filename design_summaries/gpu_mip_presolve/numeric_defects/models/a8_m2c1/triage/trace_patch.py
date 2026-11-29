# trace_patch.py <tree>: instruments a COPY of the engine tree (never the repository) so that
# every mutating operation of state_t prints one line to stderr when gprs::trace_on is set, and
# presolve.cpp calls gprs::trace_hook(name, st, ps, findings) after every step. Arithmetic is not
# touched: the driver checks that the traced result has the hash of the untraced engine.
import re, sys
tree = sys.argv[1]

def patch(path, fn):
    text = open(path).read()
    new = fn(text)
    if new == text:
        raise SystemExit("trace_patch: nothing changed in " + path)
    open(path, "w").write(new)

def after_once(text, needle, add):
    n = text.count(needle)
    if n != 1:
        raise SystemExit("trace_patch: %d matches of %r" % (n, needle))
    return text.replace(needle, needle + add)

DECL = """
#include <cstdio>
namespace gprs {
extern bool trace_on;
}
#define GTRACE(...) do { if (gprs::trace_on) { std::fprintf(stderr, "    op " __VA_ARGS__); std::fprintf(stderr, "\\n"); } } while (0)
"""

def state_ops(text):
    text = after_once(text, "#include <limits>\n", DECL)
    def head(sig, line):
        nonlocal text
        text = after_once(text, sig + "\n{\n", "  " + line + "\n")
    head("void state_t::set_col_lower(int32_t col, double lower)",
         'GTRACE("set_col_lower col %d: %.17g (%a) -> %.17g (%a)", col, col_lower[col], col_lower[col], lower, lower);')
    head("void state_t::set_col_upper(int32_t col, double upper)",
         'GTRACE("set_col_upper col %d: %.17g (%a) -> %.17g (%a)", col, col_upper[col], col_upper[col], upper, upper);')
    head("void state_t::fix_col(int32_t col, double value)",
         'GTRACE("fix_col col %d at %.17g (%a), bounds were [%.17g, %.17g], cost %.17g", col, value, value, col_lower[col], col_upper[col], cost[col]);')
    head("void state_t::remove_col(int32_t col)", 'GTRACE("remove_col col %d", col);')
    head("void state_t::set_cost(int32_t col, double value)",
         'GTRACE("set_cost col %d: %.17g -> %.17g (%a)", col, cost[col], value, value);')
    head("void state_t::add_objective_offset(double a, double b)",
         'GTRACE("add_objective_offset %.17g * %.17g", a, b);')
    head("void state_t::record_implied_lower(int32_t col, double lower, int32_t row)",
         'GTRACE("record_implied_lower col %d: %.17g (%a) from row %d", col, lower, lower, row);')
    head("void state_t::record_implied_upper(int32_t col, double upper, int32_t row)",
         'GTRACE("record_implied_upper col %d: %.17g (%a) from row %d", col, upper, upper, row);')
    head("void state_t::delete_row(int32_t row)",
         'GTRACE("delete_row row %d (sides [%.17g, %.17g])", row, row_lower[row], row_upper[row]);')
    head("void state_t::set_row_lower(int32_t row, double lower)",
         'GTRACE("set_row_lower row %d: %.17g (%a) -> %.17g (%a)", row, row_lower[row], row_lower[row], lower, lower);')
    head("void state_t::set_row_upper(int32_t row, double upper)",
         'GTRACE("set_row_upper row %d: %.17g (%a) -> %.17g (%a)", row, row_upper[row], row_upper[row], upper, upper);')
    head("void state_t::shift_row_sides(int32_t row, double a, double b)",
         'GTRACE("shift_row_sides row %d by - %.17g (%a) * %.17g (%a); sides before [%.17g (%a), %.17g (%a)]", row, a, a, b, b, row_lower[row], row_lower[row], row_upper[row], row_upper[row]);')
    text = after_once(text, "  gprs_assert(!ordered || row_lower[row] <= row_upper[row]);\n",
         '  GTRACE("  sides after [%.17g (%a), %.17g (%a)]", row_lower[row], row_lower[row], row_upper[row], row_upper[row]);\n')
    head("void state_t::scale_row(int32_t row, double factor, bool integral)",
         'GTRACE("scale_row row %d by %.17g (%a) integral %d; sides before [%.17g (%a), %.17g (%a)]", row, factor, factor, (int)integral, row_lower[row], row_lower[row], row_upper[row], row_upper[row]);')
    head("void state_t::set_coefficient(int64_t row_slot, double value)",
         'GTRACE("set_coefficient row %d col %d: %.17g (%a) -> %.17g (%a)", csc.index[csr.twin[row_slot]], csr.index[row_slot], csr.value[row_slot], csr.value[row_slot], value, value);')
    head("void state_t::delete_entry(int64_t row_slot)",
         'GTRACE("delete_entry row %d col %d value %.17g (%a)", csc.index[csr.twin[row_slot]], csr.index[row_slot], csr.value[row_slot], csr.value[row_slot]);')
    head("void state_t::move_entry(int64_t row_slot, int32_t col, double value)",
         'GTRACE("move_entry row %d col %d (value %.17g) -> col %d value %.17g (%a)", csc.index[csr.twin[row_slot]], csr.index[row_slot], csr.value[row_slot], col, value, value);')
    return text

def presolve(text):
    decl = ("namespace gprs {\n"
            "bool trace_on = false;\n"
            "void (*trace_hook)(const char*, const state_t&, const postsolve_t&, long long) = nullptr;\n"
            "}\n")
    last = [m for m in re.finditer(r"^#include .*$", text, re.M)][-1]
    text = text[: last.end()] + "\n\n" + decl + text[last.end():]
    def hook(name, findings="-1"):
        return "\n    if (trace_hook) { trace_hook(%s, st, result.postsolve, %s); }" % (name, findings)
    text = after_once(text, "    sizes_t before                   = sizes();\n    engine_clock_t::time_point begin = engine_clock_t::now();\n    rule_result_t r                  = family.run(st, budget, result.postsolve, opt);",
                      hook("rule_name(rule)", "(long long)r.findings"))
    text = text.replace("    work_budget_t budget             = make_budget(opt.budget[rule], st);\n",
                        "    work_budget_t budget             = make_budget(opt.budget[rule], st);\n"
                        "    if (trace_on) { std::fprintf(stderr, \"  call %s (round %d)\\n\", rule_name(rule), result.rounds); }\n", 1)
    text = after_once(text, "rule_result_t r = propagation.make_explicit(st, result.postsolve, opt);", hook('"make_explicit"', "(long long)r.findings"))
    text = text.replace("      rule_result_t r = propagation.make_explicit(st, result.postsolve, opt);",
                        "      if (trace_on) { std::fprintf(stderr, \"  call make_explicit\\n\"); }\n"
                        "      rule_result_t r = propagation.make_explicit(st, result.postsolve, opt);", 1)
    text = after_once(text, "bool feasible                    = start_step(st, result.postsolve);", hook('"start_step"'))
    text = after_once(text, "    st.absorb_fixed_terms();", hook('"absorb_fixed_terms"'))
    text = after_once(text, "      st.rebuild();\n      ++result.rebuilds;", hook('"rebuild"'))
    text = after_once(text, "        rule_result_t r                  = row_rules.remove_empty_rows(st, result.postsolve, opt);", "\n        if (trace_hook) { trace_hook(\"remove_empty_rows\", st, result.postsolve, (long long)r.findings); }")
    text = text.replace("#include <chrono>\n", "#include <chrono>\n#include <cstdio>\n", 1)
    return text

patch(tree + "/src/state_ops.cpp", state_ops)
patch(tree + "/src/presolve.cpp", presolve)
print("patched", tree)
