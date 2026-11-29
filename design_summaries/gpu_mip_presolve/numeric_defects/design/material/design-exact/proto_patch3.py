"""proto_patch3.py <tree/gpu_presolve> : third step of the prototype. A take within rounding is
also at most take_cap in the units of the row (a row with terms of 1e19 has a rounding of 4400);
a row whose rounding is beyond the cap gives no rounded integer bound that deletes it and no
rounded side; the parallel rows and the bound functions follow the verdict rule in the final
pass as well."""
import sys
from pathlib import Path
ROOT = Path(sys.argv[1])
def patch(name, pairs):
    path = ROOT / name
    text = path.read_text()
    for old, new, count in pairs:
        if text.count(old) != count:
            sys.exit("%s: %d matches (want %d) for:\n%s" % (name, text.count(old), count, old))
        text = text.replace(old, new)
    path.write_text(text)

patch("src/exact_mode.hpp", [
    ("}  // namespace exact\n",
     "// What a test may take of a row as rounding: its rounding, and never more than this share of\n"
     "// the tolerance in absolute terms.\n"
     "constexpr double take_cap = 1e-8;\n\n"
     "inline double row_take(const state_t& st, int32_t row)\n"
     "{\n"
     "  return std::fmin(row_rounding(st, row), take_cap);\n"
     "}\n\n"
     "// The rounding of the row is within the cap: a bound or a side may be rounded on it.\n"
     "inline bool row_readable(const state_t& st, int32_t row)\n"
     "{\n"
     "  return row_rounding(st, row) <= take_cap;\n"
     "}\n\n"
     "}  // namespace exact\n", 1),
])
patch("src/rules_rows.cpp", [
    ("    double take = exact::row_rounding(st, row);\n"
     "    if (!strict) { take = std::fmax(take, std::fmin(c.tol.feasibility, c.tol.feasibility * magnitude)); }\n",
     "    double take = exact::row_rounding(st, row);\n"
     "    if (!exact::row_readable(st, row)) {\n"
     "      // The rounding of the row is beyond what may be taken: the row stays.\n"
     "      exact::bump(exact::count::sing_left);\n"
     "      return rule_outcome_t::ok;\n"
     "    }\n"
     "    if (!strict) { take = std::fmax(take, std::fmin(c.tol.feasibility, c.tol.feasibility * magnitude)); }\n", 1),
    ("  if (exact::on(exact::crossing) && strict) { closing = exact::row_rounding(st, row); }\n",
     "  if (exact::on(exact::crossing) && strict) { closing = exact::row_take(st, row); }\n", 1),
    ("      !(std::fabs(gap) + error <= exact::row_rounding(st, row))) {\n",
     "      !(std::fabs(gap) + error <= exact::row_take(st, row))) {\n", 1),
    ("    double take = exact::on(exact::red_zero) ? 0. : exact::row_rounding(st, row);\n",
     "    double take = exact::on(exact::red_zero) ? 0. : exact::row_take(st, row);\n", 1),
    ("    double rounding = exact::row_units * rounding_unit * size * (st.csr.size[row] + 1) + st.row_side_err[row];\n",
     "    double rounding = exact::row_units * rounding_unit * size * (st.csr.size[row] + 1) + st.row_side_err[row];\n"
     "    double known    = rounding;\n"
     "    rounding        = std::fmin(rounding, exact::take_cap);\n", 1),
    ("    double allowed  = exact::tolerant_now() ? std::fmax(rounding, c.tol.feasibility - rounding) : rounding;\n"
     "    if (off > c.tol.feasibility * reach + rounding) { return rule_outcome_t::infeasible; }\n",
     "    double allowed  = exact::tolerant_now() ? std::fmax(rounding, c.tol.feasibility - known) : rounding;\n"
     "    if (off > c.tol.feasibility * reach + known) { return rule_outcome_t::infeasible; }\n", 1),
    ("  bool strict      = !exact::tolerant_now();\n",
     "  bool strict      = !exact::tolerant_now();\n"
     "  bool no_verdict  = exact::on(exact::verdict);\n", 1),
    ("  if ((exact::on(exact::crossing) || exact::on(exact::int_round)) && strict &&\n"
     "      (lower > upper || lower > st.col_upper[col] || upper < st.col_lower[col])) {\n",
     "  if ((((exact::on(exact::crossing) || exact::on(exact::int_round)) && strict) || no_verdict) &&\n"
     "      (lower > upper || lower - st.col_upper[col] > closing / magnitude ||\n"
     "       st.col_lower[col] - upper > closing / magnitude)) {\n", 1),
])
patch("src/rules_bounds.cpp", [
    ("!(exact::on(exact::verdict) && !exact::tolerant_now()))) {\n",
     "!exact::on(exact::verdict))) {\n", 2),
    ("  if ((exact::on(exact::crossing) || exact::on(exact::verdict)) && !exact::tolerant_now() &&\n"
     "      lower - upper > 4. * rounding_unit * std::fmax(std::fabs(lower), std::fabs(upper))) {\n",
     "  if ((((exact::on(exact::crossing) || exact::on(exact::verdict)) && !exact::tolerant_now()) ||\n"
     "       (exact::on(exact::verdict) && lower - upper > st.tol.feasibility)) &&\n"
     "      lower - upper > 4. * rounding_unit * std::fmax(std::fabs(lower), std::fabs(upper))) {\n", 2),
])
patch("src/rules_simple_probing.cpp", [
    ("    double take = exact::row_rounding(st, row);\n",
     "    double take = exact::row_take(st, row);\n", 1),
])
patch("src/rules_tightening.cpp", [
    ("  bool round_sides = low.exact && up.exact;\n",
     "  bool round_sides = low.exact && up.exact;\n"
     "  // A row whose rounding is beyond the cap keeps its sides.\n"
     "  if (row_take > exact::take_cap) { round_sides = false; }\n", 1),
])
patch("src/rules_parallel_rows.cpp", [
    ("  if (exact::on(exact::parallel)) { beyond = tol.feasibility + limit.owed; }\n",
     "  if (exact::on(exact::parallel)) { beyond = tol.feasibility + limit.owed; }\n"
     "  // No row of the model relaxed by the tolerance is met: both rows moved by it.\n"
     "  if (exact::on(exact::verdict)) { beyond = 2. * tol.feasibility + limit.owed; }\n", 1),
])
print("patched step three")
