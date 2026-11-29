"""proto_patch2.py <tree/gpu_presolve> : second step of the prototype, on a tree that
proto_patch.py and the three small edits of the session have changed (the tree in this
directory). Adds: bit 1024 (verdict: "infeasible" only beyond the tolerance of the relaxed
model; a contradiction inside it leaves the row), caps on what counts as noise, and the sum of
the terms that entered a coefficient in a batch."""
import sys
from pathlib import Path
ROOT = Path(sys.argv[1])
def patch(name, pairs):
    path = ROOT / name
    text = path.read_text()
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit("%s: %d matches for:\n%s" % (name, text.count(old), old))
        text = text.replace(old, new)
    path.write_text(text)

patch("src/exact_mode.hpp", [
    ("constexpr uint32_t red_zero    = 512;  // with `redundant`: no rounding allowance at all\n",
     "constexpr uint32_t red_zero    = 512;  // with `redundant`: no rounding allowance at all\n"
     "constexpr uint32_t verdict     = 1024; // infeasible only when the relaxed model has no point\n"),
    ("// Rounding units of the size of a row that one test may take.\n",
     "// What may be treated as rounding at all, in the units of a row: beyond it a quantity is kept\n"
     "// as it is, whatever it is the rounding of.\n"
     "constexpr double noise_cap = 1e-9;\n\n"
     "// Rounding units of the size of a row that one test may take.\n"),
])

# tighten_*: no verdict in the units of a column
patch("src/rules_bounds.cpp", [
    ("  double upper = st.col_upper[col];\n"
     "  if (lower == inf || lower - upper > st.tol.feasibility) {\n"
     "    return {rule_outcome_t::infeasible, false};\n"
     "  }\n",
     "  double upper = st.col_upper[col];\n"
     "  if (lower == inf || (lower - upper > st.tol.feasibility &&\n"
     "                       !(exact::on(exact::verdict) && !exact::tolerant_now()))) {\n"
     "    return {rule_outcome_t::infeasible, false};\n"
     "  }\n"),
    ("  double lower = st.col_lower[col];\n"
     "  if (upper == -inf || lower - upper > st.tol.feasibility) {\n"
     "    return {rule_outcome_t::infeasible, false};\n"
     "  }\n",
     "  double lower = st.col_lower[col];\n"
     "  if (upper == -inf || (lower - upper > st.tol.feasibility &&\n"
     "                        !(exact::on(exact::verdict) && !exact::tolerant_now()))) {\n"
     "    return {rule_outcome_t::infeasible, false};\n"
     "  }\n"),
    ("  if (exact::on(exact::crossing) && !exact::tolerant_now() &&\n"
     "      lower - upper > 4. * rounding_unit * std::fmax(std::fabs(lower), std::fabs(upper))) {\n"
     "    exact::bump(exact::count::cross_cut);\n"
     "    return {};\n"
     "  }\n"
     "  if (lower >= upper) {\n",
     "  if ((exact::on(exact::crossing) || exact::on(exact::verdict)) && !exact::tolerant_now() &&\n"
     "      lower - upper > 4. * rounding_unit * std::fmax(std::fabs(lower), std::fabs(upper))) {\n"
     "    exact::bump(exact::count::cross_cut);\n"
     "    return {};\n"
     "  }\n"
     "  if (lower >= upper) {\n"),
    ("  if (exact::on(exact::crossing) && !exact::tolerant_now() &&\n"
     "      lower - upper > 4. * rounding_unit * std::fmax(std::fabs(lower), std::fabs(upper))) {\n"
     "    exact::bump(exact::count::cross_cut);\n"
     "    return {};\n"
     "  }\n"
     "  if (upper <= lower) {\n",
     "  if ((exact::on(exact::crossing) || exact::on(exact::verdict)) && !exact::tolerant_now() &&\n"
     "      lower - upper > 4. * rounding_unit * std::fmax(std::fabs(lower), std::fabs(upper))) {\n"
     "    exact::bump(exact::count::cross_cut);\n"
     "    return {};\n"
     "  }\n"
     "  if (upper <= lower) {\n"),
])

patch("src/rules_rows.cpp", [
    # empty row
    ("  double value = dd_value(constant);\n"
     "  if (value > st.row_upper[row] + c.tol.feasibility ||\n"
     "      value < st.row_lower[row] - c.tol.feasibility) {\n"
     "    return rule_outcome_t::infeasible;\n"
     "  }\n",
     "  double value = dd_value(constant);\n"
     "  if (exact::on(exact::verdict)) {\n"
     "    // PROTOTYPE: the constant against the sides. Deleted within the rounding of the row; in\n"
     "    // the final pass within the tolerance less what the sides are known to be off by.\n"
     "    // Infeasible only beyond the tolerance of the relaxed model (sides and the bound of every\n"
     "    // column moved by the tolerance); between the two the row stays.\n"
     "    double off = std::fmax(value - st.row_upper[row], st.row_lower[row] - value);\n"
     "    double size = 0., reach = 2.;\n"
     "    for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {\n"
     "      if (!st.csr.live(e)) { continue; }\n"
     "      size = std::fmax(size, std::fabs(st.csr.value[e] * st.col_lower[st.csr.index[e]]));\n"
     "      reach += std::fabs(st.csr.value[e]);\n"
     "    }\n"
     "    if (std::isfinite(st.row_lower[row])) { size = std::fmax(size, std::fabs(st.row_lower[row])); }\n"
     "    if (std::isfinite(st.row_upper[row])) { size = std::fmax(size, std::fabs(st.row_upper[row])); }\n"
     "    double rounding = exact::row_units * rounding_unit * size * (st.csr.size[row] + 1) + st.row_side_err[row];\n"
     "    double allowed  = exact::tolerant_now() ? std::fmax(rounding, c.tol.feasibility - rounding) : rounding;\n"
     "    if (off > c.tol.feasibility * reach + rounding) { return rule_outcome_t::infeasible; }\n"
     "    if (off > allowed) {\n"
     "      exact::bump(exact::count::empty_left);\n"
     "      return rule_outcome_t::ok;\n"
     "    }\n"
     "  } else\n"
     "  if (value > st.row_upper[row] + c.tol.feasibility ||\n"
     "      value < st.row_lower[row] - c.tol.feasibility) {\n"
     "    return rule_outcome_t::infeasible;\n"
     "  }\n"),
    # infeasible row
    ("  if (upper_gap < -(feas + min_error) || lower_gap > feas + max_error) {\n"
     "    return rule_outcome_t::infeasible;\n"
     "  }\n",
     "  if (upper_gap < -(feas + min_error) || lower_gap > feas + max_error) {\n"
     "    if (exact::on(exact::verdict)) {\n"
     "      // PROTOTYPE: infeasible only when the row misses its side by more than the relaxed\n"
     "      // model allows: the side and the bound of every column moved by the tolerance. Inside\n"
     "      // that the row stays as it is and no rule reads it.\n"
     "      double reach = 2.;\n"
     "      for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {\n"
     "        if (st.csr.live(e)) { reach += std::fabs(st.csr.value[e]); }\n"
     "      }\n"
     "      c.budget.spend(st.csr.used[row]);\n"
     "      double margin = feas * reach + exact::row_rounding(st, row);\n"
     "      if (!(upper_gap < -(margin + min_error) || lower_gap > margin + max_error)) {\n"
     "        exact::bump(exact::count::empty_left);\n"
     "        return rule_outcome_t::ok;\n"
     "      }\n"
     "    }\n"
     "    return rule_outcome_t::infeasible;\n"
     "  }\n"),
    # singleton row: no verdict from crossing bounds
    ("    if (!none) {\n"
     "      exact::bump(exact::count::sing_left);\n"
     "      return rule_outcome_t::ok;\n"
     "    }\n"
     "    return rule_outcome_t::infeasible;\n",
     "    if (!none || exact::on(exact::verdict)) {\n"
     "      exact::bump(exact::count::sing_left);\n"
     "      return rule_outcome_t::ok;\n"
     "    }\n"
     "    return rule_outcome_t::infeasible;\n"),
])

# row tightening: sides of an integer row that cross only by the strict rounding
patch("src/rules_tightening.cpp", [
    ("  if (round_sides && has_lower && has_upper && low.value > up.value) {\n"
     "    return rule_outcome_t::infeasible;\n"
     "  }\n",
     "  if (round_sides && has_lower && has_upper && low.value > up.value) {\n"
     "    if (row_take >= 0.) {\n"
     "      // Strict rounding leaves no integer between the sides. With the rounding of today?\n"
     "      rounded_side_t l = round_side(st.row_lower[row], scan.fixed_terms, scale, divisor, true, c.tol.feasibility, -2.);\n"
     "      rounded_side_t u = round_side(st.row_upper[row], scan.fixed_terms, scale, divisor, false, c.tol.feasibility, -2.);\n"
     "      if (!(l.value > u.value)) {\n"
     "        exact::bump(exact::count::sing_left);\n"
     "        return rule_outcome_t::ok;\n"
     "      }\n"
     "    }\n"
     "    return rule_outcome_t::infeasible;\n"
     "  }\n"),
    ("  if ((exact::on(exact::tightening) && !exact::tolerant_now())) {\n"
     "    double fixed  = std::fabs(dd_value(fixed_terms));\n",
     "  if ((exact::on(exact::tightening) && !exact::tolerant_now()) && row_take > -2.) {\n"
     "    double fixed  = std::fabs(dd_value(fixed_terms));\n"),
])

# aliases: what entered a coefficient in the batch; caps on noise
patch("src/alias_apply.hpp", [
    ("  std::vector<int64_t> root_slot;\n\n",
     "  std::vector<int64_t> root_slot;\n"
     "  // PROTOTYPE: by row, the sum of the sizes of the terms that entered the coefficient of the\n"
     "  // root in the batch, its own size first.\n"
     "  std::vector<double> root_terms;\n\n"),
    ("      root_slot.assign(st.nrows, -1);\n",
     "      root_slot.assign(st.nrows, -1);\n      root_terms.assign(st.nrows, 0.);\n"),
    ("inline void set_root_slots(const state_t& st,\n"
     "                           int32_t root,\n"
     "                           std::vector<int64_t>& root_slot,\n"
     "                           bool set)\n"
     "{\n"
     "  const line_store_t& csc = st.csc;\n"
     "  for (int64_t p = csc.begin(root); p < csc.end(root); ++p) {\n"
     "    if (csc.live(p)) { root_slot[csc.index[p]] = set ? csc.twin[p] : -1; }\n"
     "  }\n"
     "}\n",
     "inline void set_root_slots(const state_t& st,\n"
     "                           int32_t root,\n"
     "                           std::vector<int64_t>& root_slot,\n"
     "                           bool set,\n"
     "                           std::vector<double>* root_terms = nullptr)\n"
     "{\n"
     "  const line_store_t& csc = st.csc;\n"
     "  for (int64_t p = csc.begin(root); p < csc.end(root); ++p) {\n"
     "    if (!csc.live(p)) { continue; }\n"
     "    root_slot[csc.index[p]] = set ? csc.twin[p] : -1;\n"
     "    if (root_terms) { (*root_terms)[csc.index[p]] = set ? std::fabs(csc.value[p]) : 0.; }\n"
     "  }\n"
     "}\n"),
    ("                       alias_origin_t origin,\n"
     "                       std::vector<int64_t>& root_slot)\n"
     "{\n",
     "                       alias_origin_t origin,\n"
     "                       std::vector<int64_t>& root_slot,\n"
     "                       std::vector<double>& root_terms)\n"
     "{\n"),
    ("      st.move_entry(slot, root, moved);\n"
     "      root_slot[row] = slot;\n",
     "      st.move_entry(slot, root, moved);\n"
     "      root_slot[row] = slot;\n"
     "      root_terms[row] = std::fabs(moved);\n"),
    ("        double noise = 2. * rounding_unit * std::fabs(a * map.offset);\n",
     "        double noise = 2. * rounding_unit * std::fabs(a * map.offset);\n"
     "        if (noise > exact::noise_cap) { noise = 0.; }\n"),
    ("      zero = std::fabs(sum) <= rounding_unit * (std::fabs(old) + std::fabs(moved));\n"
     "      if (zero && sum != 0.) { exact::bump(exact::count::noise_dropped); }\n",
     "      // The terms that entered the coefficient in this batch, not the last two alone.\n"
     "      root_terms[row] += std::fabs(moved);\n"
     "      zero = std::fabs(sum) <= rounding_unit * root_terms[row];\n"
     "      if (zero && sum != 0.) {\n"
     "        // Rounding of its terms. Dropped where that moves the row by less than the cap over\n"
     "        // the bounds of the root; kept as it is otherwise (the design refuses the map).\n"
     "        double reach = std::fmax(std::fabs(st.col_lower[root]), std::fabs(st.col_upper[root]));\n"
     "        if (std::fabs(sum) * reach <= exact::noise_cap) {\n"
     "          exact::bump(exact::count::noise_dropped);\n"
     "        } else {\n"
     "          zero = false;\n"
     "        }\n"
     "      }\n"),
    ("          set_root_slots(st, root, batch.root_slot, true);\n",
     "          set_root_slots(st, root, batch.root_slot, true, &batch.root_terms);\n"),
    ("        substitute(st, ps, tol, map, origin, batch.root_slot);\n",
     "        substitute(st, ps, tol, map, origin, batch.root_slot, batch.root_terms);\n"),
    ("    if (marked) { set_root_slots(st, root, batch.root_slot, false); }\n",
     "    if (marked) { set_root_slots(st, root, batch.root_slot, false, &batch.root_terms); }\n"),
])
print("patched step two")
