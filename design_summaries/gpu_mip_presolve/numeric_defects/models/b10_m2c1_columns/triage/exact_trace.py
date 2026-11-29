#!/usr/bin/env python3
"""exact_trace.py: the run of seed 7000268437029 (profile parallel_scale, --probing --columns,
variant 9, drawn switch singleton_cols_early) step by step.

Every double that decides something is recomputed here with the engine's double operations
(two_prod / dd_residual of include/gprs/numerics.hpp, written with Python floats and exact
Fractions), asserted against the value that the trace build printed (out/seed.trace.txt), and
shown next to the value that exact rational arithmetic gives for the model.
The models are read from out/seed.model.txt (what presolve() got) and out/seed.reduced.txt (what
it returned), both written by tri_driver with hexadecimal doubles, and judged with judge/exact.py
(a copy of numeric_defects/design/material/repro/tools/exact.py).

    python3 exact_trace.py            (from the triage directory)
"""
import math
import os
import re
import sys
from fractions import Fraction as F

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "judge"))
import exact as X  # noqa: E402

trace = open(os.path.join(here, "out", "seed.trace.txt")).read()
TOL = F(1, 10**6)


def fl(q):
    """The double nearest to a rational (round to nearest even), as a Fraction."""
    return F(float(q))


def show(name, double, exact):
    d = F(double)
    print("  %-34s double %-24s = %-26s exact %s%s" % (
        name, repr(float(double)), float(double).hex(), frac(exact),
        "" if d == exact else "   [double - exact = %s = %.6g]" % (frac(d - exact), float(d - exact))))


def frac(q):
    q = F(q)
    return str(q.numerator) if q.denominator == 1 else "%d/%d" % (q.numerator, q.denominator)


def in_trace(pattern):
    m = re.search(pattern, trace)
    assert m, "not in the trace: " + pattern
    return m


def two_prod(a, b):
    p = fl(F(a) * F(b))
    return p, F(a) * F(b) - p            # the fma residual is exact


def two_sum(a, b):
    s = fl(F(a) + F(b))
    return s, F(a) + F(b) - s            # exact for doubles


def dd_residual(side, hi, lo):
    d, e = two_sum(side, -hi)
    return fl(d + fl(e - lo))


print("== 0. the model that presolve() got (rows scaled by {262144, 1, 1000003, 3, 1, 1})")
m = X.load_rows_first(os.path.join(here, "out", "seed.model.txt"))
base = X.solve(m)
assert base[0] == "optimal"
print("  exact: optimal, objective %s (%.17g), point %s" % (frac(base[1]), float(base[1]), [frac(v) for v in base[2]]))
print("  relaxed by 1e-6: %s; tightened by 1e-6: %s" % (
    X.solve(X.relaxed(m, TOL))[0] + " %.17g" % float(X.solve(X.relaxed(m, TOL))[1]),
    X.solve(X.tightened(m, TOL))[0]))
x_exact = base[2]
assert x_exact == [F(37, 3), 9, -11, 0, 1, 0, 0, 0] and base[1] == F(-170, 3)

print("== 1. round 1, row rules (7 findings; every value an integer, exact)")
print("  r4: -x2 - x3 = 11 with x2 in [-11, -8], x3 in [0, 1]: largest activity 11 + 0 = 11 = the side: forcing row, x2 = -11, x3 = 0, row deleted")
print("  r5: -2 x1 - 2 x2 - x7 >= -3 with x2 = -11, x1 <= 9, x7 <= 1: smallest activity -18 + 22 - 1 = 3 >= -3: redundant, deleted")
print("  r0: 524288 (x1 + x2 + x4) <= 786432: largest activity 524288 (9 - 11 + 1) = -524288: redundant, deleted")
print("  r3: 9 x0 + 9 x2 >= 9 with x2 = -11: singleton row, x0 >= (9 + 99) / 9 = 12, deleted")
in_trace(r"set_col_lower x0: -inf \(-inf\) -> 12 \(0x1\.8p\+3\)")
print("== 2. bound propagation (no finding): implied bounds of the continuous x0 are recorded, not written")
cand = fl(F(37) / 3)
show("x0 <= (4 + 33 - 0) / 3 from r1", cand, F(37, 3))
in_trace(r"candidate r1 \(upper side 4 \(0x1p\+2\)\) x0 <=.*a 3 \(0x1\.8p\+1\): 12\.333333333333334 \(0x1\.8aaaaaaaaaaabp\+3\)")
show("x0 >= (4000012 + 33000099) / 3000009 (r2)", fl(F(37000111) / 3000009), F(37000111, 3000009))
in_trace(r"candidate r2 \(lower side 4000012 .*a 3000009 \(0x1\.6e3648p\+21\): 12\.333333333333334 \(0x1\.8aaaaaaaaaaabp\+3\)")
print("  recorded: implied upper 12.333333333333339 from r1, implied lower 12.333333333333329 from r2 (moved outward); x5 <= 1 and x6 >= -1/3 change nothing")
print("== 3. dual fixing (3 findings, exact): x1 = 9 (cost -2, its rows r0 and r5 are deleted), x4 = 1 (cost -3, r0 deleted), x7 = 0 (cost 0, r5 deleted)")
print("  objective offset -11 - 18 - 3 = -32")
print("== 4. end of phase, rebuild: the terms of the fixed x2 = -11 go into the sides (exact)")
side1 = fl(F(4) - 3 * F(-11))
side2 = fl(F(4000012) - F(3000009) * F(-11))
show("r1: 4 - 3 (-11)", side1, F(37))
show("r2: 4000012 - 3000009 (-11)", side2, F(37000111))
in_trace(r"move_fixed_terms r2: side 4000012 .* = 37000111 \(0x1\.1a49d78p\+25\)")
print("  state: r1: 3 x0 + x5 = 37; r2: 3000009 x0 - 3000009 x6 = 37000111; x0 continuous in [12, inf), x5, x6 binary")
print("== 5. singleton columns (early, the drawn switch) and parallel rows: no finding")
print("== 6. doubleton equations (1 finding)")
print("  edges: r1 (x0, x5) and r2 (x0, x6). x0 is continuous and x5, x6 are integer: an edge is admissible only with x0 as the child.")
print("  The tree x5 - x0 - x6 is hung from x5 (integer, smaller index); r1 gives the map of x0, r2 would make x6 a child of a continuous column and stays a row.")
scale = fl(F(-1) / F(3))
offset = fl(F(37) / F(3))
show("map scale  = -1 / 3", scale, F(-1, 3))
show("map offset = 37 / 3", offset, F(37, 3))
mm = in_trace(r"map x0 = (\S+) \((\S+)\) \* x5 \+ (\S+) \((\S+)\)  \(row r1\)")
assert float.fromhex(mm.group(2)) == float(scale) and float.fromhex(mm.group(4)) == float(offset)
assert offset - F(37, 3) == F(1, 3) * F(2) ** -49 and scale - F(-1, 3) == F(1, 3) * F(2) ** -54
print("  THE FIRST STEP THAT NO EXACT READING OF THE MODEL GIVES: 37/3 is no double; the stored offset is 37/3 + 2^-49 / 3 (and the scale -1/3 + 2^-54 / 3).")
print("  r1 is deleted. Bounds of x0 to the root x5:")
raw = fl((F(12) - offset) / scale)
show("x5 <= (12 - offset) / scale", raw, F(1))
mm = in_trace(r"transfer_bounds x0 \[12, inf\] -> root x5 \(int\): raw \[-inf \(-inf\), (\S+) \((\S+)\)\]")
assert float.fromhex(mm.group(2)) == float(raw)
print("  rounded with the slack 1e-6: floor(%r + 1e-6) = 1, the bound that x5 has (exact: 1)" % float(raw))
print("  substitution of x0 in r2 (a = 3000009):")
moved = fl(F(3000009) * scale)
show("coefficient of x5: a * scale", moved, F(-1000003))
p, e = two_prod(F(3000009), offset)
new_side = dd_residual(F(37000111), p, e)
print("  a * offset = %s exactly (two_prod: hi %r, lo %r)" % (frac(F(3000009) * offset), float(p), float(e)))
show("side of r2: 37000111 - a * offset", new_side, F(0))
mm = in_trace(r"shift_row_sides r2 by .*: lower 37000111 \(0x1\.1a49d78p\+25\) -> (\S+) \((\S+)\), upper 37000111 \(0x1\.1a49d78p\+25\) -> (\S+) \((\S+)\)")
assert float.fromhex(mm.group(2)) == float(new_side) == float.fromhex(mm.group(4))
assert new_side == -F(1000003) * F(2) ** -49 == F(37000111) - F(3000009) * offset
print("  The shift itself is exact for the stored offset: 37000111 - 3000009 (37/3 + 2^-49 / 3) = -1000003 * 2^-49 = %.17g." % float(new_side))
print("  With the offset 37/3 the row is 0 = -1000003 x5 - 3000009 x6. The stored row is that row with both sides moved by %.6g," % float(new_side))
print("  which is %.3g of the feasibility tolerance in the units of the row (1.78e-15 in the units of the base row, the factor 1000003 removed)." % float(abs(new_side) / TOL))
cost5 = fl(F(-2) + fl(F(-2) * scale))
show("cost of x5: -2 + (-2) scale", cost5, F(-4, 3))
in_trace(r"set_cost x5: -2 \(-0x1p\+1\) -> -1\.3333333333333335 \(-0x1\.5555555555556p\+0\)")
show("objective offset -32 + (-2) offset", fl(F(-32) + F(-2) * offset), F(-170, 3))
print("== 7. simple probing, dual columns, parallel columns: no finding. The round had findings and max_rounds is 1: the rounds end.")
in_trace(r"END OF ROUNDS: settled 0 limited 0 fixed_terms_matter 0 absorbable 1 fixed_point 0 row_rules on 1")
print("  make_explicit: no finding. Not a fixed point, row rules on: remove_empty_rows finds no empty row (r2 has two entries). Extraction.")

print("== 8. the reduced model, exactly")
red = X.load_rows_first(os.path.join(here, "out", "seed.reduced.txt"))
entries, lo, hi = red["rows"][0]
print("  row: %s <= %s <= %s; columns %s; offset %s" % (
    frac(lo), " ".join("%+d y%d" % (int(a), j) for j, a in sorted(entries.items())), frac(hi),
    [(frac(c[0]), frac(c[1]), "int" if c[2] else "cont", float(c[3])) for c in red["cols"]], float(red["offset"])))
assert lo == hi == new_side
print("  exact:            %s" % X.solve(red)[0])
for k in (10**6, 10**8, 10**9):
    r = X.solve(X.relaxed(red, F(1, k)))
    print("  relaxed by 1e-%d:  %s%s" % (round(math.log10(k)), r[0], "" if r[0] != "optimal" else " %.17g at %s (exact optimum of the model %s = %.17g, difference %.3g)" % (
        float(r[1]), [frac(v) for v in r[2]], frac(base[1]), float(base[1]), float(r[1] - base[1]))))
need = abs(new_side)
just_below = X.solve(X.relaxed(red, need - F(1, 10**30)))
at = X.solve(X.relaxed(red, need))
print("  smallest relaxation with a point: 1000003 * 2^-49 = %.17g (relaxed by that: %s; by 1e-30 less: %s)" % (float(need), at[0], just_below[0]))
print("  the campaign oracle tests this row with solve_tolerance * max(1, sum |a x|, |side|) = 1e-9 at y = (0, 0): 1.776e-9 > 1e-9, 'infeasible'")
print("  row factor from which a residue f * 2^-49 passes 1e-9: f > %.2f (the factors of the generator above it: 999999, 1000003, 2^20)" % float(F(1, 10**9) * F(2) ** 49))

print("== 9. the optimum of the model in the reduced model, and back")
y = [F(0), F(0)]
rv, ri, cv, cj, iv = X.violations(red, y)
print("  crushed exact optimum: y = (x5, x6) = (0, 0): row violation %s = %.17g, bound violation %s, objective %s = %.17g" % (
    frac(rv), float(rv), frac(cv), frac(X.objective(red, y)), float(X.objective(red, y))))
x_back = [offset, F(9), F(-11), F(0), F(1), F(0), F(0), F(0)]
rv, ri, cv, cj, iv = X.violations(m, x_back)
print("  postsolved (x0 = scale * 0 + offset = %r): largest row violation in the model %s = %.6g (row %d), bound %s, objective %s = %.17g" % (
    float(offset), frac(rv), float(rv), ri, frac(cv), frac(X.objective(m, x_back)), float(X.objective(m, x_back))))
w = X.solve(X.witness(m, x_back, TOL))
print("  witness reading (every side moved to the value of that point, by at most 1e-6): %s %.17g; the point's objective %.17g" % (
    w[0], float(w[1]), float(X.objective(m, x_back))))
print("  no double x0 satisfies r2 better: 3000009 x0 = 37000111 has the solution 37/3; the two doubles next to it leave %.6g and %.6g" % (
    float(abs(F(3000009) * offset - 37000111)), float(abs(F(3000009) * (offset - F(2) ** -49) - 37000111))))

print("== 10. verdicts")
print("  design round's exact judge (repro/tools/judge.py): 'reduced model infeasible, the model relaxed by 1e-6 has a point' -> WRONG (exact reading of the reduced doubles)")
print("  contract (CATALOGUE.md): the reduced model has the point (0, 0) within %.3g of the tolerance; it postsolves to the optimal point of the model, objective kept;" % float(need / TOL))
print("                           'infeasible' means beyond the tolerance, and no row or bound is beyond 1.78e-9: right within the tolerance")
