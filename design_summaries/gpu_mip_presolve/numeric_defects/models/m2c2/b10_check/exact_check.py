#!/usr/bin/env python3
"""exact_check.py <seed> [<reduced row>:<lower|keep>:<upper|keep> ...]

One m2c2 seed, every link of the B10 chain in rational arithmetic (Python fractions; judge/exact.py
is the exact LP / branch and bound of the earlier triages). Reads, all written by b10_driver:
  out/<seed>.model.txt      the model presolve() got (hexadecimal doubles)
  out/<seed>.reduced.txt    the reduced model
  out/<seed>.run.txt        the records, row / column origins
  out/<seed>.trace.txt      the trace build's lines of the doubleton call
  out/<seed>.patched_one.run.txt  the oracle's points (hexadecimal) with the failing residue replaced
                            (environment PATCHED=patched_all: the file of the run with every residue replaced)
The arguments name the sides that are replaced by exact values for part 3 (the failing residue).

Parts:
  1  the alias: edge, scale and offset as the engine's doubles (asserted against the trace) and as
     rationals; every row it is applied to: side before, side after (asserted), exact side, residue,
     the formula -a * (offset_double - offset_exact) and the residue in units of factor * 2^-49
  4  the reduced model against the model with the records applied exactly (the alias with its
     rational scale and offset): every row (coefficients, sides), every bound, cost and the offset
  3  exact optimum of the model, of the reduced model as returned, of the reduced model with the
     named sides replaced; the range of every reduced column over both; the crushed base optimum in
     the patched reduced model; the postsolved optimum of the patched reduced model in the model
"""
import math
import os
import re
import sys
from fractions import Fraction as F

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "judge"))
import exact as X  # noqa: E402

seed = sys.argv[1]
fixes = []
for a in sys.argv[2:]:
    r, lo, hi = a.split(":")
    fixes.append((int(r), lo, hi))

P2_49 = F(1, 2**49)


def fx(v):
    """A Fraction for printing: integer, or p/q with a decimal."""
    if v is None:
        return "inf"
    if v.denominator == 1:
        return str(v.numerator)
    return "%d/%d (%.17g)" % (v.numerator, v.denominator, float(v))


def hx(text):
    return F(float.fromhex(text))


def units(v, unit):
    q = v / unit
    return "%s" % (q.numerator if q.denominator == 1 else "%.6g" % float(q))


model = X.load_rows_first(os.path.join(here, "out", seed + ".model.txt"))
reduced = X.load_rows_first(os.path.join(here, "out", seed + ".reduced.txt"))
run = open(os.path.join(here, "out", seed + ".run.txt")).read()
trace = open(os.path.join(here, "out", seed + ".trace.txt")).read()

row_scales = [F(float(t)) for t in re.search(r"row scales: (.*)", run).group(1).split()]
# origins
row_origin = [int(m) for m in re.findall(r"^  row \d+ \(model row (\d+)\)", run, re.M)]
col_origin = [int(m) for m in re.findall(r"^  col \d+ \(model x(\d+)\)", run, re.M)]
assert len(row_origin) == len(reduced["rows"]) and len(col_origin) == len(reduced["cols"])

# records in order
records = []
for line in run.splitlines():
    m = re.match(r"  \[(\d+)\] fixed x(\d+) = \S+ \((\S+)\)", line)
    if m:
        records.append(("fixed", int(m.group(2)), hx(m.group(3))))
    m = re.match(r"  \[(\d+)\] alias x(\d+) = \S+ \((\S+)\) \* x(\d+) \+ \S+ \((\S+)\), row (\d+), origin (\w+)", line)
    if m:
        records.append(("alias", int(m.group(2)), hx(m.group(3)), int(m.group(4)), hx(m.group(5)), int(m.group(6)), m.group(7)))
    if re.match(r"  \[(\d+)\] (parallel|row |col_from)", line):
        raise SystemExit("a record this script does not handle: " + line)
aliases = [r for r in records if r[0] == "alias"]
assert len(aliases) == 1, "one alias expected"
alias = aliases[0]
at_alias = records.index(alias)
fixed_before = {r[1]: r[2] for r in records[:at_alias]}
fixed_after = {r[1]: r[2] for r in records[at_alias + 1:]}
child, s_rec, root, o_rec, edge_row, origin = alias[1], alias[2], alias[3], alias[4], alias[5], alias[6]

print("SEED %s: %d rows, %d columns; row factors %s" % (seed, len(model["rows"]), len(model["cols"]), " ".join(str(int(f)) for f in row_scales)))
print("records: fixed before the alias %s; alias x%d = s x%d + o from row %d (%s); fixed after %s" % (
    {j: fx(v) for j, v in fixed_before.items()}, child, root, edge_row, origin, {j: fx(v) for j, v in fixed_after.items()}))

# ---------------------------------------------------------------- part 1
print("\n== 1. the alias and the rows it is applied to (exact; the engine's doubles asserted against the trace)")


def row_after_fixing(i, fixed):
    """(free entries, lower, upper) of model row i with the fixed columns moved to the sides."""
    entries, lo, hi = model["rows"][i]
    const = sum(a * fixed[j] for j, a in entries.items() if j in fixed)
    free = {j: a for j, a in entries.items() if j not in fixed}
    return free, (None if lo is None else lo - const), (None if hi is None else hi - const)


# Rows scaled by tightening before the doubleton call (scale_row lines of the trace before the map line).
map_at = trace.index("    map x%d" % child)
scaled_before = {}
for m in re.finditer(r"scale_row r(\d+) by \S+ \((\S+)\) integral (\d)", trace[:map_at]):
    scaled_before[int(m.group(1))] = hx(m.group(2))
if scaled_before:
    print("rows scaled by row tightening before the doubleton call: %s" % {i: fx(f) for i, f in scaled_before.items()})

free, lo, hi = row_after_fixing(edge_row, fixed_before)
assert set(free) == {child, root}, (free, child, root)
assert lo == hi
rhs = lo
a_c, a_r = free[child], free[root]
s_exact, o_exact = -a_r / a_c, rhs / a_c
s_double, o_double = F(float(s_exact)), F(float(o_exact))  # one correctly rounded division each (alias_forest.cpp 48-49)
m = re.search(r"    edge r%d: \S+ \((\S+)\) x(\d+) \+ \S+ \((\S+)\) x(\d+) = \S+ \((\S+)\)" % edge_row, trace)
te = {int(m.group(2)): hx(m.group(1)), int(m.group(4)): hx(m.group(3))}
assert te[child] == a_c and te[root] == a_r and hx(m.group(5)) == rhs, "edge of the trace"
m = re.search(r"    map x%d = \S+ \((\S+)\) \* x%d \+ \S+ \((\S+)\)" % (child, root), trace)
assert hx(m.group(1)) == s_double == s_rec, "scale of the trace / the record"
assert hx(m.group(2)) == o_double == o_rec, "offset of the trace / the record"
print("edge (model row %d, factor %s, fixed terms moved): %s x%d + %s x%d = %s" % (edge_row, fx(row_scales[edge_row]), fx(a_c), child, fx(a_r), root, fx(rhs)))
print("child x%d (%s), root x%d (%s)" % (child, "int" if model["cols"][child][2] else "cont", root, "int" if model["cols"][root][2] else "cont"))
print("scale  exact %s | double %s = %s | double - exact = %s = %s * 2^-53" % (
    fx(s_exact), float(s_double).hex(), repr(float(s_double)), fx(s_double - s_exact), units(s_double - s_exact, F(1, 2**53))))
print("offset exact %s | double %s = %s | double - exact = %s = %s * 2^-49" % (
    fx(o_exact), float(o_double).hex(), repr(float(o_double)), fx(o_double - o_exact), units(o_double - o_exact, P2_49)))
print("scale is an integer: %s; offset is an integer: %s" % (s_exact.denominator == 1, o_exact.denominator == 1))
print("a_child * (offset_double - offset_exact) in the edge row = %s = %s * 2^-49" % (fx(a_c * (o_double - o_exact)), units(a_c * (o_double - o_exact), P2_49)))

residue_rows = {}
for i in range(len(model["rows"])):
    if i == edge_row or child not in model["rows"][i][0]:
        continue
    free, lo, hi = row_after_fixing(i, fixed_before)
    f = scaled_before.get(i, F(1))
    a = free[child] * f
    lo = None if lo is None else lo * f
    hi = None if hi is None else hi * f
    m = re.search(r"    substitute x%d in r%d: a \S+ \((\S+)\), moved = a \* scale = \S+ \((\S+)\)" % (child, i), trace)
    assert hx(m.group(1)) == a, "coefficient of the child in row %d" % i
    moved_double = F(float(a) * float(s_double))  # the engine's product, one rounding
    assert hx(m.group(2)) == moved_double, "moved coefficient of row %d" % i
    moved_exact = a * s_exact
    a_root_before = free.get(root, F(0)) * f
    new_root_double = F(float(a_root_before) + float(moved_double))
    new_root_exact = a_root_before + moved_exact
    m = re.search(r"shift_row_sides r%d by .*?: lower \S+ \((\S+)\) -> \S+ \((\S+)\), upper \S+ \((\S+)\) -> \S+ \((\S+)\)" % i, trace)
    print("row %d (factor %s): child coefficient %s; root coefficient %s -> engine %s, exact %s (stored map exactly: %s)" % (
        i, fx(row_scales[i]), fx(a), fx(a_root_before), fx(new_root_double), fx(new_root_exact), fx(a_root_before + a * s_double)))
    for name, side, before_hex, after_hex in (("lower", lo, m.group(1), m.group(2)), ("upper", hi, m.group(3), m.group(4))):
        if side is None:
            assert before_hex in ("-inf", "inf")
            continue
        assert hx(before_hex) == side, "side before of row %d" % i
        stored_map = side - a * o_double          # what the stored map gives, exactly
        engine = F(float(stored_map))             # shifted_side: two_prod and dd_residual, one rounding of the exact value
        assert hx(after_hex) == engine, "side after of row %d: trace %s, own %s" % (i, after_hex, float(engine).hex())
        exact = side - a * o_exact
        residue = engine - exact
        formula = -a * (o_double - o_exact)
        print("    %s side: before %s -> engine %s (%s) | exact %s | residue %s = %.17g" % (
            name, fx(side), float(engine).hex(), repr(float(engine)), fx(exact), fx(residue), float(residue)))
        print("        formula -a * (offset_double - offset_exact) = %s = %s * 2^-49 = %s * factor * 2^-49; rounding of the shifted side adds %s (%.3g); residue / (factor * 2^-49) = %s; tolerance 1e-6 / |residue| = %.1f" % (
            fx(formula), units(formula, P2_49), units(formula, row_scales[i] * P2_49), fx(residue - formula), float(residue - formula),
            units(residue, row_scales[i] * P2_49), float(F(1, 10**6) / abs(residue)) if residue else float("inf")))
        residue_rows.setdefault(i, {})[name] = (engine, exact, residue)

# ---------------------------------------------------------------- part 4
print("\n== 4. the reduced model against the model with the records applied exactly")
fixed_all = dict(fixed_before)
fixed_all.update(fixed_after)
red_index = {j: k for k, j in enumerate(col_origin)}
defects = 0


def exact_row(i):
    """Model row i over the reduced columns: (entries by reduced column, constant), exact, the alias with
    its rational scale and offset."""
    entries, lo, hi = model["rows"][i]
    const, out = F(0), {}
    for j, a in entries.items():
        if j == child:
            const += a * o_exact
            target, coef = root, a * s_exact
        else:
            target, coef = j, a
        if target in fixed_all:
            const += coef * fixed_all[target]
        else:
            out[red_index[target]] = out.get(red_index[target], F(0)) + coef
    out = {k: v for k, v in out.items() if v != 0}
    return out, const, lo, hi


for k, i in enumerate(row_origin):
    ex, const, lo, hi = exact_row(i)
    ex_lo = None if lo is None else lo - const
    ex_hi = None if hi is None else hi - const
    en, en_lo, en_hi = reduced["rows"][k]
    en = {j: a for j, a in en.items() if a != 0}
    ratio = None
    note = []
    if set(en) != set(ex):
        note.append("COLUMNS DIFFER: engine %s exact %s" % (sorted(en), sorted(ex)))
        defects += 1
    elif en:
        j0 = sorted(en)[0]
        ratio = en[j0] / ex[j0]
        if ratio <= 0:
            note.append("NEGATIVE RATIO")
            defects += 1
        for j in en:
            if en[j] != ex[j] * ratio:
                note.append("coefficient of y%d: engine %s, exact * ratio %s" % (j, fx(en[j]), fx(ex[j] * ratio)))
                defects += 1
    else:
        ratio = F(1)
    r = ratio if ratio is not None else F(1)
    line = "reduced row %d (model row %d, factor %s): ratio engine / exact %s; " % (k, i, fx(row_scales[i]), fx(r))
    for name, e_side, x_side in (("lower", en_lo, ex_lo), ("upper", en_hi, ex_hi)):
        if e_side is None or x_side is None:
            if (e_side is None) != (x_side is None):
                note.append("%s side: engine %s, exact %s" % (name, fx(e_side), fx(x_side)))
                defects += 1
            line += "%s %s; " % (name, "inf" if e_side is None else "?")
            continue
        d = e_side - x_side * r
        line += "%s engine %s exact %s diff %s; " % (name, repr(float(e_side)), fx(x_side * r), "0" if d == 0 else "%.17g (%s * 2^-49, %s * factor * 2^-49)" % (float(d), units(d, P2_49), units(d, row_scales[i] * r * P2_49)))
    print(line + ("| " + "; ".join(note) if note else ""))
# deleted rows
kept = set(row_origin)
for i in range(len(model["rows"])):
    if i in kept:
        continue
    ex, const, lo, hi = exact_row(i)
    ex_lo = None if lo is None else lo - const
    ex_hi = None if hi is None else hi - const
    print("model row %d is not in the reduced model; exactly it reads %s <= %s <= %s over the reduced columns%s" % (
        i, "-inf" if ex_lo is None else fx(ex_lo), " ".join("%+s y%d" % (fx(a), j) for j, a in sorted(ex.items())) or "(empty)",
        "inf" if ex_hi is None else fx(ex_hi), " (the edge row: 0 = 0)" if i == edge_row else ""))
# bounds, costs, offset
exact_cost = {}
exact_offset = model["offset"]
for j, (lo, hi, is_int, cost) in enumerate(model["cols"]):
    if j == child:
        exact_offset += cost * o_exact
        target, coef = root, cost * s_exact
    else:
        target, coef = j, cost
    if target in fixed_all:
        exact_offset += coef * fixed_all[target]
    else:
        exact_cost[target] = exact_cost.get(target, F(0)) + coef
for k, j in enumerate(col_origin):
    lo, hi, is_int, cost = reduced["cols"][k]
    mlo, mhi, m_int, _ = model["cols"][j]
    line = "reduced col %d (model x%d, %s): bounds [%s, %s] model [%s, %s]%s; cost engine %s exact %s diff %s" % (
        k, j, "int" if is_int else "cont", "-inf" if lo is None else fx(lo), fx(hi), "-inf" if mlo is None else fx(mlo), fx(mhi),
        "" if (lo, hi) == (mlo, mhi) else " CHANGED", repr(float(cost)), fx(exact_cost.get(j, F(0))),
        "0" if cost == exact_cost.get(j, F(0)) else "%.3g" % float(cost - exact_cost.get(j, F(0))))
    if is_int != m_int:
        line += " TYPE CHANGED"
        defects += 1
    print(line)
print("offset: engine %s (%s), exact %s, diff %s" % (repr(float(reduced["offset"])), float(reduced["offset"]).hex(), fx(exact_offset),
                                                "0" if reduced["offset"] == exact_offset else "%.3g" % float(reduced["offset"] - exact_offset)))
print("structural differences found in part 4 (columns of a row, coefficient ratios, lost sides, types): %d" % defects)

# ---------------------------------------------------------------- part 3
print("\n== 3. exact solves")


def brief(r):
    return "%s %s" % (r[0], fx(r[1])) if r[0] == "optimal" else r[0]


base = X.solve(model)
print("model: exact %s | every side and bound moved outward by 1e-6: %s" % (brief(base), brief(X.solve(X.relaxed(model, F(1, 10**6))))))
as_returned = X.solve(reduced)
print("reduced model as returned: exact %s | moved outward by 1e-9: %s | by 2e-9: %s | by 1e-6: %s" % (
    brief(as_returned), brief(X.solve(X.relaxed(reduced, F(1, 10**9)))), brief(X.solve(X.relaxed(reduced, F(2, 10**9)))),
    brief(X.solve(X.relaxed(reduced, F(1, 10**6))))))
patched = X.copy_model(reduced)
for r, lo, hi in fixes:
    old = (patched["rows"][r][1], patched["rows"][r][2])
    if lo != "keep":
        patched["rows"][r][1] = F(lo)
    if hi != "keep":
        patched["rows"][r][2] = F(hi)
    print("patched reduced row %d (model row %d): [%s, %s] -> [%s, %s]" % (
        r, row_origin[r], "-inf" if old[0] is None else repr(float(old[0])), "inf" if old[1] is None else repr(float(old[1])),
        "-inf" if patched["rows"][r][1] is None else fx(patched["rows"][r][1]), "inf" if patched["rows"][r][2] is None else fx(patched["rows"][r][2])))
pr = X.solve(patched)
print("patched reduced model: exact %s" % brief(pr))
if pr[0] == "optimal" and base[0] == "optimal":
    d = pr[1] - base[1]
    print("    patched reduced optimum - model optimum = %s (%.3g)" % (fx(d), float(d)))
    print("    patched reduced optimal point (reduced columns): %s" % " ".join(fx(v) for v in pr[2]))
    print("    model optimal point of the exact solver: %s" % " ".join(fx(v) for v in base[2]))
    # the exact optimum of the model, crushed (the reduced columns of it), in the patched reduced model
    y = [base[2][j] for j in col_origin]
    v = X.violations(patched, y)
    print("    the exact model optimum crushed (its reduced columns) in the patched reduced model: row violation %s, bound violation %s, integrality %s, objective %s" % (
        fx(v[0]), fx(v[2]), fx(v[4]), fx(X.objective(patched, y))))
    v = X.violations(reduced, y)
    print("    the same point in the reduced model as returned: row violation %s = %.17g (row %d)" % (fx(v[0]), float(v[0]), v[1]))

# range of every reduced column over the model and over the patched reduced model
print("range of each reduced column: over the model (exact) | over the patched reduced model (exact)")
for k, j in enumerate(col_origin):
    out = []
    for mdl, idx in ((model, j), (patched, k)):
        ends = []
        for sign in (1, -1):
            cost = [F(0)] * len(mdl["cols"])
            cost[idx] = F(sign)
            zero = X.copy_model(mdl)
            zero["offset"] = F(0)
            r = X.solve(zero, cost)
            ends.append(fx(sign * r[1]) if r[0] == "optimal" else r[0])
        out.append("[%s, %s]" % (ends[0], ends[1]))
    print("    y%d = x%d: model %s | patched reduced %s%s" % (k, j, out[0], out[1], "" if out[0] == out[1] else "   DIFFERENT"))

# value of each record against the model: range of the fixed column over the model, and the optimum with it fixed
print("fixed records against the model (exact): range of the column over the model; the model's optimum with the column at the value")
for j, v in list(fixed_before.items()) + list(fixed_after.items()):
    ends = []
    for sign in (1, -1):
        cost = [F(0)] * len(model["cols"])
        cost[j] = F(sign)
        zero = X.copy_model(model)
        zero["offset"] = F(0)
        r = X.solve(zero, cost)
        ends.append(fx(sign * r[1]) if r[0] == "optimal" else r[0])
    pinned = X.copy_model(model)
    pinned["cols"][j][0] = v
    pinned["cols"][j][1] = v
    r = X.solve(pinned)
    print("    x%d = %s: range [%s, %s]; optimum with it fixed %s%s" % (
        j, fx(v), ends[0], ends[1], brief(r), "" if r[0] == base[0] and (r[0] != "optimal" or r[1] == base[1]) else "   LOSES THE OPTIMUM"))

# the oracle's points of the patched run (hexadecimal doubles), exact in the model
pfile = os.path.join(here, "out", seed + "." + os.environ.get("PATCHED", "patched_one") + ".run.txt")
if os.path.exists(pfile):
    text = open(pfile).read()

    def point(title):
        m = re.search(re.escape(title) + r": (.*)", text)
        return [F(float.fromhex(t)) for t in m.group(1).split()]

    print("points of the oracle (b10_driver --fix-side, hexadecimal doubles), judged exactly:")
    x = point("  its postsolved point (hex)")
    v = X.violations(model, x)
    obj = X.objective(model, x)
    print("    postsolved optimum of the patched reduced model: %s" % " ".join(fx(t) for t in x))
    print("    in the model: row violation %s = %.17g (row %d, factor %s: %.3g in the units of its base row), bound violation %s, integrality %s" % (
        fx(v[0]), float(v[0]), v[1], fx(row_scales[v[1]]) if v[1] >= 0 else "-", float(v[0] / row_scales[v[1]]) if v[1] >= 0 else 0.0, fx(v[2]), fx(v[4])))
    print("    objective %s; minus the exact model optimum: %s (%.3g)" % (fx(obj), fx(obj - base[1]), float(obj - base[1])))
    xb = point("  base optimal point (hex)")
    v = X.violations(model, xb)
    print("    the oracle's base optimum (doubles) in the model: row violation %s = %.17g, bound violation %s; objective - exact optimum %s" % (
        fx(v[0]), float(v[0]), fx(v[2]), fx(X.objective(model, xb) - base[1])))
    yc = point("  crushed (hex)")
    v = X.violations(patched, yc)
    print("    it crushed, in the patched reduced model: row violation %s, bound violation %s, integrality %s, objective %s" % (
        fx(v[0]), fx(v[2]), fx(v[4]), fx(X.objective(patched, yc))))
    k = 0
    worst = F(0)
    for m in re.finditer(r"    postsolved \(hex\): (.*)", text):
        xp = [F(float.fromhex(t)) for t in m.group(1).split()]
        v = X.violations(model, xp)
        worst = max(worst, v[0], v[2], v[4])
        k += 1
    print("    %d feasible points of the patched reduced model postsolved by the engine: largest exact violation in the model (row, bound or integrality) %.17g" % (k, float(worst)))
