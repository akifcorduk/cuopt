#!/usr/bin/env python3
# exact.py <dump of hk --json> [v,v,... a point of the model]
# The model and the presolve result of the dump in exact rational arithmetic (every double is
# read as the rational it is). Own code, no part of the project's oracle.
#
# Solver: a column is enumerated when it is integer with at most 64 integer values inside its
# bounds, else a line column. A row with two infinite sides asks nothing. Every other row may
# hold at most one line column (asserted). For values of the enumerated columns, a row with a
# line column confines it to an interval, exact ends, rounded inwards for an integer column;
# the feasible set is then the union over the feasible assignments of boxes of intervals, and
# a line column is in the objective alone.
# Tested for all points of those boxes, not for samples:
#   postsolve: every feasible point of the reduced model, with the records undone (fixed_col
#     only; any other kind stops the script), satisfies every row and bound of the model.
#   crush: every feasible point of the model, without its removed columns, satisfies every row
#     and bound of the reduced model; and the largest value of
#     objective of the crushed point in the reduced model - objective of the point in the model.
import json
import math
import sys
from fractions import Fraction as F
from itertools import product

INF = float("inf")


def num(s):
    if s == "inf":
        return INF
    if s == "-inf":
        return -INF
    return F(float.fromhex(s))


def load_model(m):
    return {
        "nrows": m["nrows"],
        "ncols": m["ncols"],
        "rows": [
            [(m["col_index"][e], num(m["value"][e])) for e in range(m["row_start"][i], m["row_start"][i + 1])]
            for i in range(m["nrows"])
        ],
        "row_lower": [num(v) for v in m["row_lower"]],
        "row_upper": [num(v) for v in m["row_upper"]],
        "lower": [num(v) for v in m["col_lower"]],
        "upper": [num(v) for v in m["col_upper"]],
        "cost": [num(v) for v in m["cost"]],
        "type": m["col_type"],
        "offset": num(m["objective_offset"]),
    }


def ceil_(v):
    return v if v in (INF, -INF) else F(math.ceil(v))


def floor_(v):
    return v if v in (INF, -INF) else F(math.floor(v))


def classify(m, forced_line=()):
    """Enumerated columns with their values; the rest are line columns."""
    values = {}
    for j in range(m["ncols"]):
        lo, up = m["lower"][j], m["upper"][j]
        if j in forced_line or not m["type"][j] or lo == -INF or up == INF:
            continue
        a, b = math.ceil(lo), math.floor(up)
        if b - a + 1 <= 64:
            values[j] = [F(v) for v in range(a, b + 1)]
    return values


def box(m, values, assignment):
    """For enumerated values `assignment` (dict col -> value): None when a row without a line
    column or an interval fails, else dict line col -> (low, high), exact ends."""
    interval = {}
    for j in range(m["ncols"]):
        if j in assignment:
            continue
        lo, up = m["lower"][j], m["upper"][j]
        if m["type"][j]:
            lo, up = ceil_(lo), floor_(up)
        interval[j] = [lo, up]
    for i, row in enumerate(m["rows"]):
        L, U = m["row_lower"][i], m["row_upper"][i]
        if L == -INF and U == INF:
            continue
        line = [(j, a) for j, a in row if j not in assignment and a != 0]
        assert len(line) <= 1, ("row with two line columns", i, line)
        rest = sum((a * assignment[j] for j, a in row if j in assignment), F(0))
        if not line:
            if (L != -INF and rest < L) or (U != INF and rest > U):
                return None
            continue
        j, a = line[0]
        lo = (L - rest) / a if L != -INF else None
        up = (U - rest) / a if U != INF else None
        if a < 0:
            lo, up = up, lo
        if lo is not None:
            if m["type"][j]:
                lo = ceil_(lo)
            interval[j][0] = max(interval[j][0], lo)
        if up is not None:
            if m["type"][j]:
                up = floor_(up)
            interval[j][1] = min(interval[j][1], up)
    for j, (lo, up) in interval.items():
        if lo > up:
            return None
    return interval


def solve(m):
    values = classify(m)
    cols = sorted(values)
    feasible = []
    outcome, best, unbounded_by = "infeasible", None, set()
    for combo in product(*[values[j] for j in cols]):
        assignment = dict(zip(cols, combo))
        interval = box(m, values, assignment)
        if interval is None:
            continue
        feasible.append((assignment, interval))
        value = m["offset"] + sum(m["cost"][j] * v for j, v in assignment.items())
        ray = False
        for j, (lo, up) in interval.items():
            c = m["cost"][j]
            if c > 0:
                if lo == -INF:
                    ray = True
                    unbounded_by.add(j)
                else:
                    value += c * lo
            elif c < 0:
                if up == INF:
                    ray = True
                    unbounded_by.add(j)
                else:
                    value += c * up
        if ray:
            outcome = "unbounded"
        elif outcome != "unbounded":
            outcome = "optimal"
            best = value if best is None else min(best, value)
    return {"outcome": outcome, "optimum": best if outcome == "optimal" else None,
            "feasible": feasible, "values": values, "unbounded_by": sorted(unbounded_by)}


def show(v):
    if v in (INF, -INF):
        return str(v)
    return str(v.numerator) if v.denominator == 1 else "%d/%d" % (v.numerator, v.denominator)


def ulp(x):
    x = abs(float(x))
    return F(math.nextafter(x, INF)) - F(x)


def main():
    d = json.load(open(sys.argv[1]))
    model, base = load_model(d["model"]), load_model(d["base"])
    print("dump %s | options: %s | status %s | dual_findings %d | oracle: %s" % (
        sys.argv[1].split("/")[-1], d["options"], d["status"], d["dual_findings"],
        "ok" if d["oracle_ok"] else d["oracle"]))

    # The model that the presolve got against the base model: row i times its factor.
    rs = [num(v) for v in d["row_scale"]]
    cs = [num(v) for v in d["col_scale"]]
    assert all(c == 1 for c in cs), "a column factor other than 1 is not handled"
    same = model["lower"] == base["lower"] and model["upper"] == base["upper"] and \
        model["cost"] == base["cost"] and model["offset"] == base["offset"] and model["type"] == base["type"]
    for i in range(model["nrows"]):
        same = same and [(j, a / rs[i]) for j, a in model["rows"][i]] == base["rows"][i]
        for side in ("row_lower", "row_upper"):
            a, b = model[side][i], base[side][i]
            same = same and (a == b if a in (INF, -INF) else a / rs[i] == b)
    print("model == base model with row factors %s, exactly: %s" % ([show(r) for r in rs], same))

    integral = all(v.denominator == 1 for row in base["rows"] for _, v in row) and \
        all(v in (INF, -INF) or v.denominator in (1, 2) for v in base["lower"] + base["upper"])
    print("every coefficient of the base model is an integer, every bound an integer or a half: %s" % integral)

    orig = solve(model)
    print("MODEL exact: %s%s, feasible assignments of the enumerated columns %d, enumerated columns %s, "
          "line columns %s%s" % (
              orig["outcome"], "" if orig["optimum"] is None else " " + show(orig["optimum"]),
              len(orig["feasible"]), sorted(orig["values"]),
              [j for j in range(model["ncols"]) if j not in orig["values"]],
              ", unbounded along column(s) %s" % orig["unbounded_by"] if orig["unbounded_by"] else ""))
    if len(sys.argv) > 2:
        x = [F(float(v)) for v in sys.argv[2].split(",")]
        ok = all(model["lower"][j] <= x[j] <= model["upper"][j] and
                 (not model["type"][j] or x[j].denominator == 1) for j in range(model["ncols"]))
        for i, row in enumerate(model["rows"]):
            act = sum(a * x[j] for j, a in row)
            ok = ok and model["row_lower"][i] <= act <= model["row_upper"][i]
        obj = model["offset"] + sum(model["cost"][j] * x[j] for j in range(model["ncols"]))
        print("POINT %s: feasible for the model exactly: %s, exact objective %s" % (
            [show(v) for v in x], ok, show(obj)))
    if d["status"] in ("infeasible", "unbounded_or_infeasible"):
        right = (d["status"] == "infeasible" and orig["outcome"] == "infeasible") or \
            (d["status"] == "unbounded_or_infeasible" and orig["outcome"] != "optimal")
        print("VERDICT: status %s is %s for a model that is %s" % (
            d["status"], "RIGHT" if right else "WRONG", orig["outcome"]))
        return

    red = load_model(d["reduced"])
    col_origin, row_origin = d["col_origin"], d["row_origin"]
    fixed = {}
    for r in d["records"]:
        assert r["kind"] == "fixed_col", ("record kind not handled", r["kind"])
        fixed[r["col"]] = num(r["value"])
    assert sorted(list(fixed) + col_origin) == list(range(model["ncols"]))
    print("records: %s | kept columns (reduced index -> column) %s" % (
        ", ".join("x%d = %s" % (j, show(v)) for j, v in fixed.items()), col_origin))

    rsol = solve(red)
    print("REDUCED exact: %s%s, feasible assignments %d, enumerated (reduced index) %s%s" % (
        rsol["outcome"], "" if rsol["optimum"] is None else " " + show(rsol["optimum"]),
        len(rsol["feasible"]), sorted(rsol["values"]),
        ", unbounded along reduced column(s) %s = column(s) %s" % (
            rsol["unbounded_by"], [col_origin[j] for j in rsol["unbounded_by"]]) if rsol["unbounded_by"] else ""))

    # The offset the reduced model stands for, and the double it has.
    exact_offset = model["offset"] + sum(model["cost"][j] * v for j, v in fixed.items())
    D = red["offset"]
    print("offset: model %s + sum of cost * value over the fixed columns (%s) = %s exactly; the reduced "
          "model has the double %s; difference double - exact = %s; one unit in the last place of the "
          "double = %s, half of it %s; nearest double to the exact offset is the one stored: %s" % (
              show(model["offset"]),
              " ".join("%+d*%s" % (model["cost"][j], show(v)) for j, v in fixed.items()),
              show(exact_offset), show(D), show(D - exact_offset), show(ulp(D)), show(ulp(D) / 2),
              F(float(exact_offset)) == D))
    kept_cost_same = all(red["cost"][k] == model["cost"][col_origin[k]] for k in range(red["ncols"]))
    print("costs of the kept columns unchanged: %s" % kept_cost_same)
    for j, v in fixed.items():
        c, lo, up = model["cost"][j], model["lower"][j], model["upper"][j]
        if model["type"][j]:
            lo, up = ceil_(lo), floor_(up)
        where = "its only value" if lo == up else "lower bound" if v == lo else "upper bound" if v == up else "inside"
        best = (lo if c > 0 else up if c < 0 else v)
        print("  fixed x%d = %s: bounds [%s, %s], cost %s, at %s; the bound its cost prefers is %s; "
              "rows with it: %s" % (j, show(v), show(lo), show(up), show(c), where, show(best),
                                    [(i, show(a), "free row" if model["row_lower"][i] == -INF and
                                      model["row_upper"][i] == INF else "row with a side")
                                     for i, row in enumerate(model["rows"]) for jj, a in row if jj == j]))

    # Postsolve: every feasible point of the reduced model, undone, in the model.
    worst_post, post_points = F(0), 0
    for assignment, interval in rsol["feasible"]:
        post_points += 1
        # The values of the model's columns: enumerated and fixed ones as numbers, the kept
        # line columns as their intervals of the reduced model.
        known = dict(fixed)
        known.update({col_origin[k]: v for k, v in assignment.items()})
        line = {col_origin[k]: iv for k, iv in interval.items()}
        for j, v in known.items():
            lo, up = model["lower"][j], model["upper"][j]
            if v < lo:
                worst_post = max(worst_post, lo - v)
            if v > up:
                worst_post = max(worst_post, v - up)
            if model["type"][j] and v.denominator != 1:
                worst_post = max(worst_post, F(1))
        for j, (lo, up) in line.items():
            if lo < model["lower"][j] or up > model["upper"][j]:
                worst_post = INF
        for i, row in enumerate(model["rows"]):
            L, U = model["row_lower"][i], model["row_upper"][i]
            if L == -INF and U == INF:
                continue
            rest = sum((a * known[j] for j, a in row if j in known), F(0))
            free = [(j, a) for j, a in row if j not in known]
            assert len(free) <= 1
            if not free:
                lo_act = up_act = rest
            else:
                j, a = free[0]
                ends = [a * e if e not in (INF, -INF) else (e if a > 0 else -e) for e in line[j]]
                lo_act, up_act = rest + min(ends), rest + max(ends)
            if L != -INF and lo_act < L:
                worst_post = max(worst_post, L - lo_act)
            if U != INF and up_act > U:
                worst_post = max(worst_post, up_act - U)
    print("POSTSOLVE exact: %d feasible assignments of the reduced model, each with the whole box of "
          "its line columns: largest violation of a row or bound of the model %s" % (
              post_points, show(worst_post)))

    # Crush: every feasible point of the model, without the fixed columns, in the reduced model.
    kept_index = {j: k for k, j in enumerate(col_origin)}
    red_enum = {k for k in range(red["ncols"]) if col_origin[k] in orig["values"]}
    worst_crush, sup_d, sup_at, crush_points = F(0), None, None, 0
    for assignment, interval in orig["feasible"]:
        crush_points += 1
        r_assign = {kept_index[j]: v for j, v in assignment.items() if j in kept_index}
        assert set(r_assign) == red_enum
        for k, v in r_assign.items():
            if v < red["lower"][k]:
                worst_crush = max(worst_crush, red["lower"][k] - v)
            if v > red["upper"][k]:
                worst_crush = max(worst_crush, v - red["upper"][k])
        r_box = box(red, None, r_assign)
        if r_box is None:
            worst_crush = INF
        else:
            for j, (lo, up) in interval.items():
                if j in kept_index:
                    jlo, jup = r_box[kept_index[j]]
                    if lo < jlo or up > jup:
                        worst_crush = INF
        # d = objective of the crushed point - objective of the point, largest over the box.
        dd = D - model["offset"]
        for j, v in assignment.items():
            if j in kept_index:
                dd += (red["cost"][kept_index[j]] - model["cost"][j]) * v
            else:
                dd -= model["cost"][j] * v
        at = dict(assignment)
        for j, (lo, up) in interval.items():
            coefficient = (red["cost"][kept_index[j]] - model["cost"][j]) if j in kept_index else -model["cost"][j]
            if coefficient > 0:
                dd = INF if up == INF else dd + coefficient * up
                at[j] = up
            elif coefficient < 0:
                dd = INF if lo == -INF else dd + coefficient * lo
                at[j] = lo
            else:
                at[j] = "any"
        if sup_d is None or dd > sup_d:
            sup_d, sup_at = dd, at
    print("CRUSH exact: %d feasible assignments of the model, each with the whole box of its line "
          "columns: largest violation of a row or bound of the reduced model %s; largest (objective of "
          "the crushed point in the reduced model with its stored offset - objective of the point) = %s, "
          "at %s" % (crush_points, show(worst_crush), show(sup_d),
                     {j: (v if v == "any" else show(v)) for j, v in sorted(sup_at.items())}))
    print("  the same with the exact offset %s in the place of the stored double: %s" % (
        show(exact_offset), show(sup_d - (D - exact_offset))))
    wrong = []
    if rsol["outcome"] != orig["outcome"]:
        wrong.append("outcome %s against %s" % (rsol["outcome"], orig["outcome"]))
    if orig["outcome"] == "optimal" and rsol["optimum"] - (D - exact_offset) != orig["optimum"]:
        wrong.append("optimum")
    if worst_post > F(1, 10**6):
        wrong.append("postsolved point")
    if worst_crush > F(1, 10**6):
        wrong.append("crushed point infeasible")
    if sup_d - (D - exact_offset) > 0:
        wrong.append("crushed objective higher beyond the offset")
    if wrong:
        print("VERDICT: WRONG: " + "; ".join(wrong))
    elif sup_d > 0:
        print("VERDICT: RIGHT up to the offset: outcome kept, postsolve and crush exact, and a crushed "
              "point costs at most %s more than its point, which is exactly what the stored offset, one "
              "double, differs by from the offset it stands for (%s of %s allowed by half a unit in the "
              "last place)" % (show(sup_d), show(abs(D - exact_offset)), show(ulp(D) / 2)))
    else:
        print("VERDICT: RIGHT, exactly")


main()
