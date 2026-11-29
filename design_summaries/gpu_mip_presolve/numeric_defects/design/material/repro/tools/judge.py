"""judge.py <driver binary> <out prefix> [filter]

Every model of the catalogue (tools/catalogue.py) through the engine (tools/rp_driver.cpp) at
the defaults, in primal-only mode, with each built family off in turn and in the model's own
option sets (the options of its campaign seed), judged in exact rational arithmetic:

  exact      the status and the optimum of the model as the doubles say (branch and bound over an
             exact simplex method)
  relaxed    the same with every side and bound moved outward by the feasibility tolerance 1e-6
  tightened  the same with the sides of inequalities and the bounds of continuous columns moved
             inward by 1e-6 (equations and integer bounds stay)
  per result the status; the exact optimum of the reduced model; test points of the reduced model
             (its exact optimal point and, per reduced column, a point with the smallest and one
             with the largest value of that column), postsolved by the engine, with the largest
             row and bound violation in the model, exactly; the exact optimal point of the model
             and the points of the oracle's failure lines, crushed.

A result is "exact" when the status fits the exact one, the reduced optimum is the exact optimum
within 1e-9 (relative to max(1, |optimum|)) and no test point is off by more than 1e-6.
It is "tol" (right in a reading within the tolerance) when it is not exact, no test point is off
by more than 1e-6, and the postsolved optimal point of the reduced model is an optimal point of
the witness reading: the model with every side and every bound of a continuous column moved to
the value of that point there, by at most 1e-6 either way (exact.witness; the reading within the
tolerance that keeps the engine's point and cuts the most).
"infeasible" follows rules.hpp (a): it is right only when the model relaxed by 1e-6 has no point.
Otherwise the result is "WRONG".
Writes <out prefix>.json (everything) and <out prefix>.txt (the table).
"""

import json
import subprocess
import sys
from fractions import Fraction as F

import catalogue as C
import exact as X

TOL = F(1, 10**6)
EQ = F(1, 10**9)
FAMILIES = ["row_rules", "propagation", "tightening", "doubleton", "parallel_rows", "dual_fixing", "simple_probing", "singleton_cols"]


def parse(text):
    results, block, current = {}, [], None
    for line in text.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "RES":
            current = {
                "set": w[2],
                "status": w[3],
                "fp": int(w[5]),
                "dual": int(w[7]),
                "rounds": int(w[9]),
                "findings": [int(v) for v in w[11:21]],
                "primal": int(w[22]),
                "enabled": w[24],
                "model": None,
                "origin": [],
                "ps": [],
                "cr": [],
                "sc": None,
            }
            block.append(current)
        elif w[0] == "SC":
            current["sc"] = (w[2] == "1", line)
        elif w[0] == "RM":
            current["model"] = {"cols": [], "rows": [], "offset": X.num(w[3])}
        elif w[0] == "RC":
            current["origin"].append(int(w[1]))
            current["model"]["cols"].append([X.num(w[2]), X.num(w[3]), w[4] == "1", X.num(w[5])])
        elif w[0] == "RR":
            n = int(w[3])
            entries = {int(w[4 + 2 * k]): X.num(w[5 + 2 * k]) for k in range(n)}
            current["model"]["rows"].append([entries, X.num(w[1]), X.num(w[2])])
        elif w[0] == "PS":
            current["ps"].append([X.num(v) for v in w[2:]])
        elif w[0] == "CR":
            current["cr"].append([X.num(v) for v in w[2:]])
        elif w[0] == "END":
            results[w[1]] = block
            block = []
        elif w[0] == "BAD":
            results[w[1]] = None
            block = []
    return results


def run(driver, lines):
    return subprocess.run([driver, "run"], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout


def fl(v):
    return None if v is None else float(v)


def brief(r):
    if r[0] == "optimal":
        return "optimal %.17g" % float(r[1])
    return r[0]


def test_points(red, solved):
    """The exact optimal point and, per column, a point with its smallest and largest value."""
    points = []
    if solved[0] == "optimal":
        points.append(("optimum", solved[2]))
    n = len(red["cols"])
    if solved[0] in ("optimal", "unbounded") and n <= 12:
        for j in range(n):
            for sign, name in ((1, "min"), (-1, "max")):
                cost = [F(0)] * n
                cost[j] = F(sign)
                r = X.solve(red, cost)
                if r[0] == "optimal":
                    points.append(("%s x%d" % (name, j), r[2]))
    return points


def judge_result(m, base, rel, tight, res):
    out = {"set": res["set"], "status": res["status"], "fp": res["fp"], "dual": res["dual"], "findings": res["findings"], "structure_silent": None if res["sc"] is None else res["sc"][0]}
    why_exact, why_wrong = [], []
    status = res["status"]
    if status in ("infeasible", "unbounded_or_infeasible"):
        ok = base[0] == "infeasible" or (status == "unbounded_or_infeasible" and base[0] == "unbounded")
        if not ok:
            why_exact.append("engine: %s, exact: %s" % (status, brief(base)))
            why_wrong.append("%s for a model with %s (relaxed by 1e-6: %s, tightened by 1e-6: %s)" % (status, brief(base), brief(rel), brief(tight)))
        elif status == "infeasible" and rel[0] != "infeasible":
            why_wrong.append("infeasible in exact terms, but the model relaxed by 1e-6 has a point (%s): against rules.hpp (a)" % brief(rel))
        return out, why_exact, why_wrong
    red = res["model"]
    solved = res["red_solved"]
    out["reduced"] = "%d rows %d cols" % (len(red["rows"]), len(red["cols"]))
    out["reduced_exact"] = brief(solved)
    if solved[0] == "limit" or base[0] == "limit":
        out["note"] = "not judged: node limit of the exact solver"
        return out, why_exact, why_wrong
    deviates = False
    if solved[0] != base[0]:
        why_exact.append("reduced model: %s, exact: %s" % (brief(solved), brief(base)))
        deviates = True
        if solved[0] != "optimal":
            if solved[0] == "infeasible" and rel[0] != "infeasible":
                why_wrong.append("reduced model infeasible, the model relaxed by 1e-6 has a point (%s; exact %s)" % (brief(rel), brief(base)))
            elif solved[0] == "unbounded":
                why_wrong.append("reduced model unbounded, exact %s" % brief(base))
    elif solved[0] == "optimal":
        diff = solved[1] - base[1]
        out["optimum_diff"] = float(diff)
        if abs(diff) > EQ * max(1, abs(base[1])):
            why_exact.append("reduced optimum %.17g, exact %.17g (diff %.6g)" % (float(solved[1]), float(base[1]), float(diff)))
            deviates = True
    out["deviates"] = deviates
    # postsolved test points
    worst_row, worst_col, worst_int = (F(0), "", -1), (F(0), "", -1), F(0)
    pts = []
    for (name, z), x in zip(res["points"], res["ps"]):
        rv, ri, cv, cj, iv = X.violations(m, x)
        entry = {"point": name, "row_violation": float(rv), "row": ri, "bound_violation": float(cv), "col": cj, "integer_violation": float(iv), "x": [float(v) for v in x]}
        if name == "optimum":
            entry["objective"] = float(X.objective(m, x))
            out["postsolved_optimum"] = entry
            if solved[0] == "optimal":
                od = X.objective(m, x) - solved[1]
                out["postsolved_objective_diff"] = float(od)
        pts.append(entry)
        if rv > worst_row[0]:
            worst_row = (rv, name, ri)
        if cv > worst_col[0]:
            worst_col = (cv, name, cj)
        worst_int = max(worst_int, iv)
    out["points_tested"] = len(pts)
    out["worst_row_violation"] = [float(worst_row[0]), worst_row[1], worst_row[2]]
    out["worst_bound_violation"] = [float(worst_col[0]), worst_col[1], worst_col[2]]
    out["worst_integer_violation"] = float(worst_int)
    out["points"] = pts
    if worst_row[0] > TOL or worst_col[0] > TOL or worst_int > TOL:
        out["row_excess_over_1e-6"] = float(worst_row[0] - TOL)
        text = "a postsolved point of the reduced model is off: row %.9g (row %d, point %s), bound %.9g (col %d, point %s), integer %.3g" % (
            float(worst_row[0]),
            worst_row[2],
            worst_row[1],
            float(worst_col[0]),
            worst_col[2],
            worst_col[1],
            float(worst_int),
        )
        why_exact.append(text)
        why_wrong.append(text)
    # the witness reading for a result that deviates, has an optimal point and no point off
    points_off = worst_row[0] > TOL or worst_col[0] > TOL or worst_int > TOL
    if deviates and not points_off and solved[0] == "optimal" and res["ps"] and res["points"] and res["points"][0][0] == "optimum":
        xe = res["ps"][0]
        value = X.objective(m, xe)
        w = X.solve(X.witness(m, xe, TOL))
        out["witness_reading"] = brief(w)
        if not (w[0] == "optimal" and w[1] >= value - EQ * max(1, abs(value))):
            why_wrong.append(
                "no reading within 1e-6 that keeps the engine's point makes it optimal: its objective %.17g, the witness reading has %s (exact %s, relaxed %s, tightened %s)"
                % (float(value), brief(w), brief(base), brief(rel), brief(tight))
            )
    # crushed points of the model
    crushed = []
    for (name, p), z in zip(res["crush_points"], res["cr"]):
        rv, ri, cv, cj, iv = X.violations(red, z)
        d = X.objective(red, z) - X.objective(m, p)
        entry = {"point": name, "row_violation": float(rv), "bound_violation": float(cv), "integer_violation": float(iv), "objective_model": float(X.objective(m, p)), "objective_diff": float(d)}
        crushed.append(entry)
        if rv > TOL or cv > TOL or iv > TOL:
            entry["off"] = True
            out.setdefault("crush_notes", []).append("crushed %s is off in the reduced model: row %.6g bound %.6g" % (name, float(rv), float(cv)))
        elif d > EQ * max(1, abs(X.objective(m, p))):
            entry["higher"] = True
            out.setdefault("crush_notes", []).append("crushed %s has the higher objective by %.6g" % (name, float(d)))
    out["crushed"] = crushed
    return out, why_exact, why_wrong


def main():
    driver, prefix = sys.argv[1], sys.argv[2]
    pick = sys.argv[3] if len(sys.argv) > 3 else None
    entries = [e for e in C.entries() if pick is None or pick in e["id"]]
    lines = []
    for k, e in enumerate(entries):
        e["key"] = "m%d" % k
        e["lines"] = X.write_tagged(e["key"], e["model"]) + e["own"]
        lines += e["lines"] + ["E"]
    first = parse(run(driver, lines))
    lines = []
    for e in entries:
        m = e["model"]
        e["base"] = X.solve(m)
        e["rel"] = X.solve(X.relaxed(m, TOL))
        e["tight"] = X.solve(X.tightened(m, TOL))
        crush = []
        if e["base"][0] == "optimal":
            crush.append(("exact optimal point", [F(float(v)) for v in e["base"][2]]))
        for p in e["points"]:
            rv, _, cv, _, iv = X.violations(m, p)
            if rv <= TOL and cv <= TOL and iv <= TOL:
                crush.append(("oracle's point", p))
        e["crush_points"] = crush
        lines += e["lines"]
        block = first.get(e["key"]) or []
        for res in block:
            res["points"] = []
            if res["model"] is None:
                continue
            res["red_solved"] = X.solve(res["model"])
            res["points"] = test_points(res["model"], res["red_solved"])
            for name, z in res["points"]:
                lines.append("Q %s %s" % (res["set"], " ".join(X.hexf(v) for v in z)))
        for name, p in crush:
            lines.append("P " + " ".join(X.hexf(v) for v in p))
        lines.append("E")
    second = parse(run(driver, lines))
    report = []
    text = []
    for e in entries:
        block1, block2 = first.get(e["key"]) or [], second.get(e["key"]) or []
        if not block1:
            text.append("== %s: THE DRIVER REJECTED THE MODEL (not well formed)" % e["id"])
        item = {"id": e["id"], "class": e["cls"], "note": e["note"], "exact": brief(e["base"]), "relaxed_1e-6": brief(e["rel"]), "tightened_1e-6": brief(e["tight"]), "exact_point": [float(v) for v in e["base"][2]] if e["base"][0] == "optimal" else None, "results": []}
        text.append("== %s [%s]%s" % (e["id"], e["cls"], (" (" + e["note"] + ")") if e["note"] else ""))
        text.append("   exact: %s | relaxed by 1e-6: %s | tightened by 1e-6: %s" % (item["exact"], item["relaxed_1e-6"], item["tightened_1e-6"]))
        for r1, r2 in zip(block1, block2):
            r2["red_solved"] = r1.get("red_solved")
            r2["points"] = r1["points"]
            r2["crush_points"] = e["crush_points"]
            out, why_exact, why_wrong = judge_result(e["model"], e["base"], e["rel"], e["tight"], r2)
            out["verdict"] = "WRONG" if why_wrong else ("tol" if why_exact else "exact")
            out["not_exact_because"] = why_exact
            out["wrong_because"] = why_wrong
            item["results"].append(out)
            line = "   %-20s %-5s %-24s" % (out["set"], out["verdict"], out["status"])
            if "reduced_exact" in out:
                line += " reduced %s: %s" % (out["reduced"], out["reduced_exact"])
                line += " | row %.3g bound %.3g (%d points)" % (out["worst_row_violation"][0], out["worst_bound_violation"][0], out["points_tested"])
            if out.get("structure_silent") is False:
                line += " | structure check not silent"
            if out.get("note"):
                line += " | " + out["note"]
            text.append(line)
            for w in (why_wrong or why_exact) + out.get("crush_notes", []):
                text.append("        - " + w)
        verdicts = {r["set"]: r["verdict"] for r in item["results"]}
        item["default"] = verdicts.get("default")
        item["right_with_family_off"] = [f for f in FAMILIES if verdicts.get("off_" + f) == "exact"]
        item["tol_with_family_off"] = [f for f in FAMILIES if verdicts.get("off_" + f) == "tol"]
        text.append("   default: %s | exact with one family off: %s | within the tolerance with one family off: %s" % (item["default"], ", ".join(item["right_with_family_off"]) or "none", ", ".join(item["tol_with_family_off"]) or "none"))
        report.append(item)
    json.dump(report, open(prefix + ".json", "w"), indent=1)
    open(prefix + ".txt", "w").write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
