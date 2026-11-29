"""highs_run.py <hs_driver binary> <out prefix>

The catalogue models that fit HiGHS (no finite bound or side of 1e20 or more, which HiGHS reads
as infinite) through the stock HiGHS library: the presolve alone (status; the exact optimum of
the presolved model against the exact optimum of the model) and the whole solve with default
options (status, objective, largest row and bound violation of the returned point, exact).
"""
import json
import subprocess
import sys
from fractions import Fraction as F

import catalogue as C
import exact as X

TOL = F(1, 10**6)
BIG = F(10) ** 20


def fits(m):
    vals = []
    for c in m["cols"]:
        vals += [c[0], c[1], c[3]]
    for e, lo, hi in m["rows"]:
        vals += [lo, hi] + list(e.values())
    return all(v is None or abs(v) < BIG for v in vals)


def brief(r):
    return "optimal %.17g" % float(r[1]) if r[0] == "optimal" else r[0]


def main():
    driver, prefix = sys.argv[1], sys.argv[2]
    entries = C.entries()
    lines, used = [], []
    for k, e in enumerate(entries):
        e["key"] = "m%d" % k
        if not fits(e["model"]):
            continue
        used.append(e)
        lines += X.write_tagged(e["key"], e["model"]) + ["E"]
    out = subprocess.run([driver], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    res, cur = {}, None
    for line in out.splitlines():
        w = line.split()
        if w[0] == "HRES":
            cur = res.setdefault(w[1], {"presolve": w[2], "version": w[3], "githash": w[4], "model": None})
        elif w[0] == "RM":
            cur["model"] = {"cols": [], "rows": [], "offset": X.num(w[3])}
        elif w[0] == "RC":
            cur["model"]["cols"].append([X.num(w[2]), X.num(w[3]), w[4] == "1", X.num(w[5])])
        elif w[0] == "RR":
            n = int(w[3])
            cur["model"]["rows"].append([{int(w[4 + 2 * k]): X.num(w[5 + 2 * k]) for k in range(n)}, X.num(w[1]), X.num(w[2])])
        elif w[0] == "HRUN":
            cur["run"] = w[2]
            cur["objective"] = float.fromhex(w[3]) if w[3] not in ("inf", "-inf") else float(w[3])
        elif w[0] == "HX":
            cur["x"] = [X.num(v) for v in w[1:]]
    report, text = [], []
    skipped = [e["id"] for e in entries if e not in used]
    for e in used:
        m, r = e["model"], res[e["key"]]
        base = X.solve(m)
        rel = X.solve(X.relaxed(m, TOL))
        item = {"id": e["id"], "class": e["cls"], "exact": brief(base), "relaxed_1e-6": brief(rel), "presolve": r["presolve"], "run": r.get("run"), "objective": r.get("objective")}
        line = "%-44s exact %-28s | presolve %-22s" % (e["id"][:44], brief(base), r["presolve"])
        if r["model"] is not None:
            red = X.solve(r["model"])
            item["presolved"] = "%d rows %d cols" % (len(r["model"]["rows"]), len(r["model"]["cols"]))
            item["presolved_exact"] = brief(red)
            line += " %s: %s" % (item["presolved"], brief(red))
        line += " | run %s" % r.get("run")
        if r.get("x") is not None:
            rv, ri, cv, cj, iv = X.violations(m, r["x"])
            item["row_violation"], item["bound_violation"], item["integer_violation"] = float(rv), float(cv), float(iv)
            item["point_objective"] = float(X.objective(m, r["x"]))
            line += " obj %.17g, row %.3g bound %.3g int %.3g" % (item["point_objective"], float(rv), float(cv), float(iv))
        report.append(item)
        text.append(line)
    text.append("not run (a finite bound or side of 1e20 or more, infinite for HiGHS): %d models: %s" % (len(skipped), "; ".join(skipped)))
    text.append("HiGHS %s githash %s" % (res[used[0]["key"]]["version"], res[used[0]["key"]]["githash"]))
    json.dump({"results": report, "not_run": skipped}, open(prefix + ".json", "w"), indent=1)
    open(prefix + ".txt", "w").write("\n".join(text) + "\n")
    print("\n".join(text))


main()
