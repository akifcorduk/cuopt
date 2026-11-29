"""table.py <judge json> [highs json]: one line per catalogue model, for the report."""
import json, sys
rep = json.load(open(sys.argv[1]))
hs = {}
if len(sys.argv) > 2:
    for r in json.load(open(sys.argv[2]))["results"]:
        hs[r["id"]] = r
short = {"row_rules": "rows", "propagation": "prop", "tightening": "tight", "doubleton": "dbl", "parallel_rows": "par", "dual_fixing": "dfix", "simple_probing": "probe", "singleton_cols": "scol"}
def cell(r):
    s = r["status"]
    if "reduced_exact" in r:
        s += ", " + r["reduced_exact"].replace("optimal ", "opt ")
        if r["points_tested"]:
            s += ", row %.3g bound %.3g" % (r["worst_row_violation"][0], r["worst_bound_violation"][0])
    return s
print("id | exact | relaxed 1e-6 | default: verdict; status, reduced optimum, worst row / bound violation of a postsolved point | own options of the seed | exact with one family off | tol with one family off | wrong with every family off in turn | HiGHS 1.16.0 presolve; presolved optimum; solve")
for it in rep:
    res = {r["set"]: r for r in it["results"]}
    d = res.get("default")
    own = [r for r in it["results"] if r["set"] in ("seed", "only_doubleton", "only_parallel", "four", "three", "seed_dbl_off")]
    offs = {k[4:]: v["verdict"] for k, v in res.items() if k.startswith("off_")}
    ex = [short[k] for k, v in offs.items() if v == "exact"]
    tl = [short[k] for k, v in offs.items() if v == "tol"]
    wr = [short[k] for k, v in offs.items() if v == "WRONG"]
    h = hs.get(it["id"])
    htxt = "not run" if h is None else "%s; %s; %s%s" % (h["presolve"], h.get("presolved_exact", "-"), h.get("run"), (" obj %.10g row %.3g bound %.3g" % (h["point_objective"], h["row_violation"], h["bound_violation"])) if "point_objective" in h else "")
    print(" | ".join([it["id"], it["exact"].replace("optimal ", "opt "), it["relaxed_1e-6"].replace("optimal ", "opt "), "%s; %s" % (d["verdict"], cell(d)), "; ".join("%s: %s; %s" % (r["set"], r["verdict"], cell(r)) for r in own) or "-", ",".join(ex) or "-", ",".join(tl) or "-", ",".join(wr) or "-", htxt]))
