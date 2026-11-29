"""judge_table.py <judge dir> <mask> ... : per catalogue model the verdict of each option set, per mask."""
import json, sys
d = sys.argv[1]; masks = sys.argv[2:]
reps = {m: {it["id"]: it for it in json.load(open("%s/m%s.json" % (d, m)))} for m in masks}
ids = list(reps[masks[0]].keys())
def line(r):
    s = "%s %s" % (r["verdict"], r["status"])
    if "reduced_exact" in r:
        s += " [%s; red.opt %s; row %.3g bound %.3g]" % (r["reduced"], r["reduced_exact"].replace("optimal ", ""), r["worst_row_violation"][0], r["worst_bound_violation"][0])
    return s
tot = {m: {} for m in masks}
for i in ids:
    it0 = reps[masks[0]][i]
    print("== %s | exact %s | relaxed %s" % (i, it0["exact"], it0["relaxed_1e-6"]))
    sets = [r["set"] for r in it0["results"]]
    for s in sets:
        rows = []
        for m in masks:
            r = next((r for r in reps[m][i]["results"] if r["set"] == s), None)
            rows.append(r)
            if r is not None:
                tot[m][r["verdict"]] = tot[m].get(r["verdict"], 0) + 1
        if s.startswith("off_") or s == "primal":
            vs = [r["verdict"] if r else "-" for r in rows]
            if len(set(vs)) > 1 or "WRONG" in vs:
                print("   %-22s %s" % (s, " | ".join("m%s %s" % (m, v) for m, v in zip(masks, vs))))
            continue
        for m, r in zip(masks, rows):
            print("   %-22s m%-4s %s" % (s, m, line(r) if r else "-"))
print("TOTAL verdicts over all models and option sets:", tot)
