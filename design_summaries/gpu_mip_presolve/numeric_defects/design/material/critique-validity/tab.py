import json, sys
from collections import Counter
def load(p):
    d = json.load(open(p))
    out = {}
    for it in d:
        for r in it["results"]:
            out[(it["id"], r["set"])] = r
    return d, out
files = {
 "engine": "repro/out/release.json",
 "ledger_final": "design-ledger/out/j_final.json",
 "ledger_default": "design-ledger/out/j_default.json",
 "exact_1279": "design-exact/judge/m1279.json",
 "exact_1535": "design-exact/judge/m1535.json",
 "exact_255": "design-exact/judge/m255.json",
 "units_2047": "design-units/out/all2047.json",
}
tabs = {}
for k, p in files.items():
    d, o = load(p)
    tabs[k] = (d, o)
    c_def = Counter(r["verdict"] for (i, s), r in o.items() if s == "default")
    c_all = Counter(r["verdict"] for r in o.values())
    print(k, "default", dict(c_def), "all", dict(c_all), "n", len(o))
if len(sys.argv) > 1:
    ids = [it["id"] for it in tabs["engine"][0]]
    keys = list(files)
    for i in ids:
        sets = [r["set"] for r in next(it for it in tabs["engine"][0] if it["id"] == i)["results"]]
        for s in sets:
            row = []
            for k in keys:
                r = tabs[k][1].get((i, s))
                row.append("-" if r is None else r["verdict"][:5])
            if sys.argv[1] == "all" or any(v == "WRONG" for v in row[1:]):
                print("%-50s %-18s %s" % (i[:50], s[:18], " ".join("%-6s" % v for v in row)))
