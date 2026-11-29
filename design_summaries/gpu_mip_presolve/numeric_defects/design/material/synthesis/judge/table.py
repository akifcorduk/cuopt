import json, sys
from collections import Counter
cols = sys.argv[1:]
data = [ {m["id"]: m for m in json.load(open(p))} for p in cols ]
ids = list(data[0].keys())
def cell(m):
    d = [r for r in m["results"] if r["set"] == "default"]
    c = Counter(r["verdict"] for r in m["results"])
    dv = d[0]["verdict"] if d else "-"
    st = d[0]["status"][:10] if d else "-"
    return "%-5s %-10s W%-2d" % (dv, st, c.get("WRONG", 0))
print("%-44s" % "model", " | ".join("%-20s" % p.split("/")[-1].replace(".json","")[:20] for p in cols))
for i in ids:
    print("%-44s" % i[:44], " | ".join("%-20s" % (cell(d[i]) if i in d else "-") for d in data))
