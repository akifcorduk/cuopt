import json
from collections import defaultdict
files = {
 "engine": "repro/out/release.json",
 "ledger": "design-ledger/out/j_final.json",
 "exact1279": "design-exact/judge/m1279.json",
 "exact1535": "design-exact/judge/m1535.json",
 "units": "design-units/out/all2047.json",
}
for k, p in files.items():
    d = json.load(open(p))
    w = defaultdict(list); t = defaultdict(list)
    for it in d:
        for r in it["results"]:
            if r["verdict"] == "WRONG":
                w[it["id"]].append(r["set"])
            if r["verdict"] == "tol" and r["set"] == "default":
                t[it["id"]].append(r["set"])
    print("=====", k, "WRONG ids:", len(w))
    for i, s in w.items():
        print("   %-48s %s" % (i[:48], ("ALL(%d)" % len(s)) if len(s) >= 9 else ",".join(x.replace("off_", "-") for x in s)))
    print("   tol at default:", "; ".join(i[:28] for i in t))
