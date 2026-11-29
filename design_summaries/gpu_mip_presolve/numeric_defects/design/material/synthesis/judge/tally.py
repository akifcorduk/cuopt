import json, sys
from collections import Counter
for p in sys.argv[1:]:
    d = json.load(open(p))
    allc, defc = Counter(), Counter()
    wd = []
    for m in d:
        for r in m["results"]:
            allc[r["verdict"]] += 1
            if r["set"] == "default":
                defc[r["verdict"]] += 1
                if r["verdict"] == "WRONG":
                    wd.append((m["id"], r["status"], (r.get("wrong_because") or [""])[0][:110]))
    print(p.split("/")[-1], "models", len(d), "all", dict(allc), "default", dict(defc))
    if "-v" in sys.argv or True:
        for w in wd: print("    WRONG default:", w)
