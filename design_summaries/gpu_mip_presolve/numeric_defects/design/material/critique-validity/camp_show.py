"""camp_show.py <camp json> ...: the wrong results of a campaign by kind; for the verdicts the
reading with the sides relaxed by 1e-6 and the bounds as given (rows only)."""
import json, sys
from collections import Counter, defaultdict
from fractions import Fraction as F
import atk
from atk import X, J

def rows_only(m, tol):
    r = X.copy_model(m)
    for row in r["rows"]:
        if row[1] is not None: row[1] -= tol
        if row[2] is not None: row[2] += tol
    return r

def fmt(spec):
    cs = ["x%d %s[%.9g, %.9g] c=%g" % (j, "int" if c[2] else "", c[0], c[1], c[3]) for j, c in enumerate(spec["cols"])]
    rs = []
    for lo, hi, ent in spec["rows"]:
        body = " + ".join("%.17g x%s" % (a, j) for j, a in ent.items())
        rs.append("%.17g <= %s <= %.17g" % (lo, body, hi) if lo != hi else "%s = %.17g" % (body, lo))
    return "; ".join(cs) + " | " + " ; ".join(rs)

verd = defaultdict(Counter)
shown = Counter()
show = int(sys.argv[1])
want = sys.argv[2].split(",")
total = 0
for path in sys.argv[3:]:
    d = json.load(open(path))
    total += d["count"]
    for k, item in d["wrong"].items():
        spec = item["spec"]
        spec = {"cols": [tuple(c) for c in spec["cols"]], "rows": [(r[0], r[1], {int(j): a for j, a in r[2].items()}) for r in spec["rows"]]}
        m = None
        ro = None
        for key, res in item["results"].items():
            cfg = key.split(":")[0]
            for kind in res["kinds"]:
                if kind == "verdict_within_tol":
                    if ro is None:
                        m = atk.build(spec)
                        ro = X.solve(rows_only(m, J.TOL), node_limit=600)[0]
                    verd[cfg]["rows_only_has_point" if ro == "optimal" else "only_with_bounds_relaxed(%s)" % ro] += 1
                    kind2 = "verdict_hard" if ro == "optimal" else "verdict_soft"
                else:
                    kind2 = kind
                verd[cfg]["kind:" + kind2] += 1
                if cfg + ":" + kind2 in want and shown[cfg + ":" + kind2] < show:
                    shown[cfg + ":" + kind2] += 1
                    print("[%s %s seed-file %s #%s] exact %s | relaxed %s | status %s row %s bound %s" % (cfg, kind2, path, k, item["exact"], item["relaxed"], res["status"], res.get("row"), res.get("bound")))
                    print("    " + fmt(spec))
                    for w in res["why"]:
                        print("    - " + w[:260])
print("models:", total)
for cfg, c in verd.items():
    print(cfg, dict(c))
