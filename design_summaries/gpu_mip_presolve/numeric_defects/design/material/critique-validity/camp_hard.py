"""The hard wrong results of the campaigns (a point off by more than 1e-6, a status for a model
with a point, a reduced model without the optimum) per prototype, with the families whose
switching off makes the result right."""
import json, sys, io, contextlib
from collections import Counter, defaultdict
import atk
from atk import X, J, CONFIGS, EXTRA
paths = ["out/camp_%d.json" % s for s in (11, 12, 21, 22, 23, 24)]
HARD = ("point_off", "status_wrong", "reduced_infeasible", "no_reading")
agg = defaultdict(Counter)
total = 0
cases = defaultdict(list)
for p in paths:
    d = json.load(open(p))
    total += d["count"]
    for cfg, t in d["tally"].items():
        for k, v in t.items():
            agg[cfg][k] += v
    for cfg, t in d["kinds"].items():
        for k, v in t.items():
            agg[cfg]["kind:" + k] += v
    for key, item in d["wrong"].items():
        for rk, res in item["results"].items():
            cfg = rk.split(":")[0]
            hk = [k for k in res["kinds"] if k in HARD]
            if hk and cfg in ("ledger", "units", "exact1279"):
                cases[cfg].append((p, key, hk, item, res))
print("models", total)
for cfg in agg:
    print(cfg, dict(sorted(agg[cfg].items())))
fams = ["row_rules", "propagation", "tightening", "doubleton", "parallel_rows", "dual_fixing", "simple_probing", "singleton_cols"]
cfgmap = {c[0]: c for c in CONFIGS}
for cfg, lst in cases.items():
    print("=====", cfg, len(lst), "hard results")
    sig = Counter()
    for p, key, hk, item, res in lst:
        spec = item["spec"]
        spec = {"cols": [tuple(c) for c in spec["cols"]], "rows": [(r[0], r[1], {int(j): a for j, a in r[2].items()}) for r in spec["rows"]]}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = atk.judge_model("x", spec, [cfgmap[cfg], cfgmap["engine"]], None, False)
        r = out["results"].get(cfg, {})
        fixed = [f for f in fams if r.get("off_" + f, {}).get("verdict") in ("exact", "tol")]
        eng = out["results"].get("engine", {}).get("default", {}).get("verdict")
        w = res.get("row"), res.get("bound")
        s = "%s | fixed by off: %s | engine %s" % ("+".join(hk), ",".join(fixed) or "none", eng)
        sig[s] += 1
        print("  %s #%s %s row %.3g bound %.3g" % (p[9:-5], key, s, (w[0] or [0])[0], (w[1] or [0])[0]))
    for s, n in sig.most_common():
        print("   %3d  %s" % (n, s))
