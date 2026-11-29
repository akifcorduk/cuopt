"""sum_syn.py <runs dir> <base dir name> <other dir name>...: hashes, sizes, SYN counters against the base"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
def load(d):
    out = {}
    for f in sorted(d.glob("*.json")):
        r = json.load(open(f))
        red = r.get("reduced") or {}
        c = {}
        ef = d / (f.stem + ".err")
        if ef.exists():
            w = ef.read_text().split()
            if w and w[0] == "SYN":
                for k in range(1, len(w) - 1, 2):
                    try: c[w[k]] = float(w[k + 1])
                    except ValueError: pass
        out[f.stem] = dict(status=r["status"], hash=r.get("hash"), rows=red.get("rows"), cols=red.get("cols"), nnz=red.get("nnz"), fp=r.get("fixed_point"), c=c)
    return out
base = load(root / sys.argv[2])
for name in sys.argv[3:]:
    run = load(root / name)
    st = [n for n in base if run[n]["status"] != base[n]["status"]]
    hs = [n for n in base if run[n]["hash"] != base[n]["hash"]]
    d = {k: sum((run[n][k] or 0) - (base[n][k] or 0) for n in base) for k in ("rows", "cols", "nnz")}
    fp = (sum(1 for n in base if base[n]["fp"]), sum(1 for n in base if run[n]["fp"]))
    tot = {}
    for n in run:
        for k, v in run[n]["c"].items():
            tot[k] = max(tot.get(k, 0), v) if k.startswith("worst") else tot.get(k, 0) + v
    print("%s vs %s: %d instances; status differs %s; hash differs %d %s; rows %+d cols %+d nnz %+d; fixed points %d -> %d" % (name, sys.argv[2], len(base), st, len(hs), hs[:12], d["rows"], d["cols"], d["nnz"], fp[0], fp[1]))
    print("   counters:", {k: (int(v) if not k.startswith("worst") else v) for k, v in tot.items()})
    for n in hs:
        if (run[n]["rows"], run[n]["cols"], run[n]["nnz"]) != (base[n]["rows"], base[n]["cols"], base[n]["nnz"]):
            print("     sizes differ:", n, run[n]["rows"] - base[n]["rows"], run[n]["cols"] - base[n]["cols"], run[n]["nnz"] - base[n]["nnz"])
    w = sorted(((run[n]["c"].get("cont_fail", 0), run[n]["c"].get("int_fail", 0), run[n]["c"].get("int_tol_used", 0), n) for n in run), reverse=True)[:8]
    print("   most cont_fail/int_fail/int_tol_used:", [(n, int(a), int(b), int(c)) for a, b, c, n in w if a or b or c])
