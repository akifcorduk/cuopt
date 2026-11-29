"""summarize.py <runs dir of one set> : every mask against mask 0.
Per mask: statuses that differ, hashes that differ, sums of rows / cols / nnz, the geometric mean of
the ratios (nnz + 1) and the counters summed. Lists the instances whose sizes differ."""
import json, math, sys
from pathlib import Path

root = Path(sys.argv[1])
def load(d):
    out = {}
    for f in sorted(d.glob("*.json")):
        r = json.load(open(f))
        c = {}
        w = (d / (f.stem + ".err")).read_text().split()
        if w and w[0] == "EXACT":
            for k in range(3, len(w), 2):
                c[w[k]] = int(w[k + 1])
        red = r.get("reduced") or {}
        out[f.stem] = dict(status=r["status"], hash=r.get("hash"), rows=red.get("rows"), cols=red.get("cols"), nnz=red.get("nnz"), counts=c, fp=r.get("fixed_point"), rounds=r.get("rounds"))
    return out
base = load(root / "m0")
masks = sorted((int(p.name[1:]) for p in root.glob("m*") if p.name != "m0"))
for m in masks:
    run = load(root / ("m%d" % m))
    st = [n for n in base if run[n]["status"] != base[n]["status"]]
    hs = [n for n in base if run[n]["hash"] != base[n]["hash"]]
    tot = {k: sum((run[n][k] or 0) for n in base) for k in ("rows", "cols", "nnz")}
    tb = {k: sum((base[n][k] or 0) for n in base) for k in ("rows", "cols", "nnz")}
    g = 0.0; cnt = 0
    for n in base:
        if base[n]["nnz"] is None or run[n]["nnz"] is None: continue
        g += math.log((run[n]["nnz"] + 1) / (base[n]["nnz"] + 1)); cnt += 1
    counts = {}
    for n in base:
        for k, v in run[n]["counts"].items():
            counts[k] = counts.get(k, 0) + v
    counts = {k: v for k, v in counts.items() if v}
    print("mask %d: status differs %s; hash differs on %d; rows %+d cols %+d nnz %+d (of %d %d %d); geomean nnz ratio %.6f over %d" % (
        m, st, len(hs), tot["rows"] - tb["rows"], tot["cols"] - tb["cols"], tot["nnz"] - tb["nnz"], tb["rows"], tb["cols"], tb["nnz"], math.exp(g / max(cnt, 1)), cnt))
    print("   counters:", counts)
    sized = [(n, run[n]["rows"] - base[n]["rows"], run[n]["cols"] - base[n]["cols"], run[n]["nnz"] - base[n]["nnz"]) for n in base
             if base[n]["nnz"] is not None and run[n]["nnz"] is not None and (run[n]["rows"], run[n]["cols"], run[n]["nnz"]) != (base[n]["rows"], base[n]["cols"], base[n]["nnz"])]
    for s in sized[:40]:
        print("     %s rows %+d cols %+d nnz %+d" % s)
    if len(sized) > 40: print("     ... %d more" % (len(sized) - 40))
    same_size_other_hash = [n for n in hs if n not in [s[0] for s in sized] and n not in st]
    if same_size_other_hash: print("   same sizes, other hash:", same_size_other_hash[:30], len(same_size_other_hash))
