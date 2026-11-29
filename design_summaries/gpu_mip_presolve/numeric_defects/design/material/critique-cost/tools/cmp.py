"""cmp.py <base json> <other json> : hashes and sizes that differ, gate against m1_a"""
import json, sys, math
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
ref = None
try:
    d = json.load(open('/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/results/bench240/stage1c_refs/m2_a/summary.json'))
    ref = {i["name"]: i for i in d["instances"]}
except Exception as e:
    pass
diff = 0; same_size = 0; fp_lost = 0; st = 0
tot = {q: [0, 0] for q in ("rows", "cols", "nnz")}
for n in sorted(a):
    ra, rb = a[n], b.get(n)
    if rb is None or "error" in rb or "error" in ra:
        print("MISSING/ERROR", n); continue
    for q in tot:
        tot[q][0] += ra["reduced"][q]; tot[q][1] += rb["reduced"][q]
    if ra["status"] != rb["status"]: st += 1
    if ra["fixed_point"] and not rb["fixed_point"]: fp_lost += 1
    if ra["hash"] != rb["hash"] or ra["status"] != rb["status"]:
        diff += 1
        if ra["reduced"] == rb["reduced"]: same_size += 1
        d = {q: rb["reduced"][q] - ra["reduced"][q] for q in tot}
        print("  DIFF %-28s %s -> %s  d=%s" % (n, ra["status"], rb["status"], d))
print("instances", len(a), "hash differ", diff, "of them equal sizes", same_size, "status differ", st, "fixed point lost", fp_lost)
print("totals base/other", tot)
if ref and len(a) == 240:
    skip = {"ex9", "ex10", "enlight_hard"}
    for label, r in (("base", a), ("other", b)):
        out = []
        for q in ("nnz", "rows", "cols"):
            s = 0; k = 0; mn = (9, None)
            for n in r:
                if n in skip or n not in ref: continue
                refv = ref[n][q + "_after"]; ev = r[n]["reduced"][q]
                ratio = (refv + 1) / (ev + 1)
                s += math.log(ratio); k += 1
                if ratio < mn[0]: mn = (ratio, n)
            out.append("%s %.5f (n=%d, min %.3f %s)" % (q, math.exp(s / k), k, mn[0], mn[1]))
        print("gate ref(m2_a)/engine", label, "; ".join(out))
