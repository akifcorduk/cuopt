"""cmp_dumps.py <baseline json> <prototype json> [stored summary.json]"""
import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
stored = {}
if len(sys.argv) > 3:
    stored = {x["name"]: x for x in json.load(open(sys.argv[3]))["instances"]}
bad = [n for n in a if stored and (stored[n]["hash"] != a[n]["hash"] or stored[n]["status"] != a[n]["status"])]
print("instances", len(a), "| baseline differs from the stored run:", len(bad), bad[:5])
tot = {"rows": [0, 0], "cols": [0, 0], "nnz": [0, 0]}
diff = []
for n in sorted(a):
    ra, rb = a[n], b[n]
    for k in tot:
        tot[k][0] += ra["reduced"][k]; tot[k][1] += rb["reduced"][k]
    if ra["hash"] != rb["hash"] or ra["status"] != rb["status"]:
        diff.append((n, ra, rb))
print("hash or status differs:", len(diff))
for n, ra, rb in diff:
    print("  %-28s %s -> %s | rows %d -> %d (%+d) cols %d -> %d (%+d) nnz %d -> %d (%+d) | rounds %s -> %s fp %s -> %s" % (
        n, ra["status"], rb["status"], ra["reduced"]["rows"], rb["reduced"]["rows"], rb["reduced"]["rows"] - ra["reduced"]["rows"],
        ra["reduced"]["cols"], rb["reduced"]["cols"], rb["reduced"]["cols"] - ra["reduced"]["cols"],
        ra["reduced"]["nnz"], rb["reduced"]["nnz"], rb["reduced"]["nnz"] - ra["reduced"]["nnz"], ra["rounds"], rb["rounds"], ra["fixed_point"], rb["fixed_point"]))
for k in tot:
    print("total reduced %s: %d -> %d (%+d, %+.5f%%)" % (k, tot[k][0], tot[k][1], tot[k][1] - tot[k][0], 100.0 * (tot[k][1] - tot[k][0]) / max(1, tot[k][0])))
sa = sum(r["presolve_seconds"] or 0 for r in a.values()); sb = sum(r["presolve_seconds"] or 0 for r in b.values())
print("sum of presolve seconds: %.2f -> %.2f" % (sa, sb))
