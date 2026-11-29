"""show_counts.py <total.json> ...: the totals side by side, and the instances behind chosen counters."""
import json, sys
tots = [json.load(open(p)) for p in sys.argv[1:]]
keys = list(tots[0]["total"].keys())
def fmt(x):
    if x is None: return "-"
    if isinstance(x, float) and (x != int(x) or abs(x) > 1e15): return "%.4g" % x
    return "%d" % x
for k in keys:
    cols = []
    for t in tots:
        cols.append("[" + ", ".join(fmt(x) for x in t["total"][k]) + "]  (%d inst)" % t["instances_with_nonzero"].get(k, 0))
    print("%-26s %s" % (k, "   |   ".join(cols)))
