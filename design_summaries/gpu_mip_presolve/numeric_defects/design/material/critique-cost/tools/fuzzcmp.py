import re, sys, glob, os
def parse(f):
    t = open(f).read()
    d = {}
    m = re.search(r"models (\d+) mutated \d+ reduced (\d+) failures (\d+)", t)
    if not m: return None
    d["models"], d["reduced"], d["failures"] = map(int, m.groups())
    for k, v in re.findall(r"(row_rules|propagation|tightening|doubleton|parallel_rows|dual_fixing|simple_probing|singleton_cols) (\d+)", t.split("findings", 1)[1].split("\n", 1)[0]):
        d["f_" + k] = int(v)
    m = re.search(r"structure carried (\d+) failed (\d+) .*? rows (\d+) kept (\d+)", t)
    if m: d["s_carried"], d["s_failed"], d["s_rows"], d["s_kept"] = map(int, m.groups())
    m = re.search(r"crush results (\d+) .*? second (\d+) changed (\d+)", t)
    if m: d["crush"], d["second"], d["changed"] = map(int, m.groups())
    return d
for s in ("s1", "s2"):
    base = parse("out/fuzz/%s_base.txt" % s) if os.path.exists("out/fuzz/%s_base.txt" % s) and os.path.getsize("out/fuzz/%s_base.txt" % s) else None
    if not base: continue
    print("==", s, "base", base)
    for n in ("ledger", "ledgeraccount", "ledgernofreeze", "ledgeracctnogate", "ledgeracctnounits", "exact255", "exact1279", "exact1535", "units"):
        f = "out/fuzz/%s_%s.txt" % (s, n)
        if not os.path.exists(f) or os.path.getsize(f) == 0: continue
        d = parse(f)
        if not d: print(n, "unparsed"); continue
        out = []
        for k in base:
            if k == "models": continue
            if base[k]: out.append("%s %d (%+.1f%%)" % (k, d.get(k, 0), 100. * (d.get(k, 0) - base[k]) / base[k]))
            else: out.append("%s %d" % (k, d.get(k, 0)))
        print("  %-10s %s" % (n, "; ".join(out)))
