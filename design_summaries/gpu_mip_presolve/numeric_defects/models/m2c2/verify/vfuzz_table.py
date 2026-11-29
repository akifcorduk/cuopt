#!/usr/bin/env python3
"""vfuzz_table.py: the totals of out/fuzz/<candidate>.<flag set>.txt side by side."""
import re, os, sys
names = ["engine", "A", "A2", "B", "C", "C2"]
for fs in ("plain", "singletons"):
    print("== flag set", fs)
    base = None
    for n in names:
        p = "out/fuzz/%s.%s.txt" % (n, fs)
        if not os.path.exists(p):
            continue
        t = open(p).read()
        m = re.search(r"models (\d+) mutated (\d+) reduced (\d+) failures (\d+) reduced-outside-class (\d+) base-outside-class (\d+) \| findings (.*)", t)
        if not m:
            print("  %-6s (no totals yet)" % n); continue
        s = re.search(r"second (\d+) changed (\d+)", t)
        find = dict(zip(m.group(7).split()[0::2], map(int, m.group(7).split()[1::2])))
        fails = [l[:150] for l in t.splitlines() if l.startswith(("FAIL", "SECOND", "ACCEPTED", "SIDES", "STRUCT"))]
        row = dict(models=int(m.group(1)), reduced=int(m.group(3)), failures=int(m.group(4)), second_changed=int(s.group(2)) if s else -1, **find)
        if base is None:
            base = row
        diff = {k: row[k] - base[k] for k in row if row[k] != base[k]}
        print("  %-6s models %d reduced %d failures %d second changed %d | findings %s" % (n, row["models"], row["reduced"], row["failures"], row["second_changed"],
              " ".join("%s %d" % (k, find[k]) for k in find)))
        print("         differences from the engine: %s" % (diff if diff else "none"))
        for f in fails[:4]:
            print("         ", f)
        if n != "engine":
            same = open(p).read() == open("out/fuzz/engine.%s.txt" % fs).read()
            print("         output identical to the engine's: %s" % same)
