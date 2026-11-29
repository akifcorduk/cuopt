#!/usr/bin/env python3
"""vtagged.py <rows-first model file> <name> [O lines...] -> the judge's tagged form on stdout."""
import sys
tok = []
for line in open(sys.argv[1]):
    tok += line.split('#')[0].split()
nr, nc, off = int(tok[0]), int(tok[1]), tok[2]
at = 3
rows = []
for i in range(nr):
    n = int(tok[at + 2]); rows.append(tok[at:at + 3 + 2 * n]); at += 3 + 2 * n
cols = [tok[at + 4 * j: at + 4 * j + 4] for j in range(nc)]
print("M %s %d %d %s" % (sys.argv[2], nc, nr, off))
for lo, up, cost, typ in cols:
    print("C %s %s %s %s" % (lo, up, typ, cost))
for r in rows:
    print("R " + " ".join(r))
for o in sys.argv[3:]:
    print(o)
