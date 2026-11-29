#!/usr/bin/env python3
"""Row and column orders of the seed's model: all 720 row orders; all 40320 column orders (or a sample)."""
import sys, itertools, random, collections, re
from vlib import *
drv = sys.argv[1]; what = sys.argv[2]; nsample = int(sys.argv[3]) if len(sys.argv) > 3 else 0
base = Case("models/seed.txt")
sets = {"failing": FAILING, "defaults": [], "defaults-row_rules": ["--off", "row_rules"]}
def key(st, v, orc):
    return f"{st} {v}" + ("" if v == "ok" else f" [{orc[:70]}]")
if what == "rows":
    orders = list(itertools.permutations(range(base.nrows)))
    perm = lambda o: base.permute_rows(o)
else:
    orders = list(itertools.permutations(range(base.ncols)))
    if nsample: random.seed(7); orders = [tuple(range(base.ncols))] + random.sample(orders, nsample)
    perm = lambda o: base.permute_cols(o)
for name, opt in sets.items():
    tally = collections.Counter(); examples = {}
    sides = collections.Counter()
    for o in orders:
        st, v, orc, out = run(drv, perm(o), opt, full=(name == "failing"))
        k = key(st, v, orc); tally[k] += 1; examples.setdefault(k, o)
        if name == "failing" and "REDUCED" in out:
            red = out.split("REDUCED")[1].split("ROW_ORIGIN")[0]
            rs = re.findall(r"^  row \d+: (\S+) \(\S+\) <=.*<= (\S+) \(", red, re.M)
            sides[(red.split(":")[1].split(",")[0].strip(), tuple(rs))] += 1
    print(f"{what} orders {len(orders)} | {name}:")
    for k, n in tally.most_common(): print(f"    {n:6d}  {k}   e.g. order {examples[k]}")
    if name == "failing":
        for k, n in sides.most_common(8): print(f"    reduced shape {n:6d}  {k}")
