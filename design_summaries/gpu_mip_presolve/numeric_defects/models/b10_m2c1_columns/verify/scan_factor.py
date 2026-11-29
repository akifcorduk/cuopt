#!/usr/bin/env python3
"""Row factor of base row 2 replaced by other values; three option sets. Prints status, oracle, the reduced row's side."""
import sys, re
from vlib import *
drv = sys.argv[1]
base = Case("models/seed.txt")
# make_case multiplies a row of integers by its factor: exact for integer factors while 3 f and 37 f stay below 2^53
factors = [1, 2, 3, 256, 1024, 262144, 562949, 562950, 999999, 1000003, 2**20, 2**20 + 1, 10**7, 10**8, 562949953, 562949954, 7 * 10**8, 10**9, 10**9 + 7, 10**10, 10**12]
sets = {"failing": FAILING, "defaults": [], "defaults+max_rounds=1": ["--set", "max_rounds=1"], "defaults-row_rules": ["--off", "row_rules"]}
print("the model is the seed's with the factor of base row 2 replaced (the other factors as drawn: 262144, 1, f, 3, 1, 1)")
for f in factors:
    c = base.copy(); c.row_scale[2] = float(f)
    line = f"f = {f:>14}  f*2^-49 = {f * 2.0**-49:.4e}"
    for name, opt in sets.items():
        st, v, orc, out = run(drv, c, opt, full=True)
        sides = re.findall(r"^  row \d+: (\S+) \(\S+\) <=.*<= (\S+) \(", out.split("REDUCED")[1], re.M) if "REDUCED" in out else []
        line += f" | {name}: {st} {v}" + (f" sides {sides}" if sides and name in ("failing",) else "")
    print(line)
