# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Default options on data whose target side is the rounded multiple.

Usage: scan_rounded.py <subdrv>

6,000 models T: t (x0 + x1) + c (x2 + x3) = the nearest double of t / e of
U, E: e (x0 + x1) = U with U no multiple of e (3e6 to 1e8). Prints the
statuses of the two positions and, for the models that the exact position
reports infeasible, how many have an exact kept side (the rounding of the
side of T) above 1e-6 in the row scaled by 1000.
"""

import random
import subprocess
import sys
from fractions import Fraction as F

drv = sys.argv[1]
rng = random.Random(3)
models = []
meta = {}
for k in range(6000):
    t, e = rng.choice([(2, 3), (14, 41), (3, 7), (5, 11), (28, 82), (7, 9)])
    c = rng.choice([0.999, 1023 / 512, 1.251, 0.751])
    U = rng.randrange(3000000, 99000000)
    while U % e == 0:
        U += 1
    L = float(F(U) * t / e)
    lines = [
        f"M m{k} 4 2",
        "C -inf inf 0 0",
        "C 0 1 1 0",
        "C -1 1 1 -1",
        "C -1 1 1 -1",
    ]
    lines.append(
        f"R {L.hex()} {L.hex()} 4 0 {t} 1 {t} 2 {c.hex()} 3 {c.hex()}"
    )
    lines.append(f"R {U} {U} 2 0 {e} 1 {e}")
    lines.append("E")
    models.append("\n".join(lines))
    meta[f"m{k}"] = (t, e, c, U, float(F(L) - F(U) * t / e))
out = subprocess.run(
    [drv, "d=default", "f=factor"],
    input="\n".join(models) + "\n",
    capture_output=True,
    text=True,
).stdout
res = {}
for line in out.splitlines():
    w = line.split()
    if w[0] == "RES":
        res.setdefault(w[1], {})[w[2]] = w[3]
count = {}
for name, r in res.items():
    key = (r["d"], r.get("f"))
    count[key] = count.get(key, 0) + 1
for key in sorted(count):
    print("exact:", key[0], "| factor:", key[1], count[key])
big = [n for n, r in res.items() if r["d"] == "infeasible"]
print(
    "exact infeasible: the exact kept side (the rounding of the side of T) "
    "times 1000 is above 1e-6 on",
    sum(abs(meta[n][4]) * 1000 > 1e-6 for n in big),
    "of",
    len(big),
)
