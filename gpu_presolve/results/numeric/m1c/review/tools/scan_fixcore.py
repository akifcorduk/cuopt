# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A fixed column in both rows of the default-option form of class B13.

Usage: scan_fixcore.py <subdrv>

4,000 models T: t (x0 + x1 + x4) + c (x2 + x3) = t b, E: e (x0 + x1 + x4) =
e b with x4 fixed at a value that is no integer (0.1, 0.3, 1 / 3, ...), the
ratios 2 : 3, 14 : 41, ... and c one of 0.999, 1023 / 512, 1.251, 0.751.
Every model has the point x2 = x3 = 0. Prints the statuses at the default
options (d), with the rounded factor (f), with the parallel rows alone
(pe), with a rebuild after every phase (r0) and with one round (r1).
"""

import random
import subprocess
import sys

drv = sys.argv[1]
rng = random.Random(1)
models = []
meta = {}
for k in range(4000):
    t, e = rng.choice([(2, 3), (14, 41), (3, 7), (5, 11), (28, 82)])
    c = rng.choice([0.999, 1023 / 512, 1.251, 0.751])
    v = rng.choice([0.1, 0.2, 0.3, 0.7, 1.1, 2.5, 1 / 3, 0.001])
    B = rng.randrange(1000000, 99000000 // e)
    lines = [
        f"M m{k} 5 2",
        "C -inf inf 0 0",
        "C 0 1 1 0",
        "C -1 1 1 -1",
        "C -1 1 1 -1",
        f"C {v.hex()} {v.hex()} 0 0",
    ]
    lines.append(
        f"R {t * B} {t * B} 5 0 {t} 1 {t} 2 {c.hex()} 3 {c.hex()} 4 {t}"
    )
    lines.append(f"R {e * B} {e * B} 3 0 {e} 1 {e} 4 {e}")
    lines.append("E")
    models.append("\n".join(lines))
    meta[f"m{k}"] = (t, e, c, v, B)
out = subprocess.run(
    [
        drv,
        "d=default",
        "f=factor",
        "pe=only:parallel_rows,exact",
        "r0=rebuild0",
        "r1=rounds:1",
    ],
    input="\n".join(models) + "\n",
    capture_output=True,
    text=True,
).stdout
count = {}
shown = 0
cur = None
for line in out.splitlines():
    w = line.split()
    if w[0] == "RES":
        key = (w[2], w[3])
        count[key] = count.get(key, 0) + 1
        if w[2] == "d" and w[3] == "infeasible" and shown < 8:
            shown += 1
            print("default exact infeasible:", w[1], meta[w[1]])
for key in sorted(count):
    print(key, count[key])
