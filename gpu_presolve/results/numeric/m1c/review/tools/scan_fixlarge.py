# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family of scan_fixcore.py with large fixed values (1e4 to 8e6).

Usage: scan_fixlarge.py <subdrv> <name>=<words> ...

Prints the statuses per option set of subdrv (d=default f=factor).
"""

import random
import subprocess
import sys

drv = sys.argv[1]
rng = random.Random(7)
models = []
meta = {}
for k in range(4000):
    t, e = rng.choice([(14, 41), (3, 7), (5, 11), (28, 82), (7, 9), (3, 5)])
    c = rng.choice([0.999, 1023 / 512, 1.251, 0.751])
    v = rng.choice(
        [
            12345.1,
            1234567.1,
            100000.3,
            999999.7,
            54321.001,
            1000000.1,
            7777777.7,
        ]
    )
    B = rng.randrange(100000, 99000000 // e)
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
    [drv] + sys.argv[2:],
    input="\n".join(models) + "\n",
    capture_output=True,
    text=True,
).stdout
count = {}
shown = 0
for line in out.splitlines():
    w = line.split()
    if w[0] == "RES":
        key = (w[2], w[3])
        count[key] = count.get(key, 0) + 1
        if w[2] == "d" and w[3] == "infeasible" and shown < 6:
            shown += 1
            print("d infeasible:", w[1], meta[w[1]])
for key in sorted(count):
    print(key, count[key])
