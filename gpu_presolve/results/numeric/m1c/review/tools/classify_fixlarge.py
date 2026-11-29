# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which source leaves the default failures of scan_fixlarge.py.

Usage: classify_fixlarge.py <subdrv>

For each model that the default options report infeasible: whether a
subtraction was made, the status with the doubleton equations off, and
whether the kept side under the parallel rows alone is the exact shift
rounded once and then the fixed term of the target rounded once
(two_step), or the value that a rebuild before the subtraction gives
(pathB).
"""

import random
import subprocess
import sys
from fractions import Fraction as F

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
    [drv, "d=default", "offd=off:doubleton", "pe=only:parallel_rows"],
    input="\n".join(models) + "\n",
    capture_output=True,
    text=True,
).stdout
res = {}
last = None
for line in out.splitlines():
    w = line.split()
    if w[0] == "RES":
        last = {"status": w[3], "adds": int(w[5])}
        res.setdefault(w[1], {})[w[2]] = last
    elif w[0] == "RR" and int(w[1]) == 0:
        last["kept"] = float.fromhex(w[2])
cls = {}
ex = []
for name, r in res.items():
    if r["d"]["status"] != "infeasible":
        continue
    t, e, c, v, B = meta[name]
    v = F(v)
    S = (F(e * B) - e * v) * F(t, e)
    two = float(F(float(F(t * B) - S)) - t * v)
    pb = float(
        F(float(F(t * B) - t * v)) - F(float(F(e * B) - e * v)) * F(t, e)
    )
    kept = r["pe"].get("kept")
    how = "two_step" if kept == two else ("pathB" if kept == pb else "other")
    if kept == two and kept == pb:
        how = "both"
    key = (
        "default adds",
        r["d"]["adds"],
        "doubleton off:",
        r["offd"]["status"],
        r["offd"]["adds"],
        "alone adds",
        r["pe"]["adds"],
        how,
    )
    cls[key] = cls.get(key, 0) + 1
    if r["d"]["adds"] == 1 and how == "two_step" and len(ex) < 5:
        ex.append((name, meta[name], kept))
for k in sorted(cls):
    print(k, cls[k])
print(ex)
