# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Round-number forms of the family of scan_fixcore.py.

Usage: scan_nice.py <subdrv> <name>=<words> ...

136 models with b a round number; prints the statuses per option set.
"""

import subprocess
import sys

drv = sys.argv[1]
models = []
meta = {}
k = 0
for t, e in [(2, 3), (14, 41), (3, 7)]:
    for c in [0.999, 1023 / 512]:
        for v in [0.1, 0.3, 0.7, 2.5]:
            for B in [
                1000000,
                2000000,
                5000000,
                10000000,
                20000000,
                30000000,
                12000000,
                15000000,
                25000000,
                32000000,
            ]:
                if e * B > 99000000:
                    continue
                lines = [
                    f"M m{k} 5 2",
                    "C -inf inf 0 0",
                    "C 0 1 1 0",
                    "C -1 1 1 -1",
                    "C -1 1 1 -1",
                    f"C {v.hex()} {v.hex()} 0 0",
                ]
                lines.append(
                    f"R {t * B} {t * B} 5 0 {t} 1 {t} 2 {c.hex()} "
                    f"3 {c.hex()} 4 {t}"
                )
                lines.append(f"R {e * B} {e * B} 3 0 {e} 1 {e} 4 {e}")
                lines.append("E")
                models.append("\n".join(lines))
                meta[f"m{k}"] = (t, e, c, v, B)
                k += 1
out = subprocess.run(
    [drv] + sys.argv[2:],
    input="\n".join(models) + "\n",
    capture_output=True,
    text=True,
).stdout
cur = {}
for line in out.splitlines():
    w = line.split()
    if w[0] == "RES":
        cur.setdefault(w[1], {})[w[2]] = w[3]
for name, res in cur.items():
    print(name, meta[name], res)
