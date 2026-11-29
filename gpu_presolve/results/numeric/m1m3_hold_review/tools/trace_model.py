#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""trace_model.py <gprs_numeric> <model file (M/C/R lines)> <own set>...

The engine on one model in own option sets (the words of an O line behind the name: "only
row_rules", "off propagation --singleton-rounding column", "flags"), printed as the status, the
findings of the ten families, the counters of the repair, and the reduced model.
"""

import subprocess
import sys

driver, path = sys.argv[1], sys.argv[2]
FAMILIES = [
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "simple_probing",
    "singleton_cols",
    "f9",
    "f10",
]
NAMES = [
    "row_unit_bounds",
    "rows_kept",
    "crossings_row",
    "crossings_propagation",
    "crossings_explicit",
    "rest_sums",
]
lines = [ln for ln in open(path).read().splitlines() if ln and ln[0] in "MCR"]
names = []
for k, words in enumerate(sys.argv[3:]):
    names.append("s%d" % k)
    lines.append("O s%d %s" % (k, words))
lines.append("E")
out = subprocess.run(
    [driver, "run", ",".join(names)],
    input="\n".join(lines) + "\n",
    capture_output=True,
    text=True,
).stdout
for line in out.splitlines():
    w = line.split()
    if w[0] == "RES":
        k = int(w[2][1:])
        f = [int(v) for v in w[11:21]]
        print(
            "== %s: status %s, rounds %s, findings %s"
            % (
                sys.argv[3 + k],
                w[3],
                w[9],
                ", ".join("%s %d" % (n, v) for n, v in zip(FAMILIES, f) if v)
                or "none",
            )
        )
    elif w[0] == "NS":
        print(
            "   counters: %s"
            % (
                ", ".join(
                    "%s %s" % (n, v) for n, v in zip(NAMES, w[2:]) if v != "0"
                )
                or "all 0"
            )
        )
    elif w[0] == "GC":
        print("   guards: %s" % " ".join(w[2:]))
    elif w[0] in ("RM", "RC", "RR"):
        vals = []
        for x in w[1:]:
            try:
                vals.append("%.17g" % float.fromhex(x) if "0x" in x else x)
            except ValueError:
                vals.append(x)
        print("   %s %s" % (w[0], " ".join(vals)))
