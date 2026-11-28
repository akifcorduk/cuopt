# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print where the upper bound of a column changes in a trace.

Usage: t_bound.py <trace.jsonl> <column> <label>

The steps of an attack_trace output at which the upper bound of the column
changes, with the row additions and aliases recorded so far.
"""

import json
import sys

path, col, label = sys.argv[1], int(sys.argv[2]), sys.argv[3]
last = None
out = []
for line in open(path):
    if not line.startswith("{"):
        out.append(line.strip())
        continue
    d = json.loads(line)
    if "step" not in d:
        out.append("result %s" % d["result"])
        continue
    t = d["cols"][col]
    up = (
        float(t["upper"]) if "inf" in t["upper"] else float.fromhex(t["upper"])
    )
    if up != last:
        out.append(
            "step %d %s: upper %.17g (additions %d, aliases %d)"
            % (d["step"], d["name"], up, d["additions"], len(d["aliases"]))
        )
        last = up
print(label, "|", " ; ".join(out))
