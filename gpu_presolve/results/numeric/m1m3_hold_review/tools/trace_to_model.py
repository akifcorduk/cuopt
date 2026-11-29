#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""trace_to_model.py <trace of attack_dump> <id> <class> <note> > model file

The model that the presolve got (the first object of the trace) as a model file of
tools/numeric (M/C/R lines, every number as the hexadecimal double of the trace).
"""

import json
import sys

trace, ident, cls, note = sys.argv[1:5]
m = json.loads(open(trace).readline())
assert m["name"] == "model" and m["offset_lo"] in ("0x0p+0", "-0x0p+0")
print("# id: %s" % ident)
print("# class: %s" % cls)
print("# note: %s" % note)
print(
    "M %s %d %d %s"
    % (ident.replace(" ", "_"), len(m["cols"]), len(m["rows"]), m["offset_hi"])
)
for c in m["cols"]:
    print("C %s %s %d %s" % (c["lower"], c["upper"], c["type"], c["cost"]))
for r in m["rows"]:
    print(
        "R %s %s %d %s"
        % (
            r["lower"],
            r["upper"],
            len(r["entries"]),
            " ".join("%d %s" % (j, a) for j, a in r["entries"]),
        )
    )
