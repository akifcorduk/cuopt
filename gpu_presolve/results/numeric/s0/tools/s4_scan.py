# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""s4_scan.py <gprs_numeric>: the S4 model at 200 offsets, judged."""

import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(
    0, os.path.join(HERE, "..", "..", "..", "..", "tools", "numeric")
)
import judge as J  # noqa: E402

entries = []
for k in range(200):
    o = 33300000.0 * (k + 1) / 200
    m = {
        "cols": [[F(-1e9), F(1e9), False, F(1)], [F(0), F(10), False, F(0)]],
        "rows": [
            [{1: F(1e6)}, F(2000000.4), None],
            [{1: F(1), 0: F(-1)}, F(o), F(o)],
        ],
        "offset": F(0),
    }
    entries.append(
        {
            "id": "o%d" % k,
            "cls": "S4",
            "model": m,
            "own": [],
            "points": [],
            "note": repr(o),
        }
    )
report, text = J.judge_entries(sys.argv[1], entries, "default")
off = 0
worst = 0.0
for item in report:
    r = item["results"][0]
    w = r["worst_row_violation"][0]
    if "row_excess_over_1e-6" in r:
        off += 1
    worst = max(worst, w)
    if item["id"] in ("o0", "o1", "o99", "o199"):
        print(
            item["id"],
            item["note"],
            item["exact"],
            r["verdict"],
            r["status"],
            r["reduced_exact"],
            w,
        )
print("off", off, "of", len(report), "worst", worst)
