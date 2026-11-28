# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""peek_runs.py <runs dir> <build>: a look at the stored summaries of the two engines."""

import json
import sys

root, build = sys.argv[1], sys.argv[2]
for eng in ("base", "head"):
    for dset in ("d240", "d17"):
        for label in ("default", "primal"):
            d = json.load(
                open(
                    "%s/%s_%s/%s/%s/summary.json"
                    % (root, eng, build, dset, label)
                )
            )
            st = {}
            nnz = rows = cols = fixed = 0
            for x in d["instances"]:
                st[x["status"]] = st.get(x["status"], 0) + 1
                red = x.get("reduced") or {}
                nnz += red.get("nnz", 0)
                rows += red.get("rows", 0)
                cols += red.get("cols", 0)
                fixed += bool(x.get("fixed_point"))
            print(
                eng,
                dset,
                label,
                len(d["instances"]),
                "instances",
                st,
                "sum nnz/rows/cols",
                nnz,
                rows,
                cols,
                "fixed points",
                fixed,
            )
    d = json.load(
        open("%s/%s_%s/d240/default/summary.json" % (root, eng, build))
    )
    r = [x for x in d["instances"] if x["name"] == "rocII-5-11"][0]
    print(
        " ",
        eng,
        "rocII-5-11",
        r["status"],
        r["hash"],
        r["reduced"],
        r.get("options"),
    )
    print("  top keys", sorted(k for k in d if k != "instances"))
