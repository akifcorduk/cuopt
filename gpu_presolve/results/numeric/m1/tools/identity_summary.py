# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize the runs of identity_m1.sh: gates G1 and G2 of a milestone.

Usage: identity_summary.py <out dir of identity_m1.sh>

Per instance set (the 240 benchmark dumps, the 17 local dumps) and mode
(default options, primal-only), for the base, the branch with its switches
in today's position and the branch as it is: the statuses, the fixed
points, the sums of reduced rows, columns and nonzeros and the counters of
the numerical repair; then, against the base, the instances whose status,
reduced-model hash, sizes or fixed-point flag differ, each with its line.
"""

import json
import sys
from collections import Counter
from pathlib import Path


def load(path):
    """Return the instances of a run by name."""
    with open(path / "summary.json") as f:
        return {row["name"]: row for row in json.load(f)["instances"]}


def line(name, rows):
    """Return the totals of a run as one line."""
    status = Counter(r["status"] for r in rows.values())
    sizes = Counter()
    numeric = Counter()
    for r in rows.values():
        if isinstance(r.get("reduced"), dict):
            for key in ("rows", "cols", "nnz"):
                sizes[key] += r["reduced"].get(key, 0)
        numeric.update(r.get("numeric") or {})
    fixed = sum(1 for r in rows.values() if r.get("fixed_point"))
    text = (
        "%s: %d instances; status %s; fixed points %d; reduced rows %d, "
        % (
            name,
            len(rows),
            ", ".join("%s %d" % kv for kv in sorted(status.items())),
            fixed,
            sizes["rows"],
        )
    )
    text += "columns %d, nonzeros %d" % (sizes["cols"], sizes["nnz"])
    if numeric:
        text += "; counters " + ", ".join(
            "%s %d" % kv for kv in sorted(numeric.items())
        )
    return text


def main():
    """Print the summary and return the exit code."""
    out = Path(sys.argv[1])
    for which in ("240", "17"):
        for mode in ("default", "primal"):
            base = load(out / ("base_%s_%s" % (which, mode)))
            print("== the %s, %s" % (which, mode))
            print(line("base", base))
            for side in ("today", "new"):
                rows = load(out / ("%s_%s_%s" % (side, which, mode)))
                print(line(side, rows))
                differ = []
                for name in sorted(base):
                    a, b = base[name], rows[name]
                    keys = [
                        k
                        for k in ("status", "hash", "reduced", "fixed_point")
                        if a.get(k) != b.get(k)
                    ]
                    if keys:
                        differ.append(
                            "  %s: %s"
                            % (
                                name,
                                "; ".join(
                                    "%s %s | %s" % (k, a.get(k), b.get(k))
                                    for k in keys
                                ),
                            )
                        )
                print(
                    "%s against base: %d of %d instances differ in status, "
                    "hash, sizes or fixed point"
                    % (side, len(differ), len(base))
                )
                print("\n".join(differ), end="\n" if differ else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
