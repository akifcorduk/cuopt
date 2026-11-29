# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The table of a run of fuzz_sets.sh: base against tip, per flag set.

Usage: fuzz_table.py <out dir> <set name> ...

Reads <out dir>/<set>_base and <set>_new (part.*.txt of tools/run_campaign.sh) and prints per
set: models, oracle failures, structure failures, second presolves of a fixed point and those
that changed, findings per family (base | tip and the ratio), the findings of the four
singleton-column reductions, band_refused, and the failing seeds that only one side has.
"""

import os
import re
import sys
from collections import Counter

FAMILY = re.compile(r"findings (.*)$")


def read(directory):
    """Return the summed figures of the parts of one run."""
    out = Counter()
    families = Counter()
    order = []
    fails = set()
    for name in sorted(os.listdir(directory)):
        if not name.startswith("part."):
            continue
        with open(os.path.join(directory, name)) as f:
            for line in f:
                w = line.split()
                if not w:
                    continue
                if w[0] == "models":
                    out["models"] += int(w[1])
                    out["failures"] += int(w[w.index("failures") + 1])
                    tail = line.split("| findings ", 1)[1].split()
                    for k in range(0, len(tail) - 1, 2):
                        if tail[k] not in families:
                            order.append(tail[k])
                        families[tail[k]] += int(tail[k + 1])
                elif w[0] == "structure":
                    out["structure_failed"] += int(w[w.index("failed") + 1])
                elif w[0] == "crush":
                    out["second"] += int(w[w.index("second") + 1])
                    out["changed"] += int(w[w.index("changed") + 1])
                elif w[0] == "columns":
                    for key in (
                        "free_singleton",
                        "free_singleton_dual",
                        "zero_cost_singleton",
                        "forcing_column",
                    ):
                        out[key] += int(w[w.index(key) + 2])
                elif w[0] == "guards":
                    out["band_refused"] += int(w[2])
                    out["band_results"] += int(w[4])
                elif w[0] == "LIST":
                    fails.add((w[1], w[2]))
    return out, families, order, fails


def main():
    """Print the table."""
    root = sys.argv[1]
    for name in sys.argv[2:]:
        a, fa, order, la = read(os.path.join(root, name + "_base"))
        b, fb, _, lb = read(os.path.join(root, name + "_new"))
        print("== %s: models %d | %d" % (name, a["models"], b["models"]))
        print(
            "   oracle failures %d | %d (only base %d, only tip %d); structure failures %d | %d; "
            "second presolves of a fixed point %d | %d, changed %d | %d"
            % (
                a["failures"],
                b["failures"],
                len(la - lb),
                len(lb - la),
                a["structure_failed"],
                b["structure_failed"],
                a["second"],
                b["second"],
                a["changed"],
                b["changed"],
            )
        )
        print(
            "   findings per family: "
            + ", ".join(
                "%s %d | %d (%.5f)"
                % (k, fa[k], fb[k], fb[k] / fa[k] if fa[k] else 1.0)
                for k in order
            )
        )
        cols = (
            "free_singleton",
            "free_singleton_dual",
            "zero_cost_singleton",
            "forcing_column",
        )
        print(
            "   singleton columns: "
            + ", ".join("%s %d | %d" % (k, a[k], b[k]) for k in cols)
            + "; free singleton columns %d | %d (%.5f); band_refused %d in %d results"
            % (
                a[cols[0]] + a[cols[1]],
                b[cols[0]] + b[cols[1]],
                (b[cols[0]] + b[cols[1]]) / max(1, a[cols[0]] + a[cols[1]]),
                b["band_refused"],
                b["band_results"],
            )
        )


if __name__ == "__main__":
    main()
