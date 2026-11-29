# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the work of two engines over the runs of identity_m1.sh.

Usage: work_compare.py <out dir of identity_m1.sh> [<side>]

Per instance set and mode, for the side (default: new) against the base:
the sums of the work of bound propagation and of the singleton-column
rules, the instances whose propagation work differs, the largest ratio of
one instance, the reduced-model hashes that differ and the sum of the
counter rest_sums.
"""

import json
import sys
from pathlib import Path


def load(path):
    """Return the instances of a run by name."""
    with open(path / "summary.json") as f:
        return {row["name"]: row for row in json.load(f)["instances"]}


def main():
    """Print the comparison and return the exit code."""
    out = Path(sys.argv[1])
    side = sys.argv[2] if len(sys.argv) > 2 else "new"
    for which in ("240", "17"):
        for mode in ("default", "primal"):
            base = load(out / ("base_%s_%s" % (which, mode)))
            new = load(out / ("%s_%s_%s" % (side, which, mode)))
            work = {"propagation": [0, 0], "singleton_cols": [0, 0]}
            sums = hashes = differ = 0
            worst = ("", 0.0)
            for name in base:
                for rule, pair in work.items():
                    pair[0] += base[name]["rules"][rule]["work"]
                    pair[1] += new[name]["rules"][rule]["work"]
                a = base[name]["rules"]["propagation"]["work"]
                b = new[name]["rules"]["propagation"]["work"]
                differ += a != b
                if a > 0 and b / a > worst[1]:
                    worst = (name, b / a)
                sums += (new[name].get("numeric") or {}).get("rest_sums", 0)
                hashes += base[name]["hash"] != new[name]["hash"]
            p, s = work["propagation"], work["singleton_cols"]
            print(
                "the %s, %s: rest sums %d; propagation work %d -> %d (%.4f), "
                "differs on %d of %d instances, largest ratio %.3f (%s); "
                "singleton-column work %d -> %d (%.4f); hashes that differ %d"
                % (
                    which,
                    mode,
                    sums,
                    p[0],
                    p[1],
                    p[1] / p[0],
                    differ,
                    len(base),
                    worst[1],
                    worst[0],
                    s[0],
                    s[1],
                    s[1] / s[0],
                    hashes,
                )
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
