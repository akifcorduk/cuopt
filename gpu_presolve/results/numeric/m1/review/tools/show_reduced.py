# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print the reduced model that the engine returns for a model file.

Usage: show_reduced.py <tree (gpu_presolve dir)> <gprs_numeric> <model file>
                       <set> [flags ...]

The reduced model of the option set, as the driver prints it: the status,
the columns (lower, upper, integer, cost) and the rows (lower, upper,
entries) as doubles with 17 digits, and for a row without an entry what
it misses its sides by, in rationals.
"""

import os
import sys
from fractions import Fraction as F


def main():
    """Print the reduced model and return the exit code."""
    tree, driver, path, name = sys.argv[1:5]
    flags = tuple(sys.argv[5:])
    sys.path.insert(0, os.path.join(tree, "tools", "numeric"))
    import catalogue as C  # noqa: E402
    import exact as X  # noqa: E402
    import judge as J  # noqa: E402

    e = C.load_file(path)
    lines = X.write_tagged("m0", e["model"]) + e["own"] + ["E"]
    out = J.parse(J.run(driver, lines, name, flags=flags))
    for res in out.get("m0") or []:
        if res["set"] != name:
            continue
        print(
            "status %s, findings %s, counters %s"
            % (res["status"], res["findings"], res.get("numeric"))
        )
        red = res["model"]
        if red is None:
            continue
        print(
            "offset %r low %r"
            % (float(red.get("offset", 0)), float(red.get("offset_low", 0)))
        )
        for j, c in enumerate(red["cols"]):
            # An infinite bound is None.
            text = ["inf" if v is None else "%.17g" % float(v) for v in c]
            print("  col %d: %s" % (j, text))
        for i, (entries, lo, hi) in enumerate(red["rows"]):
            text = ", ".join(
                "%d: %.17g" % (j, float(a)) for j, a in sorted(entries.items())
            )
            # An infinite side is None.
            low = "-inf" if lo is None else "%.17g" % float(lo)
            high = "inf" if hi is None else "%.17g" % float(hi)
            print("  row %d: %s <= {%s} <= %s" % (i, low, text, high))
            if not entries:
                below = lo if lo is not None and lo > 0 else F(0)
                above = -hi if hi is not None and hi < 0 else F(0)
                print(
                    "        no entry: 0 misses the sides by %.6g"
                    % float(max(below, above))
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
