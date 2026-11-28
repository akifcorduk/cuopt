# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": one line per instance of a reduced file.

Usage: instances.py <file of compare.py --reduced> [--modes a,b] [--top N]

Per instance, largest input first: input nonzeros, the seconds of the base
in every pass, the ratio mode over base (smallest pass of each), the modes
whose reduced-model hash differs from the base, and the largest column
store over the input nonzeros (base mode). --top keeps the N largest.
"""

import argparse
import json


def main():
    """Print the lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reduced")
    parser.add_argument("--modes")
    parser.add_argument("--top", type=int, default=0)
    args = parser.parse_args()
    with open(args.reduced) as f:
        data = json.load(f)
    base = data["modes"][data["base"]]
    modes = [m for m in sorted(data["modes"]) if m != data["base"]]
    if args.modes:
        modes = [m for m in args.modes.split(",") if m in data["modes"]]
    peak = (
        data["columns"][12].split(": ")[1].split(", ").index("peak_csc_slots")
    )
    names = sorted(base, key=lambda n: -base[n][0])
    if args.top:
        names = names[: args.top]
    print(data["set"])
    print(
        "%-26s %10s %-22s%s  %6s  %s"
        % (
            "instance",
            "nnz",
            "base s per pass",
            "".join(" %8s" % m[:8] for m in modes),
            "store",
            "hash differs in",
        )
    )
    for n in names:
        b = base[n]
        cells, differ = "", []
        for m in modes:
            row = data["modes"][m].get(n)
            if row is None:
                cells += " %8s" % "-"
                continue
            cells += " %8.3f" % (min(row[9]) / min(b[9]))
            if row[2] != b[2]:
                differ.append(m)
        print(
            "%-26s %10d %-22s%s  %6.3f  %s"
            % (
                n[:26],
                b[0],
                " ".join("%.3f" % s for s in b[9]),
                cells,
                b[12][peak] / b[0] if b[12] else 0,
                ",".join(differ) or "none",
            )
        )


if __name__ == "__main__":
    main()
