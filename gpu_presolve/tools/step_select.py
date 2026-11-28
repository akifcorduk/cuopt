# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pick the steps of a step index that get a step file.

Milestone M0 of the Stage 1 GPU plan (scratch; gprs/step_dump.hpp). Reads
<instance>.steps.csv of a run with GPRS_STEP_SELECT=none and prints a value
for GPRS_STEP_SELECT: per family the first step of the first call, and for
each of the sizes 1e2, 1e3, 1e4, 1e5 and 1e6 the step whose list is closest
to that size (in the ratio), if one lies within a factor of --within
(default 3.17, half a decade). Steps that end the presolve are left out.

    step_select.py <instance>.steps.csv [--within 3.17] [--sizes 100,1000]
"""

import argparse
import csv
import math


def main():
    """Print the selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index")
    parser.add_argument("--within", type=float, default=3.17)
    parser.add_argument("--sizes", default="100,1000,10000,100000,1000000")
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    with open(args.index, newline="") as f:
        steps = [row for row in csv.DictReader(f) if row["outcome"] == "0"]
    chosen = []
    for family in ("rows", "prop"):
        own = [s for s in steps if s["family"] == family]
        if not own:
            continue
        picks = [own[0]]
        for size in sizes:
            best = min(
                own,
                key=lambda s: abs(math.log(max(1, int(s["listed"])) / size)),
            )
            ratio = max(1, int(best["listed"])) / size
            if 1 / args.within <= ratio <= args.within:
                picks.append(best)
        for pick in picks:
            item = "%s:%s:%s" % (family, pick["call"], pick["step"])
            if item not in chosen:
                chosen.append(item)
    print(",".join(chosen) if chosen else "none")


if __name__ == "__main__":
    main()
