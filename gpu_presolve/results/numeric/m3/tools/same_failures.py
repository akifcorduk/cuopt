# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The oracle failures of two campaigns of campaign_m3.sh on the seeds they share.

Usage: same_failures.py <out dir a> <out dir b> <seeds per profile of b>

b ran fewer seeds per profile from the same first seeds (the assertion build
against the release build): per flag set, the failures (lines LIST) of b
and those of a on the seeds of b, and whether the two lists are one.
"""

import os
import re
import sys

SETS = [
    "plain",
    "columns",
    "singletons",
    "probing_switches",
    "skew",
    "skew_singletons",
    "skew_kept",
    "probing_wide",
]


def failures(directory):
    """Return the (profile, seed) of every LIST line of a run."""
    found = set()
    for name in sorted(os.listdir(directory)):
        if not name.startswith("part."):
            continue
        with open(os.path.join(directory, name)) as f:
            for line in f:
                m = re.match(r"LIST (\S+) (\d+) ", line)
                if m:
                    found.add((m.group(1), int(m.group(2))))
    return found


def main():
    """Print one line per flag set and return the exit code."""
    a, b, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
    bad = 0
    for k, name in enumerate(SETS):
        first = 4300000000000 + k * 100000000
        # run_campaign.sh gives each of 3 processes count // 3 seeds
        last = first + 3 * (count // 3)
        fa = {
            x for x in failures(os.path.join(a, name + "_new")) if x[1] < last
        }
        fb = failures(os.path.join(b, name + "_new"))
        same = fa == fb
        bad += 0 if same else 1
        print(
            "%s: %d failures in b, %d in a on those seeds, %s"
            % (name, len(fb), len(fa), "the same seeds" if same else "DIFFER")
        )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
