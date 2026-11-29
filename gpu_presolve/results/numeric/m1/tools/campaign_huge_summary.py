# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The totals of the runs of campaign_huge_m1.sh.

Usage: campaign_huge_summary.py <out dir of campaign_huge_m1.sh>

Prints, per run (the <name>.txt that tools/run_campaign.sh wrote): the
first line (models, reduced, oracle failures), the structure failures and
the second presolves with those that changed, and the sums over the runs.
"""

import os
import re
import sys


def main():
    """Print the table and return the exit code."""
    path = sys.argv[1]
    total = {
        "models": 0,
        "oracle": 0,
        "structure": 0,
        "second": 0,
        "changed": 0,
    }
    runs = 0
    for name in sorted(os.listdir(path)):
        if not name.endswith(".txt") or name == "log.txt":
            continue
        text = open(os.path.join(path, name)).read()
        first = re.search(
            r"models (\d+) reduced (\d+) oracle failures (\d+)", text
        )
        structure = re.search(
            r"structure check: results with a reduced model \d+ failed (\d+)",
            text,
        )
        second = re.search(
            r"second presolves of a fixed point (\d+) changed (\d+)", text
        )
        if first is None or structure is None or second is None:
            print("%s: no totals" % name)
            return 1
        runs += 1
        total["models"] += int(first.group(1))
        total["oracle"] += int(first.group(3))
        total["structure"] += int(structure.group(1))
        total["second"] += int(second.group(1))
        total["changed"] += int(second.group(2))
        print(
            "%s: models %s, oracle failures %s, structure failures %s, "
            "second presolves %s, changed %s"
            % (
                name[:-4],
                first.group(1),
                first.group(3),
                structure.group(1),
                second.group(1),
                second.group(2),
            )
        )
    print(
        "%d runs: models %d, oracle failures %d, structure failures %d, "
        "second presolves %d, changed %d"
        % (
            runs,
            total["models"],
            total["oracle"],
            total["structure"],
            total["second"],
            total["changed"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
