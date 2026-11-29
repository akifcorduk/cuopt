# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Join the outputs of turned_triage.py that ran on parts of the option sets.

Usage: triage_join.py <output of turned_triage.py> [...]

Prints the lines of the results of all files, then the counts by whose
and kind over all sets and per option set, summed over the files, and the
count of every "whose" (M1, M3, each, together).
"""

import sys
from collections import Counter


def main():
    """Print the joined triage."""
    lines, tally, found = [], Counter(), 0
    for path in sys.argv[1:]:
        counting = False
        for line in open(path):
            line = line.rstrip("\n")
            if line.startswith("seed "):
                lines.append(line)
            elif " results right in the base and wrong in the new run" in line:
                found += int(line.split()[0])
            elif line.startswith("by set, whose and kind"):
                counting = True
            elif counting and line.startswith("  "):
                key, _, n = line.strip().rpartition(": ")
                tally[tuple(key.split(" | "))] += int(n)
    print(
        "%d results right in the base and wrong in the new run, %d judged again"
        % (found, len(lines))
    )
    for line in lines:
        print(line)
    whose = Counter()
    for (name, who, kind), n in tally.items():
        if name == "all sets" and kind == "all kinds":
            whose[who] += n
    print(
        "whose: "
        + ", ".join(
            "%s %d" % (who, whose[who])
            for who in ("M1", "M3", "each", "together")
        )
        + " (M1, M3: wrong on that branch alone and right on the other; "
        "each: wrong on both alone; together: right on both alone)"
    )
    print("by set, whose and kind:")
    for (name, who, kind), n in sorted(tally.items()):
        print("  %s | %s | %s: %d" % (name, who, kind, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
