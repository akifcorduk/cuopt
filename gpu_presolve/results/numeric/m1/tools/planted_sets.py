# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The verdicts of a planted campaign per option set.

Usage: planted_sets.py <dir of campaign.py run>

Prints, per option set of the run, over all its seeds: the models, the
verdicts exact, tol, WRONG and not judged, and the wrong results by kind
(the kinds of campaign.py: point_off, verdict_hard, ...).
"""

import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import planted_compare as pc  # noqa: E402

NAMES = {"e": "exact", "t": "tol", "W": "WRONG", "n": "not judged"}


def main():
    """Print the table and return the exit code."""
    path = sys.argv[1]
    seeds = pc.seeds_of(path)
    count = Counter()
    kinds = Counter()
    models = 0
    sets = pc.SETS
    for seed in seeds:
        words = pc.verdicts(path, seed)
        models += len(words)
        if words and len(words[0]) == 1:
            sets = ["default"]
        for word in words:
            for k, letter in enumerate(word):
                count[(sets[k], letter)] += 1
        for (_, name), row in pc.wrong(path, seed).items():
            for kind in row["kinds"].split("+"):
                kinds[(name, kind)] += 1
    print(
        "%d seeds (%d to %d), %d models"
        % (len(seeds), seeds[0], seeds[-1], models)
    )
    for name in sets:
        line = ", ".join(
            "%s %d" % (NAMES[letter], count[(name, letter)])
            for letter in "etWn"
        )
        wrong = ", ".join(
            "%s %d" % (kind, n)
            for (s, kind), n in sorted(kinds.items())
            if s == name
        )
        print("%s: %s; wrong by kind: %s" % (name, line, wrong))
    return 0


if __name__ == "__main__":
    sys.exit(main())
