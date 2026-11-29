# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the verdict files of two planted campaigns, model by model.

Usage: planted_compare.py <dir a> <dir b> <seed> ...

seed_<seed>.verdicts.txt of tools/numeric/campaign.py holds one word per
model and one letter per option set (e exact, t within the tolerance, W
wrong, and others for a result that was not judged). Prints, over the
seeds, the results of a by letter, the results whose letter differs in b,
and of those the ones that go from e or t to W: no model that a gets right
may turn wrong.
"""

import sys
from pathlib import Path


def words(path):
    """Return the verdict words of a file."""
    return Path(path).read_text().split()


def main():
    """Print the comparison."""
    a_dir, b_dir = sys.argv[1], sys.argv[2]
    letters = {}
    moved = {}
    models = results = 0
    for seed in sys.argv[3:]:
        a = words("%s/seed_%s.verdicts.txt" % (a_dir, seed))
        b = words("%s/seed_%s.verdicts.txt" % (b_dir, seed))
        if len(a) != len(b):
            print("seed %s: %d and %d models" % (seed, len(a), len(b)))
            return 1
        models += len(a)
        for k, (x, y) in enumerate(zip(a, b)):
            for s, (p, q) in enumerate(zip(x, y)):
                results += 1
                letters[p] = letters.get(p, 0) + 1
                if p != q:
                    moved[(p, q)] = moved.get((p, q), 0) + 1
                    if len(moved) < 20 and moved[(p, q)] <= 3:
                        print(
                            "  seed %s model %d set %d: %s -> %s"
                            % (seed, k, s, p, q)
                        )
    print(
        "%d models, %d results; in the first run: %s"
        % (
            models,
            results,
            ", ".join("%s %d" % kv for kv in sorted(letters.items())),
        )
    )
    print(
        "results with another letter in the second run: %d%s"
        % (
            sum(moved.values()),
            "".join(
                " | %s -> %s: %d" % (p, q, n)
                for (p, q), n in sorted(moved.items())
            ),
        )
    )
    wrong = sum(n for (p, q), n in moved.items() if p in "et" and q == "W")
    print("from exact or within the tolerance to WRONG: %d" % wrong)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
