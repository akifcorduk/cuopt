# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the verdicts of two runs of the planted-class campaign.

Usage: g3_compare.py <dir a> <dir b> <name a> <name b>

The directories hold seed_<seed>.verdicts.txt of tools/numeric/campaign.py
(one letter per model and option set: e exact, t tol, W wrong, n not
judged). For the seeds that both hold: the results by pair of letters, and
every result that is right in a (e or t) and wrong in b, as seed, index of
the model and index of the option set. The gate of a milestone: none.
"""

import glob
import os
import sys
from collections import Counter


def load(path):
    """Return the verdict words of a file, one per model."""
    words = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if " " in line:
                words += line.split(" ")
            else:
                words += list(line)
    return words


def main():
    """Compare and return the exit code."""
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    dir_a, dir_b, name_a, name_b = sys.argv[1:5]
    pairs = Counter()
    turned = []
    models = results = 0
    seeds = []
    for path in sorted(glob.glob(os.path.join(dir_a, "seed_*.verdicts.txt"))):
        other = os.path.join(dir_b, os.path.basename(path))
        if not os.path.exists(other):
            continue
        seed = os.path.basename(path).split("_")[1].split(".")[0]
        a, b = load(path), load(other)
        if len(a) != len(b):
            print("seed %s: %d models against %d" % (seed, len(a), len(b)))
            return 1
        seeds.append(seed)
        models += len(a)
        for k, (wa, wb) in enumerate(zip(a, b)):
            if len(wa) != len(wb):
                print("seed %s model %d: other option sets" % (seed, k))
                return 1
            for s, (la, lb) in enumerate(zip(wa, wb)):
                results += 1
                if la != lb:
                    pairs[la + lb] += 1
                    if la in "et" and lb == "W":
                        turned.append("seed %s model %d set %d" % (seed, k, s))
    changed = ", ".join(
        "%s to %s: %d" % (k[0], k[1], v) for k, v in sorted(pairs.items())
    )
    print(
        "%s against %s: seeds %s, %d models, %d results, %d with another "
        "verdict (%s), %d right in the first and wrong in the second"
        % (
            name_a,
            name_b,
            " ".join(seeds),
            models,
            results,
            sum(pairs.values()),
            changed or "none",
            len(turned),
        )
    )
    for line in turned[:50]:
        print("  turned wrong: " + line)
    return 1 if turned else 0


if __name__ == "__main__":
    sys.exit(main())
