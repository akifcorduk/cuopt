# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stored verdicts of single models of a planted campaign.

Usage: planted_letters.py <dir of campaign.py run> <seed> <index> ...

Prints, per (seed, index), the letters of the model in the option sets of
the run (e exact, t tol, W wrong, n not judged), in the order of the sets.
"""

import os
import sys


def letters(path, seed, index):
    """Return the letters of one model."""
    with open(os.path.join(path, "seed_%d.verdicts.txt" % seed)) as f:
        words = f.read().split()
    return words[index]


def main():
    """Print the letters and return the exit code."""
    path = sys.argv[1]
    rest = [int(a) for a in sys.argv[2:]]
    for seed, index in zip(rest[0::2], rest[1::2]):
        print(seed, index, letters(path, seed, index))
    return 0


if __name__ == "__main__":
    sys.exit(main())
