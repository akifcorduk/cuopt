# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Find campaign seeds on which the structure check is not silent.

Usage: structure_scan.py <gprs_numeric> <profile> <first seed> <count>
                         -- <generator flags>

The campaign tool names a structure failure only where the oracle passes;
on a model that the oracle cannot decide (with --free-singletons: a
continuous singleton column next to the continuous core column) it only
counts it. This writes the models of the seeds (gprs_numeric gen) and runs
them through the driver at the options of each seed (variant) and at the
defaults; it prints the seeds whose structure check is not silent, with
the line of the check.
"""

import subprocess
import sys


def main():
    """Scan the seeds and return the exit code."""
    if "--" not in sys.argv or len(sys.argv) < 6:
        print(__doc__)
        return 2
    cut = sys.argv.index("--")
    driver, profile, first, count = sys.argv[1:cut]
    flags = sys.argv[cut + 1 :]
    lines = []
    for seed in range(int(first), int(first) + int(count)):
        text = subprocess.run(
            [driver, "gen", "s%d" % seed, profile, str(seed)] + flags,
            capture_output=True,
            text=True,
        ).stdout
        lines += [x for x in text.splitlines() if x[:2] in ("M ", "C ", "R ")]
        lines += ["O seed variant %d" % seed, "E"]
    out = subprocess.run(
        [driver, "run", "default,seed"],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
    ).stdout
    found = 0
    model = ""
    for line in out.splitlines():
        w = line.split()
        if w and w[0] == "RES":
            model = w[1]
        elif w and w[0] == "SC" and w[2] == "0":
            found += 1
            print("%s %s: %s" % (profile, model[1:], line[:300]))
    print(
        "%s seeds from %s: %d results with a structure failure"
        % (count, first, found)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
