# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The output of run_mutants.sh as a table: one test per line.

Usage: mutant_table.py <output of run_mutants.sh> [...]

A line of run_mutants.sh is "<engine>: exit <code> | <totals> | <tests
that fail>"; the tests go on lines of their own.
"""

import sys


def main():
    """Print the table."""
    for path in sys.argv[1:]:
        for line in open(path):
            line = line.rstrip("\n")
            if " | " not in line:
                print(line)
                continue
            head, total, failing = [x.strip() for x in line.split("|")]
            print("%s | %s" % (head, total))
            for test in failing.split():
                print("    " + test)
    return 0


if __name__ == "__main__":
    sys.exit(main())
