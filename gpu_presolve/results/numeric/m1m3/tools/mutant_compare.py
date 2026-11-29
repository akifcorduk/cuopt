# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The wrong engines on the merged tree against the tables of the branches.

Usage: mutant_compare.py <mutants.txt of mutants_m1m3.sh> <stored table>...

A line of run_mutants.sh is "<engine>: exit <code> | <totals> | <tests
that fail>". A stored table has such lines, or the form of
results/numeric/m3/tools/mutant_table.py with one test per line; where an
engine is in several tables or several times in one, the last one counts
(the tables of a review come after those of its milestone).
Prints, per engine: the exit code and the totals on the merged tree,
whether a named test fails (caught), the tests that fail on the merged
tree, and against the stored table the tests that fail only here and only
there. The exit code is 1 when an engine fails no test.
"""

import sys


def read(path):
    """Return the engines of a table: name -> (head, set of tests)."""
    engines, current = {}, None
    for line in open(path):
        line = line.rstrip("\n")
        if ": exit " in line and " | " in line and not line.startswith(" "):
            parts = [x.strip() for x in line.split("|")]
            current = parts[0].split(":")[0]
            tests = set(parts[2].split()) if len(parts) > 2 else set()
            if len(parts) > 2 and parts[2].startswith("("):
                tests = set()
            engines[current] = [" | ".join(parts[:2]), tests]
        elif current and line.startswith("    ") and " " not in line.strip():
            engines[current][1].add(line.strip())
        elif line.strip() and not line.startswith(" "):
            current = None
    return engines


def main():
    """Print the comparison and return the exit code."""
    merged = read(sys.argv[1])
    stored = {}
    for path in sys.argv[2:]:
        stored.update(read(path))
    missed = []
    for name, (head, tests) in merged.items():
        print("%s | %s" % (head, "caught" if tests else "NOT CAUGHT"))
        if not tests:
            missed.append(name)
        for test in sorted(tests):
            print("    " + test)
        if name in stored:
            before = stored[name][1]
            more, fewer = sorted(tests - before), sorted(before - tests)
            print(
                "  on its branch: %s; fails only on the merged tree: %s; "
                "only on the branch: %s"
                % (
                    stored[name][0],
                    ", ".join(more) or "none",
                    ", ".join(fewer) or "none",
                )
            )
        else:
            print("  on its branch: no stored line")
    print(
        "%d wrong engines, %d caught by a named test%s"
        % (
            len(merged),
            len(merged) - len(missed),
            "; not caught: " + ", ".join(missed) if missed else "",
        )
    )
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
