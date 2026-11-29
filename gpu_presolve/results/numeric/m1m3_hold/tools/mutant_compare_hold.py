# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The wrong engines on the tree of the hold against the table of the merged tree.

Usage: mutant_compare_hold.py <mutants.txt of mutants_hold.sh>
                              <results/numeric/m1m3/gates/wrong_engines.txt>

A line of run_mutants_hold.sh is "<engine>: exit <code> | <totals> | <tests
that fail>". The stored table of the merge has "<engine>: exit <code> |
<totals> | caught" and one test per line below it.
Prints, per engine: the exit code and the totals on this tree, whether a
named test fails (caught), the tests that fail, and against the stored
line of the merged tree the tests that fail only here and only there
(a test that the hold renamed is named in both lists).
The exit code is 1 when an engine fails no test.
"""

import sys


def read_run(path):
    """Return the engines of a run: name -> (head, set of tests)."""
    engines = {}
    for line in open(path):
        line = line.rstrip("\n")
        if ": exit " in line and " | " in line and not line.startswith(" "):
            parts = [x.strip() for x in line.split("|")]
            name = parts[0].split(":")[0]
            tests = set(parts[2].split()) if len(parts) > 2 else set()
            engines[name] = [" | ".join(parts[:2]), tests]
        elif line.strip() and ": does not" in line:
            engines[line.split(":")[0]] = [line, set()]
    return engines


def read_stored(path):
    """Return the engines of the stored table: name -> (head, set of tests)."""
    engines, current = {}, None
    for line in open(path):
        line = line.rstrip("\n")
        if ": exit " in line and " | " in line and not line.startswith(" "):
            parts = [x.strip() for x in line.split("|")]
            current = parts[0].split(":")[0]
            engines[current] = [" | ".join(parts[:2]), set()]
        elif current and line.startswith("    ") and " " not in line.strip():
            engines[current][1].add(line.strip())
        elif line.strip() and not line.startswith("    "):
            current = None
    return engines


def main():
    """Print the comparison and return the exit code."""
    here = read_run(sys.argv[1])
    stored = read_stored(sys.argv[2])
    missed = []
    with_line = same = 0
    for name, (head, tests) in here.items():
        print("%s | %s" % (head, "caught" if tests else "NOT CAUGHT"))
        if not tests:
            missed.append(name)
        for test in sorted(tests):
            print("    " + test)
        if name in stored:
            before = stored[name][1]
            more, fewer = sorted(tests - before), sorted(before - tests)
            with_line += 1
            same += not more and not fewer
            print(
                "  on the merged tree: %s; fails only here: %s; only on the "
                "merged tree: %s"
                % (
                    stored[name][0],
                    ", ".join(more) or "none",
                    ", ".join(fewer) or "none",
                )
            )
        else:
            print("  on the merged tree: no stored line (new with the hold)")
    print(
        "%d wrong engines, %d caught by a named test%s"
        % (
            len(here),
            len(here) - len(missed),
            "; not caught: " + ", ".join(missed) if missed else "",
        )
    )
    print(
        "%d of them have a line in the table of the merged tree; %d of those "
        "fail the same tests here as there" % (with_line, same)
    )
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
