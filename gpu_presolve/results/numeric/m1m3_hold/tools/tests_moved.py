# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the default hold changed in the tests: names, pending marks, table lines.

Usage: tests_moved.py <tests dir of the merge (15ae1c320)> <tests dir of the tree>
                      <model_tests.tsv of the merge> <model_tests.tsv of the tree>

First the tests by name, read from the sources (GPRS_TEST and
GPRS_PENDING_TEST of tests/*.cpp): the tests of the merge that the tree
does not have (a test that was deleted or renamed), the tests that are
new, and the tests whose pending mark or milestone changed. Then the
table of the model tests (tools/numeric/unit_tests.py --table): the lines
that are new, the lines that are gone, and for every line that changed the
fields that differ; every other line is equal byte for byte.
"""

import os
import re
import sys

PATTERN = re.compile(
    r"^GPRS_(PENDING_)?TEST\(\s*(\w+)(?:,\s*\"([^\"]*)\")?", re.M
)


def tests_of(directory):
    """Return the tests of a directory: name -> (file, milestone or '-')."""
    found = {}
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".cpp"):
            continue
        text = open(os.path.join(directory, name)).read()
        for m in PATTERN.finditer(text):
            found[m.group(2)] = (name, m.group(3) if m.group(1) else "-")
    return found


def table_of(path):
    """Return the head and the lines of a table by test name."""
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        rows = {}
        for line in f:
            w = line.rstrip("\n").split("\t")
            rows[w[0]] = w
    return head, rows


def main():
    """Print the differences and return 0."""
    a, b = tests_of(sys.argv[1]), tests_of(sys.argv[2])
    pending_a = sum(1 for _, m in a.values() if m != "-")
    pending_b = sum(1 for _, m in b.values() if m != "-")
    print(
        "tests in the sources: the merge %d (%d pending), the tree %d (%d "
        "pending)" % (len(a), pending_a, len(b), pending_b)
    )
    gone = sorted(set(a) - set(b))
    new = sorted(set(b) - set(a))
    print(
        "tests of the merge that the tree does not have by that name: %d"
        % len(gone)
    )
    for name in gone:
        print("  %s (%s, %s)" % (name, a[name][0], a[name][1]))
    print("tests of the tree that the merge does not have: %d" % len(new))
    for name in new:
        print(
            "  %s (%s, %s)"
            % (
                name,
                b[name][0],
                "pending " + b[name][1] if b[name][1] != "-" else "enabled",
            )
        )
    marks = sorted(n for n in set(a) & set(b) if a[n][1] != b[n][1])
    print("tests whose pending mark or milestone changed: %d" % len(marks))
    for name in marks:
        print("  %s: %s -> %s" % (name, a[name][1], b[name][1]))
    head, ta = table_of(sys.argv[3])
    _, tb = table_of(sys.argv[4])
    print(
        "the table of the model tests: the merge %d lines, the tree %d lines"
        % (len(ta), len(tb))
    )
    print("lines that are gone: %d" % len(set(ta) - set(tb)))
    for name in sorted(set(ta) - set(tb)):
        print("  %s" % name)
    print("lines that are new: %d" % len(set(tb) - set(ta)))
    for name in sorted(set(tb) - set(ta)):
        w = tb[name]
        print(
            "  %s | %s | options: %s | %s"
            % (name, w[1] if w[1] != "-" else "enabled", w[4], w[8])
        )
    changed = sorted(n for n in set(ta) & set(tb) if ta[n] != tb[n])
    print("lines that changed: %d" % len(changed))
    for name in changed:
        fields = [
            "%s: %s -> %s" % (head[k], ta[name][k], tb[name][k])
            for k in range(len(head))
            if ta[name][k] != tb[name][k]
        ]
        print("  %s | %s" % (name, " | ".join(fields)))
    print(
        "lines equal byte for byte: %d"
        % sum(1 for n in set(ta) & set(tb) if ta[n] == tb[n])
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
