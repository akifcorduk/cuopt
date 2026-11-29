# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the unit tests do with the four switches in today's position.

Usage: tests_today_table.py <tests dir of the base> <tests dir of the tree>
                            <output of gprs_tests in today's position>
                            [<output of gprs_tests of the tree as it is>]

The third argument is <build>.tests.txt of tests_in_todays_position.sh: the
tests of the tree with the defaults of the four new switches at the engine
before the two milestones. Every test of the tree is put into one class by
its name and its text in the two source trees (the lines from GPRS_TEST or
GPRS_PENDING_TEST to the closing brace):
  base test, same text      a test of the base that the milestones left as it
                            is: it has to pass, as it does in the base
  base test, changed text   a test of the base that a milestone rewrote
  base pending, same text   pending in the base and in the tree: it has to
                            fail as expected
  base pending, enabled     pending in the base, a test in the tree: it has
                            to fail in today's position, where its defect is
  new test, new pending     not in the base
Prints the count of each class by what the run in today's position says
(pass, FAIL, pending), every test that fails with its class, and, as the
line that the gate reads, the tests of the base with the same text that do
not pass and the pending ones with the same text that do not stay pending.
The exit code is 1 when there is one.
"""

import os
import re
import sys
from collections import Counter

HEAD = re.compile(r"^GPRS_(PENDING_)?TEST\((\w+)")


def tests_of(directory):
    """Return the tests of a source tree: name -> (pending, text).

    A name is unique per source file only; of two tests with one name the
    texts are joined, in the order of the file names.
    """
    found = {}
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".cpp"):
            continue
        lines = open(os.path.join(directory, name)).read().split("\n")
        k = 0
        while k < len(lines):
            # A long head is broken behind its parenthesis.
            head = lines[k]
            if head in ("GPRS_TEST(", "GPRS_PENDING_TEST(") and k + 1 < len(
                lines
            ):
                head += lines[k + 1].strip()
            m = HEAD.match(head)
            if not m:
                k += 1
                continue
            end = k
            if lines[k].rstrip().endswith("}"):
                # A test on one line.
                body = lines[k].partition(")")[2]
            else:
                while end < len(lines) and lines[end] != "}":
                    end += 1
                body = "\n".join(lines[k + 1 : end + 1])
            # The head without the macro: an enabled test keeps its text.
            before = found.get(m.group(2), (False, ""))
            found[m.group(2)] = (
                before[0] or bool(m.group(1)),
                before[1] + body,
            )
            k = end + 1
    return found


def results_of(path):
    """Return the outcome of every test of a run: name -> pass|FAIL|pending."""
    out = {}
    for line in open(path):
        m = re.match(r"(pass|FAIL|pending) (\w+)", line)
        if m and not line.startswith("pending by milestone"):
            out[m.group(2)] = m.group(1)
    return out


def main():
    """Print the table and return the exit code."""
    base, tree = tests_of(sys.argv[1]), tests_of(sys.argv[2])
    today = results_of(sys.argv[3])
    asis = results_of(sys.argv[4]) if len(sys.argv) > 4 else {}
    classes, rows = Counter(), []
    bad = []
    for name, (pending, text) in sorted(tree.items()):
        if name in base:
            was_pending, old = base[name]
            same = old == text
            if was_pending and not pending:
                kind = "base pending, enabled"
            elif was_pending:
                kind = "base pending, %s text" % (
                    "same" if same else "changed"
                )
            elif pending:
                kind = "base test, now pending"
            else:
                kind = "base test, %s text" % ("same" if same else "changed")
        else:
            kind = "new pending" if pending else "new test"
        outcome = today.get(name, "not run")
        classes[(kind, outcome)] += 1
        if outcome == "FAIL":
            rows.append((kind, name, asis.get(name, "")))
        if kind == "base test, same text" and outcome != "pass":
            bad.append((name, outcome))
        if kind == "base pending, same text" and outcome != "pending":
            bad.append((name, outcome))
    print(
        "%d tests in the tree, %d in the base; in today's position: %s"
        % (
            len(tree),
            len(base),
            ", ".join(
                "%s %d" % kv for kv in sorted(Counter(today.values()).items())
            ),
        )
    )
    for (kind, outcome), n in sorted(classes.items()):
        print("  %-26s %-8s %d" % (kind, outcome, n))
    print("tests that fail in today's position:")
    for kind, name, now in rows:
        print(
            "  %-26s %s%s"
            % (kind, name, " (as it is: %s)" % now if now else "")
        )
    print(
        "tests of the base with the same text that do not pass, and pending "
        "tests of the base with the same text that do not stay pending: %d"
        % len(bad)
    )
    for name, outcome in bad:
        print("  %s: %s" % (name, outcome))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
