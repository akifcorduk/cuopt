# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The failures of two runs on the same seeds, with the limit at 64 units and without a limit.

  python3 -I limits.py <tag.64.triage.txt> <tag.inf.triage.txt>

Prints how many seeds fail in both runs, only with the limit and only without it, each split
by the class of the triage in its own run, and the seeds that are of the engine class in one
run and pass or are of another class in the other.
"""

import collections
import re
import sys


def load(path):
    out = {}
    for line in open(path):
        if "|" not in line:
            continue
        label, rest = [s.strip() for s in line.split("|", 1)]
        f = dict(re.findall(r"(\w+)=(\S+)", rest))
        first = re.sub(r"@\d+", "", f.get("first", "-"))
        out[label] = (f.get("class", "?"), f.get("kind", "-"), first)
    return out


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    both = set(a) & set(b)
    only_a, only_b = set(a) - set(b), set(b) - set(a)
    print(
        "failures with the limit %d, without %d, in both %d, only with %d, only without %d"
        % (len(a), len(b), len(both), len(only_a), len(only_b))
    )
    for name, keys, src in (
        ("only with the limit", only_a, a),
        ("only without", only_b, b),
    ):
        c = collections.Counter(src[k][0] for k in keys)
        print(
            "  %s: %s"
            % (name, ", ".join("%s %d" % kv for kv in c.most_common()) or "-")
        )
        for k in sorted(keys):
            if src[k][0] == "engine":
                print(
                    "    engine: %s kind=%s first=%s"
                    % (k, src[k][1], src[k][2])
                )
    ea = {k for k in a if a[k][0] == "engine"}
    eb = {k for k in b if b[k][0] == "engine"}
    print(
        "  engine class: with the limit %d, without %d, in both %d"
        % (len(ea), len(eb), len(ea & eb))
    )
    changed = [k for k in both if a[k][0] != b[k][0]]
    for k in sorted(changed):
        print("    class differs: %s with %s, without %s" % (k, a[k], b[k]))


main()
