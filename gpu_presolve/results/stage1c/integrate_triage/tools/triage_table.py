# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Table of the exact triage of the skew failures (skew_triage.sh, classify.py).

Usage: triage_table.py <triage file>... [--only <file of "profile seed" lines>]

Prints, per file, the failures by class, and those of the engine class by kind
and by the first step after which the stored model has another exact outcome.
With --only, the lines of the named seeds are printed as well.
"""

import collections
import re
import sys


def main():
    """Print the tables."""
    args = sys.argv[1:]
    only = set()
    if "--only" in args:
        k = args.index("--only")
        for line in open(args[k + 1]):
            w = line.split()
            if len(w) >= 2:
                only.add((w[0], w[1]))
        args = args[:k]
    for path in args:
        rows = []
        for line in open(path):
            if "|" not in line:
                continue
            label, rest = [s.strip() for s in line.split("|", 1)]
            f = dict(re.findall(r"(\w+)=(\S+)", rest))
            f["label"] = tuple(label.split())
            f["rest"] = rest
            rows.append(f)
        classes = collections.Counter(r.get("class", "?") for r in rows)
        print(
            "%s: %d failures classified: %s"
            % (
                path.split("/")[-1],
                len(rows),
                ", ".join("%s %d" % kv for kv in classes.most_common()),
            )
        )
        engine = [r for r in rows if r.get("class") == "engine"]
        kinds = collections.Counter(
            (r.get("kind", "-"), re.sub(r"@\d+", "", r.get("first", "-")))
            for r in engine
        )
        for (kind, first), n in sorted(kinds.items(), key=lambda kv: -kv[1]):
            print("    engine class: %4d  kind=%s first=%s" % (n, kind, first))
        why = collections.Counter(
            r.get("why", "-") for r in rows if r.get("class") == "unclassified"
        )
        for reason, n in why.most_common():
            print("    unclassified: %4d  why=%s" % (n, reason))
        for r in rows:
            if r["label"] in only:
                print(
                    "    seed %s | %s"
                    % (" ".join(r["label"]), r["rest"][:210])
                )


main()
