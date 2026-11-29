#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ident_total.py <scratch> <build>: totals of the identity matrix on random models from the
files that tools/ident_stream.py wrote: per comparison the lines, the differing lines by class,
and the differing lines by class for the twelve older profiles, parallel_scale, scale_pair and
scale_chain.
"""

import ast
import collections
import glob
import os
import re
import sys

S, build = sys.argv[1], sys.argv[2]
names = ["e1", "e2", "e6", "e3", "e5", "e4a", "e4b"]
NEW = ("parallel_scale", "scale_pair", "scale_chain")
for name in names:
    files = sorted(
        glob.glob(os.path.join(S, "ident", build, name + "__*.txt"))
    )
    if not files:
        continue
    lines = differ = 0
    classes = collections.Counter()
    group = collections.defaultdict(collections.Counter)
    detail = collections.defaultdict(collections.Counter)
    old_kinds = collections.Counter()
    exits = set()
    for f in files:
        cls = None
        for line in open(f):
            m = re.match(r"lines (\d+) differing (\d+)", line)
            if m:
                lines += int(m.group(1))
                differ += int(m.group(2))
                continue
            m = re.match(r"exit codes (\d+) (\d+)", line)
            if m:
                exits.add((m.group(1), m.group(2)))
                continue
            m = re.match(r"  class (.+?)\s+(\d+)$", line)
            if m:
                cls = m.group(1).strip()
                classes[cls] += int(m.group(2))
                continue
            m = re.match(r"      (.+?)\s+(\d+)$", line)
            if m and cls:
                detail[cls][m.group(1).strip()] += int(m.group(2))
                continue
            m = re.match(
                r"  profile (\S+)\s+lines (\d+) differing (.+)$", line
            )
            if m:
                cls = None
                d = ast.literal_eval(m.group(3))
                if d:
                    g = (
                        m.group(1)
                        if m.group(1) in NEW
                        else "twelve older profiles"
                    )
                    for k, v in d.items():
                        group[g][k] += v
                        if g == "twelve older profiles" and k not in (
                            "work",
                            "calls",
                        ):
                            old_kinds[
                                os.path.basename(f).split("__")[1][:-4]
                            ] += v
    print(
        "%s %s: comparisons %d, lines %d, differing %d, exit codes %s"
        % (name, build, len(files), lines, differ, sorted(exits))
    )
    for c, n in classes.most_common():
        extra = ", ".join("%s %d" % kv for kv in detail[c].most_common(6))
        print("    %-18s %9d   %s" % (c, n, extra))
    for g in ["twelve older profiles"] + list(NEW):
        if group[g]:
            print("    %-22s %s" % (g, dict(group[g])))
    if old_kinds:
        print(
            "    twelve older profiles beyond work and calls, by kind and mode: %s"
            % dict(old_kinds)
        )
