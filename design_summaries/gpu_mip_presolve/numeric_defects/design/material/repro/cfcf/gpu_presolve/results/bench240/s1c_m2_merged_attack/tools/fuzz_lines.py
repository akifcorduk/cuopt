#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lines of each work's file that are missing in the merged file(s), and merged lines of no work.
fuzz_lines.py <scratch> <relative file> [extra merged file]...
"""

import collections
import sys

S = sys.argv[1]
rel = sys.argv[2]
extra = sys.argv[3:]


def lines(n, r):
    try:
        return (
            open("%s/export/%s/gpu_presolve/%s" % (S, n, r)).read().split("\n")
        )
    except OSError:
        return []


mf = lines("merged", rel)
cm = collections.Counter(mf)
for e in extra:
    cm += collections.Counter(lines("merged", e))
allw = collections.Counter()
for n in ["sw", "sp", "pr"]:
    w = lines(n, rel)
    cw = collections.Counter(w)
    allw = allw | cw
    print("=== lines of %s %s missing in merged (count lower):" % (n, rel))
    seen = set()
    for i, text in enumerate(w):
        if cm[text] < cw[text] and text.strip() and text not in seen:
            seen.add(text)
            print("  %4d| %s" % (i + 1, text))
print("=== lines of merged %s in no work:" % rel)
for i, text in enumerate(mf):
    if allw[text] == 0:
        print("  %4d| %s" % (i + 1, text))
