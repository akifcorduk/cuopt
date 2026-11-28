#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""mutant_sets.py <scratch>: the wrong engines of each parent against those of the merged tree.

For every engine: the change it makes (the removed and the added lines of every file of src,
against the tree it was made from). An engine of a parent must be in the merged table with the
same change; where the change differs, it is printed. Also the order of the names of each
parent inside the merged table, and the files that the merged engines change.
"""

import collections
import difflib
import importlib.util
import os
import sys

S = sys.argv[1]


def table(engine):
    path = "%s/export/%s/gpu_presolve/check/make_mutants.py" % (S, engine)
    spec = importlib.util.spec_from_file_location("mm_" + engine, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MUTANTS


def change(engine, name, where):
    tree = "%s/export/%s/gpu_presolve/src" % (S, engine)
    mut = "%s/mutants/%s/%s/src" % (S, where, name)
    out = []
    for f in sorted(os.listdir(tree)):
        a = open(os.path.join(tree, f)).read().split("\n")
        b = open(os.path.join(mut, f)).read().split("\n")
        if a == b:
            continue
        for line in difflib.unified_diff(a, b, lineterm="", n=0):
            if line.startswith(("---", "+++", "@@")):
                continue
            out.append((f, line))
    return out


merged = table("merged")
names = list(merged)
print("merged engines: %d" % len(names))
files = collections.Counter()
by_file = collections.defaultdict(list)
mchange = {}
for n in names:
    mchange[n] = change("merged", n, "src")
    for f in sorted({f for f, _ in mchange[n]}):
        files[f] += 1
        by_file[f].append(n)
for f, c in sorted(files.items()):
    print(
        "  %-28s %3d engines%s"
        % (f, c, (": " + " ".join(by_file[f])) if c <= 6 else "")
    )
origin = collections.defaultdict(list)
for engine, where in [
    ("base", "src_base"),
    ("sw", "src_sw"),
    ("sp", "src_sp"),
    ("pr", "src_pr"),
]:
    t = table(engine)
    pn = list(t)
    missing = [n for n in pn if n not in merged]
    order = [n for n in names if n in t] == pn
    differ = []
    for n in pn:
        if n in merged:
            origin[n].append(engine)
            if change(engine, n, where) != mchange[n]:
                differ.append(n)
    print(
        "%s: %d engines, missing in merged %s, order kept %s, change differs from merged: %s"
        % (engine, len(pn), missing, order, differ)
    )
    for n in differ:
        a, b = change(engine, n, where), mchange[n]
        print("   %s in %s:" % (n, engine))
        for f, line in a[:8]:
            print("      %s %s" % (f, line[:150]))
        print("   %s in merged:" % n)
        for f, line in b[:8]:
            print("      %s %s" % (f, line[:150]))
new = collections.Counter()
for n in names:
    o = [e for e in origin[n] if e != "base"]
    if "base" in origin[n]:
        new["base"] += 1
    else:
        new["+".join(o) if o else "NONE"] += 1
print("merged engines by the work that brought them:", dict(new))
