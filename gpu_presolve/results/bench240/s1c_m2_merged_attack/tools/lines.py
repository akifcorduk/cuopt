#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lost or doubled lines of a three-way merge, by multiset count per file.

For every file outside results/ and every distinct line L:
  expected(merged) = base + sum over works (work - base)
and the merged tree is compared with it. Also says which works changed each file and
whether the merged file equals a sequential three-way file merge of the works.
"""

import os
import sys
import subprocess
import collections
import tempfile
import json

S = sys.argv[1]
names = ["sw", "sp", "pr"]


def tree(n):
    root = os.path.join(S, "export", n, "gpu_presolve")
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            r = os.path.relpath(p, root)
            if r.startswith("results/"):
                continue
            out[r] = p
    return out


T = {n: tree(n) for n in ["base", "merged"] + names}


def read(n, r):
    p = T[n].get(r)
    if p is None:
        return None
    with open(p, "rb") as f:
        return f.read()


def merge_file(cur, b, other):
    with tempfile.TemporaryDirectory() as td:
        pa, pb, pc = [os.path.join(td, x) for x in "abc"]
        open(pa, "wb").write(cur)
        open(pb, "wb").write(b)
        open(pc, "wb").write(other)
        q = subprocess.run(
            ["git", "merge-file", "-p", pa, pb, pc], capture_output=True
        )
        return q.stdout, q.returncode


allf = sorted(set().union(*[set(T[n]) for n in T]))
report = []
tot = collections.Counter()
for r in allf:
    b = read("base", r)
    m = read("merged", r)
    w = {n: read(n, r) for n in names}
    changed = [n for n in names if w[n] != b]
    if not changed:
        if m != b:
            report.append(
                {
                    "file": r,
                    "note": "merged differs from base, no work changed it",
                    "in_base": b is not None,
                    "in_merged": m is not None,
                }
            )
        continue
    tot["files changed by %d works" % len(changed)] += 1

    def cnt(x):
        return collections.Counter((x or b"").split(b"\n"))

    cb, cm = cnt(b), cnt(m)
    cw = {n: cnt(w[n]) for n in names}
    keys = set(cb) | set(cm)
    for n in names:
        keys |= set(cw[n])
    bad = []
    added = removed = 0
    for L in keys:
        e = cb[L] + sum(cw[n][L] - cb[L] for n in names)
        for n in names:
            d = cw[n][L] - cb[L]
            if d > 0:
                added += d
            if d < 0:
                removed -= d
        if cm[L] != e:
            bad.append(
                {
                    "line": L.decode("utf8", "replace"),
                    "base": cb[L],
                    "works": [cw[n][L] for n in names],
                    "merged": cm[L],
                    "expected": e,
                }
            )
    tot["added lines"] += added
    tot["removed lines"] += removed
    auto = None
    if all(x is not None for x in [b] + [w[n] for n in changed]):
        cur = w[changed[0]]
        confl = 0
        for n in changed[1:]:
            cur, rc = merge_file(cur, b, w[n])
            confl += rc
        auto = [cur == m, confl]
    elif b is None and len(changed) == 1:
        auto = [w[changed[0]] == m, 0]
    report.append(
        {
            "file": r,
            "changed": changed,
            "auto": auto,
            "nbad": len(bad),
            "bad": bad,
            "in_merged": m is not None,
        }
    )
json.dump(
    {"tot": tot, "report": report},
    open(os.path.join(S, "an", "lines.json"), "w"),
    indent=1,
)
print(dict(tot))
for x in report:
    if "note" in x:
        print(x)
        continue
    print(
        "%-44s %-10s auto=%-12s mismatched=%d%s"
        % (
            x["file"],
            "+".join(x["changed"]),
            x["auto"],
            x["nbad"],
            "" if x["in_merged"] else " ABSENT IN MERGED",
        )
    )
