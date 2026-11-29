#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own identity driver on the dumps (not run_engine.py / compare_runs.py).

vident.py run <gprs_presolve> <dump dir> <out dir> <jobs> [--only a,b,...] [-- flags...]
    gprs_presolve <dump> --json <out dir>/<name>.json flags, <jobs> at a time.
vident.py cmp <out a> <out b> [--ignore key,key]
    Every field of the two reports of each instance except times ("seconds") and the
    options; a key that only one side has is listed once and not compared.
vident.py sizes <out>
    Status counts, fixed points, sum of reduced nonzeros, sums of the counters of the repair.
"""

import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

# Times, and the options of the run (which differ by design between the sides).
SKIP = {"seconds", "seconds_outside_rules", "options"}


def run(args):
    binary, dumps, out, jobs = args[0], args[1], args[2], int(args[3])
    rest = args[4:]
    only = None
    if rest and rest[0] == "--only":
        only = set(rest[1].split(","))
        rest = rest[2:]
    flags = rest[1:] if rest and rest[0] == "--" else rest
    os.makedirs(out, exist_ok=True)
    names = sorted(n[:-4] for n in os.listdir(dumps) if n.endswith(".csr"))
    if only is not None:
        names = [n for n in names if n in only]

    def one(name):
        cmd = [
            binary,
            os.path.join(dumps, name + ".csr"),
            "--json",
            os.path.join(out, name + ".json"),
        ] + flags
        p = subprocess.run(cmd, capture_output=True, text=True)
        with open(os.path.join(out, name + ".log"), "w") as f:
            f.write(p.stdout + p.stderr)
        return name, p.returncode

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(one, names))
    bad = [(n, c) for n, c in codes if c != 0]
    print(
        "%s: %d instances, %d with a non-zero exit %s"
        % (out, len(codes), len(bad), bad[:5])
    )


def load(out):
    reports = {}
    for n in sorted(os.listdir(out)):
        if n.endswith(".json"):
            reports[n[:-5]] = json.load(open(os.path.join(out, n)))
    return reports


def walk(a, b, path, ignore, diffs, onesided):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP or k in ignore or k.endswith("seconds"):
                continue
            if k not in a or k not in b:
                onesided[path + "/" + k] += 1
                continue
            walk(a[k], b[k], path + "/" + k, ignore, diffs, onesided)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(path + " (length)")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, "%s[%d]" % (path, i), ignore, diffs, onesided)
    elif a != b:
        diffs.append("%s: %r | %r" % (path, a, b))


def cmp(args):
    a, b = load(args[0]), load(args[1])
    ignore = set()
    if len(args) > 3 and args[2] == "--ignore":
        ignore = set(args[3].split(","))
    names = sorted(set(a) & set(b))
    differ, onesided = 0, Counter()
    shown = 0
    for n in names:
        diffs = []
        walk(a[n], b[n], "", ignore, diffs, onesided)
        if diffs:
            differ += 1
            if shown < 5:
                shown += 1
                print("  %s: %s" % (n, "; ".join(diffs[:4])))
    print(
        "%s against %s: %d instances in both (%d | %d), %d differ in a compared field; keys "
        "on one side only: %s"
        % (
            os.path.basename(args[1]),
            os.path.basename(args[0]),
            len(names),
            len(a),
            len(b),
            differ,
            ", ".join("%s x%d" % kv for kv in sorted(onesided.items()))
            or "none",
        )
    )
    return 1 if differ else 0


def sizes(args):
    r = load(args[0])
    status, fixed, nnz, numeric, band = Counter(), 0, 0, Counter(), 0
    keys = Counter()
    for n, rep in r.items():
        for k in rep:
            keys[k] += 1
        status[rep.get("status")] += 1
        fixed += 1 if rep.get("fixed_point") in (True, 1) else 0
        red = rep.get("reduced") or {}
        nnz += red.get("nnz", 0)
        for k, v in (rep.get("numeric") or {}).items():
            numeric[k] += v
        band += (rep.get("column_counts") or {}).get("band_refused", 0)
    print(
        "%s: %d instances, status %s, fixed points %d, reduced nonzeros %d, numeric %s, "
        "band_refused %d"
        % (
            os.path.basename(args[0]),
            len(r),
            dict(status),
            fixed,
            nnz,
            dict(numeric),
            band,
        )
    )
    return 0


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        return run(sys.argv[2:])
    if cmd == "cmp":
        return cmp(sys.argv[2:])
    if cmd == "sizes":
        return sizes(sys.argv[2:])


sys.exit(main())
