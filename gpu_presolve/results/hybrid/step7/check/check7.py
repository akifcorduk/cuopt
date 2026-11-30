# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recount of step 7 from the node's result files: sums, size classes, equality, parts."""

import csv
import glob
import io
import json
import os
import subprocess
import sys

DEPS = "/home/scratch.acoerduek_sw/gpu_presolve_deps"
R = DEPS + "/results/hybrid/step7"
HEAD = "49f4f61d5133e70ec55c95cec456b5c22eff5edb"


def total(d):
    """Helper of the check: total."""
    r = d.get("device_rounds") or {}
    if r.get("ran"):
        return r["seconds"] + r["engine_seconds"]
    return d["seconds"]


def load(root, sets):
    """Helper of the check: load."""
    best, count = {}, {}
    for f in glob.glob(root + "/pass*/*/*.json"):
        s = os.path.basename(os.path.dirname(f))
        if s not in sets:
            continue
        p = f.split("/pass")[1].split("/")[0]
        inst, side = os.path.basename(f)[:-5].rsplit(".", 1)
        d = json.load(open(f))
        if "seconds" not in d:
            continue
        count[(p, s, side)] = count.get((p, s, side), 0) + 1
        key = (s, side, inst)
        sec = total(d)
        if key not in best or sec < best[key][0]:
            best[key] = (sec, d)
        ck = (s, side, inst, "call")
        if "call_seconds" in d and (
            ck not in best or d["call_seconds"] < best[ck][0]
        ):
            best[ck] = (d["call_seconds"], d)
    return best, count


def sums(best, s, side, pick=None):
    """Helper of the check: sums."""
    v = [
        b[0]
        for k, b in best.items()
        if len(k) == 3
        and k[0] == s
        and k[1] == side
        and (pick is None or pick(k[2], b[1]))
    ]
    return sum(v), len(v)


def calls(best, s, side):
    """Helper of the check: calls."""
    v = [
        b[0]
        for k, b in best.items()
        if len(k) == 4 and k[0] == s and k[1] == side
    ]
    return sum(v), len(v)


sets = ("nine", "dev", "bench")
sides = ("a", "a2", "e0", "e0t", "e1", "e2", "e3")
best, count = load(R + "/time_spr0417_2", sets)
print(
    "time_spr0417_2: files per pass/set/side",
    sorted(set(count.values())),
    "groups",
    len(count),
)
for s in sets:
    print(
        s,
        " | ".join(
            "%s %.3f (n=%d)" % ((side,) + sums(best, s, side))
            for side in sides
        ),
    )
    print(
        s,
        "call_seconds",
        " | ".join(
            "%s %.3f (n=%d)" % ((side,) + calls(best, s, side))
            for side in sides
        ),
    )

# HiGHS plain per instance of the 240 from the repository
hi = {}
for name in ("bench_small_plain.csv", "bench_large_plain.csv"):
    t = subprocess.run(
        [
            "git",
            "-C",
            DEPS + "/src/v4",
            "show",
            HEAD + ":gpu_presolve/results/hybrid/combined/highs/" + name,
        ],
        capture_output=True,
        text=True,
    ).stdout
    for row in csv.DictReader(io.StringIO(t)):
        hi[row["name"]] = (int(row["nnz"]), float(row["presolve_seconds"]))
print(
    "HiGHS plain instances",
    len(hi),
    "sum %.3f" % sum(v[1] for v in hi.values()),
)
classes = (
    ("below 1e5", 0, 10**5),
    ("1e5 to 1e6", 10**5, 10**6),
    ("from 1e6", 10**6, 10**12),
    ("all", 0, 10**12),
)
for label, lo, up in classes:
    names = [n for n, (z, _) in hi.items() if lo <= z < up]
    row = [label, "n=%d" % len(names)]
    for side in ("a", "a2", "e0", "e2"):
        row.append(
            "%s %.3f" % (side, sum(best[("bench", side, n)][0] for n in names))
        )
    row.append("highs %.3f" % sum(hi[n][1] for n in names))
    print("bench", " | ".join(row))
faster = [n for n in hi if best[("bench", "e2", n)][0] < hi[n][1]]
slower = [n for n in hi if best[("bench", "e2", n)][0] >= hi[n][1]]
print(
    "e2 faster than HiGHS plain on %d of %d; the other %d lose %.3f s in sum; largest nnz among them %d"
    % (
        len(faster),
        len(hi),
        len(slower),
        sum(best[("bench", "e2", n)][0] - hi[n][1] for n in slower),
        max([hi[n][0] for n in slower] or [0]),
    )
)
fa = [
    n for n in hi if best[("bench", "e2", n)][0] < best[("bench", "a", n)][0]
]
print("e2 faster than a (CPU default) on %d of %d" % (len(fa), len(hi)))
sw = sum(
    min(best[("bench", "a", n)][0], 1e9)
    if hi[n][0] < 10**5
    else best[("bench", "e2", n)][0]
    for n in hi
)
print(
    "size switch at 1e5 nnz (a below, e2 from): %.3f s; per-instance best of a and e2: %.3f s"
    % (
        sw,
        sum(
            min(best[("bench", "a", n)][0], best[("bench", "e2", n)][0])
            for n in hi
        ),
    )
)

# equality pass: my own count
runs = {}
for f in glob.glob(R + "/equal_spr0417_2/pass1/*/*.json"):
    inst, side = os.path.basename(f)[:-5].rsplit(".", 1)
    d = json.load(open(f))
    runs[(os.path.basename(os.path.dirname(f)), inst, side)] = (
        d.get("status"),
        json.dumps(d.get("reduced"), sort_keys=True),
        d.get("hash"),
        d.get("exit_code"),
    )
for side in sorted({k[2] for k in runs if not k[2].startswith("base_")}):
    base = "base_full" if "_full" in side else "base_part"
    tot = [k for k in runs if k[2] == side]
    same = [k for k in tot if runs.get((k[0], k[1], base)) == runs[k]]
    zero = [k for k in tot if runs[k][2] in (None, "0000000000000000")]
    print(
        "equal %-24s %d of %d against %s; without a hash %d; distinct statuses %s"
        % (
            side,
            len(same),
            len(tot),
            base,
            len(zero),
            sorted({runs[k][0] for k in tot}),
        )
    )

# parts: hybrid without the device phase, state build on the full model
pb, _ = load(R + "/parts_spr0417_2", ("nine",))
for side in ("c_staged", "c_locked", "staged", "all"):
    it = [b[1] for k, b in pb.items() if len(k) == 3 and k[1] == side]
    if not it:
        continue

    def o(key, it=it):
        """Sum one field over the runs."""
        return sum(d["seconds_outside_rules"].get(key, 0.0) for d in it)

    print(
        "parts %-9s n=%d total %.3f state %.3f (upload %.3f download %.3f device %.3f host %.3f)"
        % (
            side,
            len(it),
            sum(total(d) for d in it),
            o("state"),
            o("state_upload"),
            o("state_download"),
            o("state_device"),
            o("state_host"),
        )
    )

# own runs on another node, when they exist
for root in sys.argv[1:]:
    ob, oc = load(root, ("nine",))
    print(root, "files", sorted(set(oc.values())))
    for side in sorted({k[1] for k in ob if len(k) == 3}):
        print(
            "   %-12s %.3f (n=%d)  call %.3f"
            % (
                (side,)
                + sums(ob, "nine", side)
                + (calls(ob, "nine", side)[0],)
            )
        )
