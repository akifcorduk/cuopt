#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""g4_table.py <fuzz dir>: gate G4 on the seeds of the check, from the part files of vfuzz.py.

Per flag set: oracle failures of the base and of the hold tip, the seeds (profile, seed) that
fail on the hold tip and not in the base, structure failures, second presolves and those that
changed, band_refused, the lowest ratio of the findings of a family hold / base; the same for
the assertion build of the hold tip against the base on the seeds that both ran; then the
part files of the hold tip with --pin implied_band_rounding against those of the merged
engine, and of the hold tip as it is against M1 alone, raw and with the marks of the pin taken
out. All sums are computed here.
"""

import json
import os
import sys

root = sys.argv[1]
SETS = [
    "plain",
    "columns",
    "singletons",
    "probing_switches",
    "skew",
    "skew_singletons",
    "skew_kept",
    "probing_wide",
    "skew_columns",
    "skew_columns_singletons",
    "skew_kept_columns",
]


def parts(tag):
    d = os.path.join(root, tag)
    return [
        os.path.join(d, n)
        for n in sorted(os.listdir(d))
        if n.startswith("part.")
    ]


def read(tag):
    s = {
        "models": 0,
        "failures": 0,
        "sfail": 0,
        "second": 0,
        "changed": 0,
        "band": 0,
        "findings": {},
        "list": {},
        "finished": 0,
        "sides": 0,
        "accepted": 0,
        "assert": 0,
    }
    for p in parts(tag):
        for line in open(p, errors="replace"):
            w = line.split()
            if not w:
                continue
            if w[0] == "models" and len(w) > 12 and w[2] == "mutated":
                s["models"] += int(w[1])
                s["failures"] += int(w[7])
                at = w.index("findings") + 1
                for k in range(at, len(w) - 1, 2):
                    s["findings"][w[k]] = s["findings"].get(w[k], 0) + int(
                        w[k + 1]
                    )
            elif w[0] == "structure" and w[1] == "carried":
                s["finished"] += 1
                s["sfail"] += int(w[4])
            elif w[0] == "crush" and w[1] == "results":
                s["second"] += int(w[w.index("second") + 1])
                s["changed"] += int(w[w.index("changed") + 1])
            elif w[0] == "guards":
                s["band"] += int(w[2])
            elif w[0] == "sides" and w[1] == "results":
                s["sides"] += int(w[6])
            elif w[0] == "accepted" and w[1] == "models":
                s["accepted"] += int(w[4]) + int(w[8])
            elif w[0] == "LIST":
                s["list"][(w[1], int(w[2]))] = line.partition(": ")[2].strip()
            if "Assertion" in line or "assertion" in line:
                s["assert"] += 1
    run = json.load(open(os.path.join(root, tag, "run.json")))
    s["first"], s["count"], s["procs"], s["exit"] = (
        run["first"],
        run["count"],
        run["procs"],
        run["exit"],
    )
    return s


def ranges(s):
    part = s["count"] // s["procs"]
    return [
        (s["first"] + k * part, s["first"] + (k + 1) * part)
        for k in range(s["procs"])
    ]


tot = {
    "models": 0,
    "base": 0,
    "hold": 0,
    "new": 0,
    "sfail": 0,
    "second": 0,
    "changed": 0,
    "band": 0,
}
print("== release build: the base | the hold tip as it is")
all_new = []
for name in SETS:
    b, h = read("base_" + name), read("hold_" + name)
    new = sorted(set(h["list"]) - set(b["list"]))
    gone = sorted(set(b["list"]) - set(h["list"]))
    low = min(
        (
            (
                h["findings"][f] / b["findings"][f],
                f,
                b["findings"][f],
                h["findings"][f],
            )
            for f in b["findings"]
            if b["findings"][f] > 0
        ),
        default=None,
    )
    print(
        "%-24s models %d | %d, first seed %d; oracle failures %d | %d (listed %d | %d); fail on the hold "
        "tip and not in the base %d; in the base and not on the hold tip %d; structure failures %d | %d; "
        "second presolves of the hold tip %d, changed %d; side points failed %d | %d; accepted failed "
        "%d | %d; band_refused %d; parts finished %d | %d; lowest findings ratio %.4f (%s %d -> %d)"
        % (
            name,
            b["models"],
            h["models"],
            h["first"],
            b["failures"],
            h["failures"],
            len(b["list"]),
            len(h["list"]),
            len(new),
            len(gone),
            b["sfail"],
            h["sfail"],
            h["second"],
            h["changed"],
            b["sides"],
            h["sides"],
            b["accepted"],
            h["accepted"],
            h["band"],
            b["finished"],
            h["finished"],
            low[0],
            low[1],
            low[2],
            low[3],
        )
    )
    for k in new:
        print("    NEW %s %d: %s" % (k[0], k[1], h["list"][k]))
        all_new.append((name, k))
    tot["models"] += h["models"]
    tot["base"] += b["failures"]
    tot["hold"] += h["failures"]
    tot["new"] += len(new)
    tot["sfail"] += h["sfail"]
    tot["second"] += h["second"]
    tot["changed"] += h["changed"]
    tot["band"] += h["band"]
print(
    "sum over %d sets: models %d, oracle failures base %d | hold %d, seeds that fail on the hold tip and "
    "not in the base %d, structure failures of the hold tip %d, second presolves %d, changed %d, "
    "band_refused %d"
    % (
        len(SETS),
        tot["models"],
        tot["base"],
        tot["hold"],
        tot["new"],
        tot["sfail"],
        tot["second"],
        tot["changed"],
        tot["band"],
    )
)

print(
    "== assertion build of the hold tip against the release build of the base on the same seeds"
)
atot = {
    "models": 0,
    "fail": 0,
    "new": 0,
    "sfail": 0,
    "second": 0,
    "changed": 0,
    "assert": 0,
}
for name in SETS:
    if not os.path.isdir(os.path.join(root, "holdassert_" + name)):
        continue
    a, b, h = (
        read("holdassert_" + name),
        read("base_" + name),
        read("hold_" + name),
    )
    rs = ranges(a)

    def inside(k, rs=rs):
        return any(lo <= k[1] < hi for lo, hi in rs)

    base_in = {k for k in b["list"] if inside(k)}
    hold_in = {k for k in h["list"] if inside(k)}
    new = sorted(set(a["list"]) - base_in)
    print(
        "%-24s models %d; oracle failures %d (the base on these seeds %d, the release build of the hold "
        "tip %d, the same seeds as the release build: %s); fail here and not in the base %d; structure "
        "failures %d; second presolves %d, changed %d; lines with an assertion %d; exit %s"
        % (
            name,
            a["models"],
            a["failures"],
            len(base_in),
            len(hold_in),
            set(a["list"]) == hold_in,
            len(new),
            a["sfail"],
            a["second"],
            a["changed"],
            a["assert"],
            a["exit"],
        )
    )
    atot["models"] += a["models"]
    atot["fail"] += a["failures"]
    atot["new"] += len(new)
    atot["sfail"] += a["sfail"]
    atot["second"] += a["second"]
    atot["changed"] += a["changed"]
    atot["assert"] += a["assert"]
print(
    "sum: models %d, oracle failures %d, fail and not in the base %d, structure failures %d, second "
    "presolves %d, changed %d, lines with an assertion %d"
    % (
        atot["models"],
        atot["fail"],
        atot["new"],
        atot["sfail"],
        atot["second"],
        atot["changed"],
        atot["assert"],
    )
)

print("== part files, byte for byte")
MARK = " switches implied_band_rounding"


def compare(a, b, strip):
    pa, pb = parts(a), parts(b)
    equal_raw, equal_stripped, marks, lines = 0, 0, 0, 0
    for x, y in zip(pa, pb):
        ta, tb = (
            open(x, errors="replace").read(),
            open(y, errors="replace").read(),
        )
        equal_raw += ta == tb
        if strip:
            marks += tb.count(MARK)
            sw = [
                ln
                for ln in tb.splitlines()
                if ln.startswith("switches models")
            ]
            lines += len(sw)
            tb2 = "\n".join(
                ln
                for ln in tb.replace(MARK, "").splitlines()
                if not ln.startswith("switches models")
            )
            equal_stripped += ta.rstrip("\n") == tb2.rstrip("\n")
    return len(pa), len(pb), equal_raw, equal_stripped, marks, lines


for name in ("skew_columns", "skew_singletons"):
    if not os.path.isdir(os.path.join(root, "holdpin_" + name)):
        continue
    n, m, raw, stripped, marks, lines = compare(
        "merged_" + name, "holdpin_" + name, True
    )
    mg, hp = read("merged_" + name), read("holdpin_" + name)
    print(
        "%s, the hold tip with --pin implied_band_rounding against the merged engine: %d | %d part files, "
        "equal as written %d, equal with the marks of the pin taken out %d (%d marks '%s', %d lines "
        "'switches models'); oracle failures %d | %d, the same seeds: %s; band_refused %d | %d"
        % (
            name,
            n,
            m,
            raw,
            stripped,
            marks,
            MARK.strip(),
            lines,
            mg["failures"],
            hp["failures"],
            set(mg["list"]) == set(hp["list"]),
            mg["band"],
            hp["band"],
        )
    )
    n, m, raw, _, _, _ = compare("m1_" + name, "hold_" + name, False)
    m1, h = read("m1_" + name), read("hold_" + name)
    differing = []
    for x, y in zip(parts("m1_" + name), parts("hold_" + name)):
        for la, lb in zip(
            open(x, errors="replace").read().splitlines(),
            open(y, errors="replace").read().splitlines(),
        ):
            if la != lb:
                differing.append((la.split()[0], lb.split()[0]))
    print(
        "%s, the hold tip as it is against M1 alone: %d | %d part files, equal as written %d; oracle "
        "failures %d | %d, the same seeds: %s; first words of the lines that differ: %s"
        % (
            name,
            n,
            m,
            raw,
            m1["failures"],
            h["failures"],
            set(m1["list"]) == set(h["list"]),
            sorted(set(differing)),
        )
    )
    new_pin = sorted(set(hp["list"]) - set(read("base_" + name)["list"]))
    print(
        "%s, seeds that fail with the pin and not in the base: %d; that fail with the pin and not on the "
        "hold tip as it is: %d"
        % (name, len(new_pin), len(set(hp["list"]) - set(h["list"])))
    )
with open(os.path.join(root, "new_seeds.json"), "w") as f:
    json.dump([[n, k[0], k[1]] for n, k in all_new], f)
