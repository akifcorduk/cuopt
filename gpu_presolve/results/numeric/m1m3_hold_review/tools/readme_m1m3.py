#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""readme_m1m3.py <results/numeric/m1m3 dir>: the figures that the README of the merge states
for G3 and G4, counted again from the stored tables. Every line prints what the README says,
what the files give, and OK or DIFFERS.
"""

import re
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
bad = 0


def say(what, readme, got):
    global bad
    ok = readme == got
    bad += not ok
    print(
        "%-7s %s: README %s | files %s"
        % ("OK" if ok else "DIFFERS", what, readme, got)
    )


# ---- G3, the planted main run
text = (root / "planted/main_new_against_base.txt").read_text()
sets = [
    b
    for b in re.split(r"^== ", text, flags=re.M)[1:]
    if re.search(r"^  base: exact", b, re.M)
]
right_wrong, wrong_right = {}, {}
tot = {"base": Counter(), "new": Counter()}
default = {}
for block in sets:
    name = block.split("\n", 1)[0].strip()
    for side in ("base", "new"):
        m = re.search(
            r"^  %s: exact (\d+), tol (\d+), WRONG (\d+), not judged (\d+); wrong by kind: (.*)$"
            % side,
            block,
            re.M,
        )
        kinds = dict(
            (k, int(v)) for k, v in re.findall(r"(\w+) (\d+)", m.group(5))
        )
        tot[side]["exact"] += int(m.group(1))
        tot[side]["tol"] += int(m.group(2))
        tot[side]["WRONG"] += int(m.group(3))
        tot[side]["point_off"] += kinds.get("point_off", 0)
        tot[side]["verdict_hard"] += kinds.get("verdict_hard", 0)
        if name == "default":
            default[side] = (
                int(m.group(3)),
                kinds.get("point_off", 0),
                kinds.get("verdict_hard", 0),
            )
    m = re.search(
        r"right in the base and wrong in the new run: (\d+).*wrong in the base and right "
        r"in the new run: (\d+)",
        block,
    )
    right_wrong[name] = int(m.group(1))
    wrong_right[name] = int(m.group(2))
say(
    "G3 main: right in the base, wrong in merged, all sets",
    398,
    sum(right_wrong.values()),
)
say("G3 main: of them at the default options", 41, right_wrong["default"])
say(
    "G3 main: with the singleton columns off",
    3,
    right_wrong["off_singleton_cols"],
)
others = [
    v
    for k, v in right_wrong.items()
    if k not in ("default", "off_singleton_cols")
]
say(
    "G3 main: range in the other eight sets",
    (32, 68),
    (min(others), max(others)),
)
print(
    "        per set: %s"
    % ", ".join("%s %d" % kv for kv in right_wrong.items())
)
say(
    "G3 main: wrong in the base and right now",
    467597,
    sum(wrong_right.values()),
)
say(
    "G3 main: exact base | merged",
    (6468564, 6673969),
    (tot["base"]["exact"], tot["new"]["exact"]),
)
say(
    "G3 main: tol base | merged",
    (2225657, 2487451),
    (tot["base"]["tol"], tot["new"]["tol"]),
)
say(
    "G3 main: WRONG base | merged",
    (1305758, 838559),
    (tot["base"]["WRONG"], tot["new"]["WRONG"]),
)
say(
    "G3 main: results with a point off base | merged",
    (158956, 8002),
    (tot["base"]["point_off"], tot["new"]["point_off"]),
)
say(
    "G3 main: verdict_hard base | merged",
    (741736, 426880),
    (tot["base"]["verdict_hard"], tot["new"]["verdict_hard"]),
)
say(
    "G3 main, default options: WRONG, point off, verdict_hard base",
    (133234, 16595, 73389),
    default["base"],
)
say(
    "G3 main, default options: WRONG, point off, verdict_hard merged",
    (87340, 569, 43120),
    default["new"],
)
turned = (root / "planted/main_new_turned_from_base.txt").read_text()
m = re.search(r"verdicts changed: (.*)", turned)
moves = dict(
    (k, int(v)) for k, v in re.findall(r"(\S+->\S+) (\d+)", m.group(1))
)
say(
    "G3 main (turned file): e->W + t->W",
    398,
    moves.get("e->W", 0) + moves.get("t->W", 0),
)
say(
    "G3 main (turned file): W->e + W->t",
    467597,
    moves.get("W->e", 0) + moves.get("W->t", 0),
)


def triage(path):
    """The lines of a triage file: (seed, model, set, kinds, whose, last field, whole line)."""
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("seed "):
            continue
        f = [x.strip() for x in line.split(" | ")]
        whose = f[5].rsplit(": ", 1)[1]
        rows.append(
            (f[0], f[1], f[2], whose, f[-1] if len(f) > 7 else f[2], line)
        )
    return rows


rows = triage(root / "planted/triage_main.txt")
say("G3 triage main: results judged again", 398, len(rows))
whose = Counter(r[3] for r in rows)
say(
    "G3 triage main: of M1 | of M3 | other",
    (47, 351, 0),
    (whose["M1"], whose["M3"], len(rows) - whose["M1"] - whose["M3"]),
)
k1 = Counter(r[4] for r in rows if r[3] == "M1")
k3 = Counter(r[4] for r in rows if r[3] == "M3")
say(
    "G3 triage main, M1: verdict hard, verdict soft, point hidden, point lost",
    (24, 14, 8, 1),
    (
        k1["verdict hard"],
        k1["verdict soft"],
        k1["point hidden"],
        k1["point lost"],
    ),
)
say("G3 triage main, M1: kinds beyond those four", 0, sum(k1.values()) - 47)
say(
    "G3 triage main, M3: verdict hard, verdict soft, no reading, points off",
    (217, 104, 26, 4),
    (
        k3["verdict hard"],
        k3["verdict soft"],
        k3["no_reading"],
        k3["point lost"] + k3["point hidden"],
    ),
)
print("        M3 kinds as the file has them: %s" % dict(k3))
d1 = Counter(r[3] for r in rows if r[1] == "default")
print(
    "        at the default options: of M1 %d, of M3 %d" % (d1["M1"], d1["M3"])
)
# the amounts by which the points of M1 are off
amounts = []
for r in rows:
    if r[3] == "M1" and r[4].startswith("point"):
        m = re.search(r"point off: (row|bound) (\d+) by ([0-9.e+-]+)", r[5])
        amounts.append((float(m.group(3)), r[0], r[1], r[4]))
print(
    "        points of M1 that are off (triage_main.txt), amount, model, set, kind:"
)
for a in sorted(amounts):
    print("          %.6g  %s  %s  %s" % a)

for name, expect in (
    ("knobs", {"all": 211, "M1": 155, "M3": 56, "default": 25}),
    ("s0", {"all": 7, "M1": 1, "M3": 6}),
    ("knobs41", {"all": 12, "M1": 9, "M3": 3}),
):
    rows = triage(root / ("planted/triage_%s.txt" % name))
    whose = Counter(r[3] for r in rows)
    say(
        "G3 triage %s: all | M1 | M3" % name,
        (expect["all"], expect["M1"], expect["M3"]),
        (len(rows), whose["M1"], whose["M3"]),
    )
    if "default" in expect:
        say(
            "G3 triage %s: at the default options" % name,
            expect["default"],
            sum(1 for r in rows if r[1] == "default"),
        )
    kinds = Counter((r[3], r[4]) for r in rows)
    print(
        "        kinds: %s"
        % ", ".join(
            "%s %s %d" % (k[0], k[1], v) for k, v in sorted(kinds.items())
        )
    )
    amounts = []
    for r in rows:
        if r[3] == "M1" and r[4].startswith("point"):
            m = re.search(
                r"point off: (row|bound) (\d+) by ([0-9.e+-]+)", r[5]
            )
            amounts.append(float(m.group(3)))
    if amounts:
        print(
            "        points of M1 that are off: %d, smallest %.6g, largest %.6g, above 2e-6: %d"
            % (
                len(amounts),
                min(amounts),
                max(amounts),
                sum(a > 2e-6 for a in amounts),
            )
        )

# ---- G4
table = (root / "gates/fuzz/table.txt").read_text()
blocks = re.split(r"^== ", table, flags=re.M)[1:]
fails, only_new, second, changed, m3_adds, gone, lowest = (
    {},
    {},
    0,
    0,
    {},
    {},
    (9.0, ""),
)
structure_new = 0
for block in blocks:
    name = block.split("\n", 1)[0].strip()
    for side in ("base", "m1", "m3", "new"):
        m = re.search(
            r"^  %s\s+models (\d+), oracle failures (\d+) \(listed (\d+)\), structure failures (\d+) "
            r"\(alone (\d+), missed (\d+)\), second presolves (\d+), changed (\d+)"
            % side,
            block,
            re.M,
        )
        fails.setdefault(name, {})[side] = int(m.group(2))
        if side == "new":
            second += int(m.group(7))
            changed += int(m.group(8))
            structure_new += int(m.group(4))
    m = re.search(r"only in the base (\d+), only in new (\d+)", block)
    only_new[name] = int(m.group(2))
    m = re.search(r"m3 against base \+(\d+) -(\d+)", block)
    m3_adds[name] = int(m.group(1))
    m = re.search(r"new in m3 and gone in new: (\d+)", block)
    gone[name] = int(m.group(1))
    for fam, a, b, ratio in re.findall(
        r"(\w+) (\d+) -> (\d+) \(([0-9.]+)\)", block.split("families below")[0]
    ):
        if float(ratio) < lowest[0]:
            lowest = (float(ratio), "%s %s: %s -> %s" % (name, fam, a, b))
five = ["skew", "skew_singletons", "skew_kept", "probing_wide", "skew_columns"]
say(
    "G4: oracle failures base|M1|M3|merged, --skew",
    (115, 92, 127, 101),
    tuple(fails["skew"][s] for s in ("base", "m1", "m3", "new")),
)
say(
    "G4: the same, --skew-singletons",
    (1181, 806, 1186, 810),
    tuple(fails["skew_singletons"][s] for s in ("base", "m1", "m3", "new")),
)
say(
    "G4: the same, --skew-kept",
    (77, 54, 78, 55),
    tuple(fails["skew_kept"][s] for s in ("base", "m1", "m3", "new")),
)
say(
    "G4: the same, --probing-wide",
    (50, 4, 50, 4),
    tuple(fails["probing_wide"][s] for s in ("base", "m1", "m3", "new")),
)
say(
    "G4: the same, --skew --columns",
    (201, 154, 314, 236),
    tuple(fails["skew_columns"][s] for s in ("base", "m1", "m3", "new")),
)
say(
    "G4: seeds that fail in merged and not in the base, five sets",
    (9, 4, 1, 0, 83),
    tuple(only_new[s] for s in five),
)
say("G4: their sum (the 97 of the decision)", 97, sum(only_new.values()))
say(
    "G4: seeds that M3 alone adds",
    (12, 5, 1, 0, 114),
    tuple(m3_adds[s] for s in five),
)
say(
    "G4: of them gone in merged",
    (3, 1, 0, 0, 31),
    tuple(gone[s] for s in five),
)
say(
    "G4: the 132 and the 35 of 'Interactions'",
    (132, 35),
    (sum(m3_adds.values()), sum(gone.values())),
)
say("G4: models in nine sets", 27000135, 9 * 3000015)
say("G4: second presolves of merged, changed", (5527253, 0), (second, changed))
say("G4: structure failures of merged", 0, structure_new)
say("G4: lowest findings ratio", 0.9960, lowest[0])
print("        %s" % lowest[1])
judged = (root / "gates/fuzz/judged.txt").read_text()
jb = re.split(r"^== ", judged, flags=re.M)[1:]
wrong, verdict, new_wrong, new_verdict = {}, Counter(), 0, {}
for block in jb:
    name = block.split(":", 1)[0].strip()
    for side in ("base", "m1", "m3", "new"):
        m = re.search(
            r"^  %s\s+oracle fails (\d+); wrong by the exact judgement (\d+); (.*)$"
            % side,
            block,
            re.M,
        )
        wrong.setdefault(name, {})[side] = int(m.group(2))
        v = re.search(r"ok infeasible_as_doubles_only (\d+)", m.group(3))
        verdict[side] += int(v.group(1)) if v else 0
    m = re.search(
        r"wrong \(class=engine\): in the base and not in new (\d+); in new and not in the base (\d+)",
        block,
    )
    new_wrong += int(m.group(2))
    m = re.search(
        r"infeasible as doubles only: in the base and not in new (\d+); in new and not in the base (\d+)",
        block,
    )
    new_verdict[name] = int(m.group(2))
for name, expect in (
    ("skew", (2, 0, 4, 0)),
    ("skew_singletons", (34, 5, 35, 6)),
    ("skew_kept", (11, 3, 11, 3)),
    ("skew_columns", (8, 0, 17, 0)),
    ("probing_wide", (46, 0, 46, 0)),
):
    say(
        "G4 judged: wrong base|M1|M3|merged, %s" % name,
        expect,
        tuple(wrong[name][s] for s in ("base", "m1", "m3", "new")),
    )
say("G4 judged: wrong in merged and right in the base", 1, new_wrong)
say(
    "G4 judged: verdict class in merged and not in the base, --skew and --skew --columns",
    (2, 13),
    (new_verdict["skew"], new_verdict["skew_columns"]),
)
say(
    "G4 judged: verdict class, base | merged",
    (842, 95),
    (verdict["base"], verdict["new"]),
)
lower = sum(max(0, wrong[n]["m3"] - wrong[n]["base"]) for n in wrong)
print(
    "NOTE    'wrong by the exact judgement and new against the base: M3 alone 12' (Interactions): the stored "
    "table has no line per seed for M3 alone; the totals give at least %d"
    % lower
)
print("%d figures differ" % bad)
