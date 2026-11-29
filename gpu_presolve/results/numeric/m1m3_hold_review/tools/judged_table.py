#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""judged_table.py <judged dir> <set>...: the exact judgements of vjudge.py, counted.

Per set and position: oracle failures, results by class and kind. Then, seed by seed, base
against hold (and against pin where it was judged): wrong in one and not in the other, and what
a wrong result of the base is on the hold tip (the moves of kind), with the seeds whose result
is "lost" on the hold tip.
"""

import os
import sys
from collections import Counter

root = sys.argv[1]
total = Counter()
moves_all = Counter()
for name in sys.argv[2:]:
    rows = {}
    for line in open(os.path.join(root, name + ".judged.txt")):
        head, _, rest = line.partition(" | ")
        profile, seed, pos = head.split()
        fields = dict(w.split("=", 1) for w in rest.split() if "=" in w)
        rows.setdefault((profile, seed), {})[pos] = (
            fields.get("oracle") != "ok",
            fields.get("class"),
            fields.get("kind"),
            fields.get("model"),
            fields.get("reduced"),
        )
    positions = [
        p
        for p in ("base", "hold", "pin")
        if any(p in v for v in rows.values())
    ]
    print(
        "== %s: %d seeds with an oracle failure in a run" % (name, len(rows))
    )
    total["seeds judged"] += len(rows)
    total["judgements"] += sum(len(v) for v in rows.values())
    for pos in positions:
        counts = Counter((v[pos][1], v[pos][2]) for v in rows.values())
        fails = sum(1 for v in rows.values() if v[pos][0])
        wrong = sum(n for (cls, _), n in counts.items() if cls == "engine")
        total[pos + " oracle"] += fails
        total[pos + " wrong"] += wrong
        total[pos + " lost"] += counts[("engine", "lost")]
        total[pos + " verdict class"] += counts[
            ("ok", "infeasible_as_doubles_only")
        ]
        total[pos + " unclassified"] += sum(
            n for (cls, _), n in counts.items() if cls == "unclassified"
        )
        print(
            "  %-5s oracle fails %d; wrong by the exact judgement %d; %s"
            % (
                pos,
                fails,
                wrong,
                ", ".join(
                    "%s %s %d" % (c, k, n)
                    for (c, k), n in sorted(counts.items())
                ),
            )
        )
    for other in positions[1:]:
        new_fail = [
            k for k, v in rows.items() if v[other][0] and not v["base"][0]
        ]
        new_wrong = [
            k
            for k, v in rows.items()
            if v[other][1] == "engine" and v["base"][1] != "engine"
        ]
        new_verdict = [
            k
            for k, v in rows.items()
            if v[other][2] == "infeasible_as_doubles_only"
            and v["base"][2] != "infeasible_as_doubles_only"
        ]
        total[other + " fails and not base"] += len(new_fail)
        total[other + " wrong and not base"] += len(new_wrong)
        total[other + " verdict class and not base"] += len(new_verdict)
        moves = Counter(
            (
                v["base"][1] + " " + v["base"][2],
                v[other][1] + " " + v[other][2],
            )
            for v in rows.values()
            if v["base"][1] == "engine" or v[other][1] == "engine"
        )
        print(
            "  %s: oracle fails and not in the base %d; wrong and not wrong in the base %d; verdict class "
            "and not in the base %d"
            % (other, len(new_fail), len(new_wrong), len(new_verdict))
        )
        print(
            "    a wrong result of the base or of %s, base -> %s: %s"
            % (
                other,
                other,
                "; ".join(
                    "%s -> %s: %d" % (a, b, n)
                    for (a, b), n in sorted(moves.items())
                ),
            )
        )
        for (a, b), n in moves.items():
            moves_all[(other, a, b)] += n
        for k, v in sorted(rows.items()):
            if v[other][2] == "lost":
                print(
                    "    lost on %s: %s %s: model %s, reduced %s; base %s %s (oracle %s)"
                    % (
                        other,
                        k[0],
                        k[1],
                        v[other][3],
                        v[other][4],
                        v["base"][1],
                        v["base"][2],
                        "fails" if v["base"][0] else "ok",
                    )
                )
print(
    "== sums over %d sets: %s"
    % (
        len(sys.argv) - 2,
        ", ".join("%s %d" % kv for kv in sorted(total.items())),
    )
)
for (other, a, b), n in sorted(moves_all.items()):
    print("   base %s -> %s %s: %d" % (a, other, b, n))
