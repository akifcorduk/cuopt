# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Counts of the exact judgements that judge_failures_hold.sh wrote.

Usage: judge_table_hold.py <judged file> [...]

A line is "<profile> <seed> <base|new|pin> | class=<...> kind=<...> ...
oracle=<...> ..." (exact_judge.py of
results/stage1c/campaign/s1c_switch_table_attack/tools): every seed on
which the oracle of the campaign failed for one of the sides that ran,
judged in three positions for the model that the presolve got: base (the
engine of 2f83cdca4), new (the tree as it is, the band at the tolerance
share) and pin (the tree with implied_band_rounding, the merged engine of
15ae1c320).
class=engine is a wrong result (wrong_infeasible, lost, relaxed);
class=ok with kind=infeasible_as_doubles_only is "infeasible" for a model
that has no point as doubles and one within the tolerance (the verdict
class of milestone M5). Prints, per file and position: the seeds on which
the oracle fails, the results by class and kind; then seed by seed: wrong
in the base and right in new, wrong in new and right in the base, wrong
with the pin and right in new (what the hold keeps out of the defaults),
wrong in new and right with the pin, and the same counts for the verdict
class.
"""

import os
import sys
from collections import Counter

SIDES = ["base", "new", "pin"]


def main():
    """Print the counts."""
    total = Counter()
    for path in sys.argv[1:]:
        rows = {}
        for line in open(path):
            head, _, rest = line.partition(" | ")
            profile, seed, side = head.split()
            fields = dict(w.split("=", 1) for w in rest.split() if "=" in w)
            rows.setdefault((profile, seed), {})[side] = (
                fields.get("oracle") != "ok",
                fields.get("class"),
                fields.get("kind"),
            )
        name = os.path.basename(path).replace(".judged.txt", "")
        print(
            "== %s: %d seeds with an oracle failure on a side that ran"
            % (name, len(rows))
        )
        for side in SIDES:
            counts = Counter(
                (v[side][1], v[side][2]) for v in rows.values() if side in v
            )
            fails = sum(1 for v in rows.values() if side in v and v[side][0])
            wrong = sum(n for (cls, _), n in counts.items() if cls == "engine")
            total[(side, "seeds")] += sum(counts.values())
            total[(side, "oracle")] += fails
            total[(side, "wrong")] += wrong
            total[(side, "verdict")] += counts[
                ("ok", "infeasible_as_doubles_only")
            ]
            print(
                "  %-4s oracle fails %d; wrong by the exact judgement %d; %s"
                % (
                    side,
                    fails,
                    wrong,
                    ", ".join(
                        "%s %s %d" % (cls, kind, n)
                        for (cls, kind), n in sorted(counts.items())
                    ),
                )
            )
        only_new = sorted(
            k
            for k, v in rows.items()
            if v.get("new", (False,))[0] and not v.get("base", (False,))[0]
        )
        print(
            "  seeds on which the oracle fails in new and not in the base: %d"
            % len(only_new)
        )

        def is_wrong(v, side):
            return side in v and v[side][1] == "engine"

        def is_verdict(v, side):
            return side in v and v[side][2] == "infeasible_as_doubles_only"

        def show(keys):
            for k in sorted(keys)[:40]:
                v = rows[k]
                print(
                    "    %s %s: %s"
                    % (
                        k[0],
                        k[1],
                        "; ".join(
                            "%s %s %s%s"
                            % (
                                s,
                                v[s][1],
                                v[s][2],
                                "" if v[s][0] else " (oracle ok)",
                            )
                            for s in SIDES
                            if s in v
                        ),
                    )
                )

        for title, test in (
            ("wrong (class=engine)", is_wrong),
            ("infeasible as doubles only", is_verdict),
        ):
            pairs = (
                ("in the base and not in new", "base", "new"),
                ("in new and not in the base", "new", "base"),
                ("with the pin and not in new", "pin", "new"),
                ("in new and not with the pin", "new", "pin"),
                ("with the pin and not in the base", "pin", "base"),
            )
            for text, has, lacks in pairs:
                keys = [
                    k
                    for k, v in rows.items()
                    if test(v, has) and not test(v, lacks)
                ]
                print("  %s, %s: %d" % (title, text, len(keys)))
                total[(title, text)] += len(keys)
                if has != "base":
                    show(keys)
    print("== all %d files" % len(sys.argv[1:]))
    for side in SIDES:
        print(
            "  %-4s seeds judged %d; oracle fails %d; wrong by the exact "
            "judgement %d; infeasible as doubles only %d"
            % (
                side,
                total[(side, "seeds")],
                total[(side, "oracle")],
                total[(side, "wrong")],
                total[(side, "verdict")],
            )
        )
    for key, n in total.items():
        if key[0] not in SIDES:
            print("  %s, %s: %d" % (key[0], key[1], n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
