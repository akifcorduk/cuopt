# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Counts of the exact judgements that judge_failures_m1m3.sh wrote.

Usage: judge_table.py <judged file> [...]

A line is "<profile> <seed> <base|m1|m3|new> | class=<...> kind=<...> ...
oracle=<...> ..." (exact_judge.py of
results/stage1c/campaign/s1c_switch_table_attack/tools): every seed on
which the oracle of the campaign failed for one of the four engines,
judged for each of them for the model that the presolve got.
class=engine is a wrong result (wrong_infeasible, lost, relaxed);
class=ok with kind=infeasible_as_doubles_only is "infeasible" for a model
that has no point as doubles and one within the tolerance (the verdict
class of milestone M5). Prints, per file and position: the seeds on which
the oracle fails, the results by class and kind; then the wrong results
seed by seed: wrong in the base and right in new, wrong in new and right
in the base (with what the two branches alone give), wrong in new and in
none of the three others (only both changes together), and the same three
counts for the verdict class.
"""

import os
import sys
from collections import Counter

SIDES = ["base", "m1", "m3", "new"]


def main():
    """Print the counts."""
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
            "== %s: %d seeds with an oracle failure in a position"
            % (name, len(rows))
        )
        for side in SIDES:
            counts = Counter(
                (v[side][1], v[side][2]) for v in rows.values() if side in v
            )
            fails = sum(1 for v in rows.values() if side in v and v[side][0])
            wrong = sum(n for (cls, _), n in counts.items() if cls == "engine")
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

        def is_wrong(v, side):
            return side in v and v[side][1] == "engine"

        def is_verdict(v, side):
            return side in v and v[side][2] == "infeasible_as_doubles_only"

        for title, test in (
            ("wrong (class=engine)", is_wrong),
            ("infeasible as doubles only", is_verdict),
        ):
            gone = [
                k
                for k, v in rows.items()
                if test(v, "base") and not test(v, "new")
            ]
            new = [
                k
                for k, v in rows.items()
                if test(v, "new") and not test(v, "base")
            ]
            together = [
                k
                for k in new
                if not test(rows[k], "m1") and not test(rows[k], "m3")
            ]
            print(
                "  %s: in the base and not in new %d; in new and not in the "
                "base %d (of them in m1 alone %d, in m3 alone %d, in neither "
                "branch alone %d)"
                % (
                    title,
                    len(gone),
                    len(new),
                    sum(1 for k in new if test(rows[k], "m1")),
                    sum(1 for k in new if test(rows[k], "m3")),
                    len(together),
                )
            )
            for k in sorted(new)[:40]:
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
