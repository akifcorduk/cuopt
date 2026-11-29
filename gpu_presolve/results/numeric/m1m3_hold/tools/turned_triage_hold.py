# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The planted results that are right in the base and wrong on the tree of the hold.

Usage: turned_triage_hold.py <tree (gpu_presolve dir)> <base gprs_numeric>
                             <gprs_numeric of the tree> <base dir> <new dir>
                             <out dir> [--knobs K] [--sets a,b]
                             [--stored <triage file of the merge>]

results/numeric/m1m3/tools/turned_triage.py for the tree whose default of
implied_band is held at the tolerance share: the two directories are
those of tools/numeric/campaign.py run on the same seeds by the base and
by the tree. For every result that the judge calls exact or tol in the
base run and WRONG in the new run, the model is written to <out dir> and
judged again in its option set by the base, by the tree, by the tree with
each of the three switches of M1 alone in today's position ("right again
with"), with all three there (today's position, which is the base), and
with --implied-band rounding (the merged engine of 15ae1c320).
The kinds are those of the merge. For a point off, the experiment of the
review of M1: the row that the point misses most is taken out; "point
hidden" when the base still reports "infeasible" for what is left and
that is wrong (its verdict did not come from that row), "point lost" when
the base is right on what is left. A wrong "infeasible" is "verdict hard"
when the model has a point with every row within 1e-6, else "verdict
soft".
Prints one line per result and the counts by set and kind. With --stored,
the results are compared with the lines of that file whose result is
wrong on M1 alone ("M1 alone WRONG"): the triage of the merge, read.
"""

import os
import subprocess
import sys
from collections import Counter

M1 = "--singleton-rounding column --column-crossing column-tolerance --rest-error with-own-term"
SWITCHES = [
    ("singleton_rounding", "--singleton-rounding column"),
    ("column_crossing", "--column-crossing column-tolerance"),
    ("rest_error", "--rest-error with-own-term"),
]
ROUNDING = "--implied-band rounding"


def main():
    """Print the triage and return the exit code."""
    args = sys.argv[1:]
    knobs, only, stored = None, None, None
    for flag in ("--knobs", "--sets", "--stored"):
        if flag in args:
            k = args.index(flag)
            value = args[k + 1]
            del args[k : k + 2]
            if flag == "--knobs":
                knobs = value
            elif flag == "--sets":
                only = set(value.split(","))
            else:
                stored = value
    tree, base_driver, new_driver, base, new, out = args
    sys.path.insert(0, os.path.join(tree, "tools", "numeric"))
    sys.path.insert(0, os.path.join(tree, "results", "numeric", "m1", "tools"))
    import catalogue as C  # noqa: E402
    import judge as J  # noqa: E402
    import planted_compare as pc  # noqa: E402

    os.makedirs(out, exist_ok=True)
    seeds = [s for s in pc.seeds_of(new) if s in set(pc.seeds_of(base))]
    found = []
    for seed in seeds:
        vb, vn = pc.verdicts(base, seed), pc.verdicts(new, seed)
        wn = pc.wrong(new, seed)
        sets = pc.SETS
        if vb and len(vb[0]) == 1:
            sets = ["default"]
        for index, (a, b) in enumerate(zip(vb, vn)):
            for k, (x, y) in enumerate(zip(a, b)):
                if x in "et" and y == "W":
                    if only and sets[k] not in only:
                        continue
                    row = wn.get((index, sets[k]), {})
                    found.append((seed, index, sets[k], row.get("kinds", "?")))
    print(
        "%d results right in the base and wrong in the new run, of %d seeds"
        % (len(found), len(seeds))
    )
    tool = os.path.join(tree, "tools", "numeric", "campaign.py")

    def judged(driver, path, name, flags=""):
        entry = C.load_file(path)
        report, _ = J.judge_entries(
            driver, [entry], name, flags=tuple(flags.split())
        )
        for r in report[0]["results"]:
            if r["set"] == name:
                return report[0], r
        return report[0], None

    tally = Counter()
    for seed, index, name, kinds in found:
        path = os.path.join(out, "m_%d_%d.txt" % (seed, index))
        if not os.path.exists(path):
            cmd = [sys.executable, tool, "show", str(seed), str(index)]
            if knobs:
                cmd += ["--knobs", knobs]
            text = subprocess.run(cmd, capture_output=True, text=True).stdout
            with open(path, "w") as f:
                f.write(text)
        item, rb = judged(base_driver, path, name)
        _, rn = judged(new_driver, path, name)
        turned = []
        for label, flags in SWITCHES:
            _, r = judged(new_driver, path, name, flags)
            if r and r["verdict"] != "WRONG":
                turned.append(label)
        _, r_today = judged(new_driver, path, name, M1)
        _, r_pin = judged(new_driver, path, name, ROUNDING)
        line = (
            "seed %d model %d | %s | %s | base %s %s | new %s %s | today's "
            "position %s, with the band of rounding %s | right again with: %s"
            % (
                seed,
                index,
                name,
                kinds,
                rb["status"],
                rb["verdict"],
                rn["status"],
                rn["verdict"],
                r_today["verdict"],
                r_pin["verdict"],
                ", ".join(turned) or "none alone",
            )
        )
        kind = "other"
        if "worst_row_violation" in rn and rn["worst_row_violation"][0] > 1e-6:
            worst = rn["worst_row_violation"]
            row = worst[2]
            lines = open(path).read().splitlines()
            kept, r_index = [], -1
            for text in lines:
                w = text.split()
                if w and w[0] == "R":
                    r_index += 1
                    if r_index == row:
                        continue
                if w and w[0] == "M":
                    w[3] = str(int(w[3]) - 1)
                    text = " ".join(w)
                kept.append(text)
            less = os.path.join(
                out, "m_%d_%d_without_row_%d.txt" % (seed, index, row)
            )
            with open(less, "w") as f:
                f.write("\n".join(kept) + "\n")
            item2, rb2 = judged(base_driver, less, name)
            _, rn2 = judged(new_driver, less, name)
            if rb2["status"] == "infeasible" and rb2["verdict"] == "WRONG":
                kind = "point hidden"
            elif rb2["verdict"] != "WRONG":
                kind = "point lost"
            else:
                kind = "point, base wrong otherwise"
            line += (
                " | point off: row %d by %.6g | without that row (exact %s, "
                "relaxed %s): base %s %s, new %s %s | %s"
                % (
                    row,
                    worst[0],
                    item2["exact"],
                    item2["relaxed_1e-6"],
                    rb2["status"],
                    rb2["verdict"],
                    rn2["status"],
                    rn2["verdict"],
                    kind,
                )
            )
        elif rn["status"] in ("infeasible", "unbounded_or_infeasible"):
            kind = "verdict " + ("hard" if "verdict_hard" in kinds else "soft")
            line += " | exact %s, relaxed %s | %s" % (
                item["exact"],
                item["relaxed_1e-6"],
                kind,
            )
        else:
            kind = kinds
        tally[(name, kind)] += 1
        tally[("all sets", kind)] += 1
        tally[("all sets", "all kinds")] += 1
        tally[(name, "all kinds")] += 1
        tally[("today's position", r_today["verdict"])] += 1
        tally[("with the band of rounding", r_pin["verdict"])] += 1
        print(line)
    print("by set and kind:")
    for (name, kind), n in sorted(tally.items()):
        print("  %s | %s: %d" % (name, kind, n))
    if stored:
        theirs = set()
        for text in open(stored):
            if text.startswith("seed ") and "| M1 alone WRONG" in text:
                w = text.split(" | ")
                head = w[0].split()
                theirs.add((int(head[1]), int(head[3]), w[1]))
        mine = {(seed, index, name) for seed, index, name, _ in found}
        print(
            "against the stored triage %s (read): %d results wrong on M1 "
            "alone there, %d here; in both %d, only here %d, only there %d"
            % (
                os.path.relpath(stored, tree),
                len(theirs),
                len(mine),
                len(mine & theirs),
                len(mine - theirs),
                len(theirs - mine),
            )
        )
        for key in sorted(mine - theirs):
            print("  only here: seed %d model %d | %s" % key)
        for key in sorted(theirs - mine):
            print("  only there: seed %d model %d | %s" % key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
