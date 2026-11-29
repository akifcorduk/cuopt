# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whose are the planted results that are right in the base and wrong now?

Usage: turned_triage.py <tree (gpu_presolve dir)> <base gprs_numeric>
                        <merged gprs_numeric> <base dir> <new dir> <out dir>
                        [--knobs K] [--limit N] [--sets a,b]

results/numeric/m1/review/tools/regressed_triage.py with the switch of M3
added and the question of the merge: the two directories are those of
tools/numeric/campaign.py run on the same seeds by the base and by the
merged engine. For every result that the judge calls exact or tol in the
base run and WRONG in the new run, the model is written to <out dir> and
judged again in its option set by the base, by the merged engine, and by
the merged engine with
  each of the four switches alone in today's position,
  implied_band alone in today's position (the engine of M1 alone),
  the three switches of M1 in today's position (the engine of M3 alone).
"whose" says which milestone alone has the wrong result: M1, M3, each
(both alone), or together (neither alone: only both changes together).
For a point off, the experiment of the review of M1: the row that the
point misses most is taken out; "hidden" when the base still reports
"infeasible" for what is left and that is wrong (its verdict did not come
from that row), "lost" when the base is right on what is left.
Prints one line per result and the counts by set, whose and kind.
--sets limits the option sets; --limit the number of results.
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
    ("implied_band", "--implied-band tolerance-share"),
]


def main():
    """Print the triage and return the exit code."""
    args = sys.argv[1:]
    knobs, limit, only = None, 10**9, None
    for flag in ("--knobs", "--limit", "--sets"):
        if flag in args:
            k = args.index(flag)
            value = args[k + 1]
            del args[k : k + 2]
            if flag == "--knobs":
                knobs = value
            elif flag == "--limit":
                limit = int(value)
            else:
                only = set(value.split(","))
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
    for seed, index, name, kinds in found[:limit]:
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
        _, r1 = judged(new_driver, path, name, SWITCHES[3][1])
        _, r3 = judged(new_driver, path, name, M1)
        wrong1 = r1 is not None and r1["verdict"] == "WRONG"
        wrong3 = r3 is not None and r3["verdict"] == "WRONG"
        whose = (
            "each"
            if wrong1 and wrong3
            else "M1"
            if wrong1
            else "M3"
            if wrong3
            else "together"
        )
        line = (
            "seed %d model %d | %s | %s | base %s %s | new %s %s | M1 alone "
            "%s, M3 alone %s: %s | right again with: %s"
            % (
                seed,
                index,
                name,
                kinds,
                rb["status"],
                rb["verdict"],
                rn["status"],
                rn["verdict"],
                r1["verdict"],
                r3["verdict"],
                whose,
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
        tally[(name, whose, kind)] += 1
        tally[("all sets", whose, kind)] += 1
        tally[("all sets", whose, "all kinds")] += 1
        print(line)
    print("by set, whose and kind:")
    for (name, whose, kind), n in sorted(tally.items()):
        print("  %s | %s | %s: %d" % (name, whose, kind, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
