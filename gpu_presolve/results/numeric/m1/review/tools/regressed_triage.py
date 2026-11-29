# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triage of the planted results that are right in the base and wrong now.

Usage: regressed_triage.py <tree (gpu_presolve dir)> <base gprs_numeric>
                           <new gprs_numeric> <base dir> <new dir> <out dir>
                           [--knobs K] [--limit N]

The two directories are those of tools/numeric/campaign.py run on the same
seeds. For every result that the judge calls exact or tol in the base run
and WRONG in the new run, the model is written to <out dir> and judged
again in its option set by both engines, and by the new engine with each
switch of milestone M1 alone in today's position. Then one experiment per
kind of result:

  a point off (the base is right, mostly with "infeasible")
      The row that the new engine's point misses most is taken out of the
      model. When the base still reports "infeasible" for what is left,
      and the judge calls that wrong, the base's verdict on the full model
      did not come from that row: the base was right for another reason
      than the row that makes the model infeasible ("hidden"). When the
      base is right on what is left, its verdict came from that row, and
      the new engine lost it ("lost").
  a verdict (the new engine says "infeasible")
      Whether the model has a point with every row within 1e-6 and every
      bound exact (hard) or only with the bounds relaxed as well (soft),
      as the kinds of campaign.py say.

Prints one line per result.
"""

import os
import subprocess
import sys


def main():
    """Print the triage and return the exit code."""
    args = sys.argv[1:]
    knobs, limit = None, 10**9
    if "--knobs" in args:
        k = args.index("--knobs")
        knobs = args[k + 1]
        del args[k : k + 2]
    if "--limit" in args:
        k = args.index("--limit")
        limit = int(args[k + 1])
        del args[k : k + 2]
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
                    row = wn.get((index, sets[k]), {})
                    found.append((seed, index, sets[k], row.get("kinds", "?")))
    print(
        "%d results right in the base and wrong in the new run, of %d seeds"
        % (len(found), len(seeds))
    )
    tool = os.path.join(tree, "tools", "numeric", "campaign.py")
    switches = [
        ("singleton_rounding", "--singleton-rounding column"),
        ("column_crossing", "--column-crossing column-tolerance"),
        ("rest_error", "--rest-error with-own-term"),
    ]

    def judged(driver, path, name, flags=()):
        entry = C.load_file(path)
        report, _ = J.judge_entries(driver, [entry], name, flags=flags)
        for r in report[0]["results"]:
            if r["set"] == name:
                return report[0], r
        return report[0], None

    tally = {}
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
        for label, flags in switches:
            _, r = judged(new_driver, path, name, tuple(flags.split()))
            if r and r["verdict"] != "WRONG":
                turned.append(label)
        line = (
            "seed %d model %d | %s | %s | base %s %s | new %s %s | right again with: %s"
            % (
                seed,
                index,
                name,
                kinds,
                rb["status"],
                rb["verdict"],
                rn["status"],
                rn["verdict"],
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
                kind = "hidden"
            elif rb2["verdict"] != "WRONG":
                kind = "lost"
            else:
                kind = "base wrong otherwise"
            line += (
                " | point off: row %d by %.6g | without that row (exact %s, relaxed %s): base %s %s,"
                " new %s %s | %s"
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
        tally[kind] = tally.get(kind, 0) + 1
        print(line)
    print(
        "by kind: " + ", ".join("%s %d" % kv for kv in sorted(tally.items()))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
