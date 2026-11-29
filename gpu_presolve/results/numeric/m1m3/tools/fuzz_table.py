# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the runs of fuzz_m1m3.sh: gate G4 of the merge of M1 and M3.

Usage: fuzz_table.py <out dir of fuzz_m1m3.sh> [--list <n>]

Per flag set, for every engine that ran (base, m1, m3, new) on the same
seeds: models, oracle failures, structure failures, second presolves of a
fixed point and those that changed. Then the oracle failures seed by seed
(the LIST lines of gprs_fuzz): new against base (only in the base, only
in new: the gate asks for none), and where the two branches ran alone,
the seeds that fail in new and in neither of base, m1 and m3 (only both
changes together), those that fail in a branch alone and not in new, and
new against each branch. Then the findings of every family and of the
singleton-column reductions with the ratio new over base, the same counts
for all four engines with what the two changes do together less what
each does alone, and the counters of the numerical repair of new.
The exit code is 1 when new has an oracle failure that the base does not
have, a structure failure or a changed second presolve.
"""

import glob
import os
import re
import sys
from collections import Counter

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
]
SIDES = ["base", "m1", "m3", "new"]


def kind(message):
    """Return a failure message without its numbers."""
    return re.sub(r"-?\d[\d.e+-]*", "#", message)[:110]


def read(path):
    """Return the totals and the listed failures of one run."""
    out = {
        "fail": {},
        "findings": Counter(),
        "columns": Counter(),
        "numeric": Counter(),
        "numeric_results": Counter(),
    }
    totals = Counter()
    for part in sorted(glob.glob(os.path.join(path, "part.*.txt"))):
        with open(part) as f:
            for line in f:
                w = line.split()
                if not w:
                    continue
                if w[0] == "LIST":
                    key, _, message = line[5:].partition(": ")
                    words = key.split()
                    out["fail"][(words[0], words[1])] = message.strip()
                elif w[0] == "models":
                    totals["models"] += int(w[1])
                    totals["oracle"] += int(w[7])
                    for i in range(14, len(w) - 1, 2):
                        out["findings"][w[i]] += int(w[i + 1])
                elif w[0] == "structure":
                    totals["structure"] += int(w[4])
                    totals["structure_alone"] += int(w[6])
                    totals["structure_missed"] += int(w[8]) + int(w[10])
                elif w[0] == "crush":
                    totals["second"] += int(w[12])
                    totals["changed"] += int(w[14])
                elif w[0] == "columns":
                    for i in (1, 4, 7, 10):
                        out["columns"][w[i]] += int(w[i + 2])
                elif w[0] == "numeric":
                    for i in range(1, len(w) - 2, 3):
                        out["numeric_results"][w[i]] += int(w[i + 1])
                        out["numeric"][w[i]] += int(w[i + 2])
                elif w[0] == "guards":
                    out["numeric"][w[1]] += int(w[2])
                    out["numeric_results"][w[1]] += int(w[4])
    out["totals"] = totals
    return out


def ratios(a, b):
    """Return the counts of a and b with the ratio b over a, as text."""
    parts = []
    for name, n in a.items():
        m = b[name]
        parts.append(
            "%s %d -> %d%s" % (name, n, m, " (%.4f)" % (m / n) if n else "")
        )
    return ", ".join(parts)


def main():
    """Print the comparison and return the exit code."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = 0
    if "--list" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--list") + 1])
        args.remove(str(limit))
    out = args[0]
    bad = 0
    for name in SETS:
        runs = {}
        for side in SIDES:
            path = os.path.join(out, "%s_%s" % (side, name))
            if os.path.isdir(path):
                runs[side] = read(path)
        if "base" not in runs or "new" not in runs:
            continue
        print("== %s" % name)
        for side, r in runs.items():
            t = r["totals"]
            print(
                "  %-4s models %d, oracle failures %d (listed %d), structure "
                "failures %d (alone %d, missed %d), second presolves %d, "
                "changed %d"
                % (
                    side,
                    t["models"],
                    t["oracle"],
                    len(r["fail"]),
                    t["structure"],
                    t["structure_alone"],
                    t["structure_missed"],
                    t["second"],
                    t["changed"],
                )
            )
        fail = {side: set(r["fail"]) for side, r in runs.items()}
        only_base = fail["base"] - fail["new"]
        only_new = fail["new"] - fail["base"]
        print(
            "  seed by seed, new against base: in both %d, only in the base "
            "%d, only in new %d"
            % (len(fail["base"] & fail["new"]), len(only_base), len(only_new))
        )
        for title, keys, table in (
            ("only in new", only_new, runs["new"]["fail"]),
            ("only in the base", only_base, runs["base"]["fail"]),
        ):
            kinds = Counter(kind(table[k]) for k in keys)
            for text, n in kinds.most_common(6):
                print("    %s, %d: %s" % (title, n, text))
        for k in sorted(only_new)[:limit]:
            print(
                "    new: %s %s: %s"
                % (k[0], k[1], runs["new"]["fail"][k][:160])
            )
        if "m1" in runs and "m3" in runs:
            alone = fail["base"] | fail["m1"] | fail["m3"]
            together = fail["new"] - alone
            print(
                "  with the two branches alone: m1 against base +%d -%d, m3 "
                "against base +%d -%d; new against m1 +%d -%d, new against "
                "m3 +%d -%d"
                % (
                    len(fail["m1"] - fail["base"]),
                    len(fail["base"] - fail["m1"]),
                    len(fail["m3"] - fail["base"]),
                    len(fail["base"] - fail["m3"]),
                    len(fail["new"] - fail["m1"]),
                    len(fail["m1"] - fail["new"]),
                    len(fail["new"] - fail["m3"]),
                    len(fail["m3"] - fail["new"]),
                )
            )
            print(
                "  fail in new and in none of base, m1, m3 (only both "
                "together): %d; new in m3, not in base, and still in new: "
                "%d; new in m3 and gone in new: %d; new in m1 and not in "
                "base: %d"
                % (
                    len(together),
                    len((fail["m3"] - fail["base"]) & fail["new"]),
                    len((fail["m3"] - fail["base"]) - fail["new"]),
                    len(fail["m1"] - fail["base"]),
                )
            )
            for k in sorted(together)[: max(limit, 10)]:
                print(
                    "    only together: %s %s: %s"
                    % (k[0], k[1], runs["new"]["fail"][k][:160])
                )
        print(
            "  findings: "
            + ratios(runs["base"]["findings"], runs["new"]["findings"])
        )
        low = [
            family
            for family, n in runs["base"]["findings"].items()
            if n and runs["new"]["findings"][family] < 0.99 * n
        ]
        print(
            "  families below 99%% of the base: %s"
            % (", ".join(low) or "none")
        )
        print(
            "  singleton columns: "
            + ratios(runs["base"]["columns"], runs["new"]["columns"])
        )
        if "m1" in runs and "m3" in runs:
            # What the two changes do to a count together, less what each
            # does alone: 0 when they add up.
            parts = []
            for table in ("findings", "columns"):
                for family, n in runs["base"][table].items():
                    a, c, d = (
                        runs[side][table][family]
                        for side in ("m1", "m3", "new")
                    )
                    if a != n or c != n or d != n:
                        parts.append(
                            "%s %d | %d | %d | %d (%+d)"
                            % (family, n, a, c, d, d - a - c + n)
                        )
            print(
                "  counts base | m1 | m3 | new (new less both changes alone): "
                + ("; ".join(parts) or "all equal")
            )
        new = runs["new"]
        if new["numeric"]:
            print(
                "  counters of new, sum (results): "
                + ", ".join(
                    "%s %d (%d)" % (k, v, new["numeric_results"][k])
                    for k, v in new["numeric"].items()
                )
            )
        t = new["totals"]
        bad += len(only_new) + t["structure"] + t["changed"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
