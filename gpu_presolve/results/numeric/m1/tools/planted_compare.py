# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two runs of the planted-class campaign model by model.

Usage: planted_compare.py <base dir> <new dir> [--list <n>]

The directories are those of tools/numeric/campaign.py run on the same
seeds, counts, knobs and option sets, for two engines. A result is right
when the judge calls it exact or tol. Prints, per option set: the verdicts
of both runs, the results that are right in the base and wrong in the new
run (gate G3 of a milestone: there may be none) with their kinds, the
results that turn right, and the wrong results by kind in both runs (the
kinds of campaign.py: point_off, verdict_hard, ...). Then, for the results
that are wrong in the new run with a point off, what was planted in their
models. Last, the counters of the numerical repair of the new run, in all
and per knob. --list prints up to n lines of each kind of change.
The exit code is 1 when a result that is right in the base is wrong in
the new run.
"""

import json
import os
import sys
from collections import Counter, defaultdict

SETS = [
    "default",
    "primal",
    "off_row_rules",
    "off_propagation",
    "off_tightening",
    "off_doubleton",
    "off_parallel_rows",
    "off_dual_fixing",
    "off_simple_probing",
    "off_singleton_cols",
]


def seeds_of(path):
    """Return the seeds that the directory holds."""
    return sorted(
        int(f[5:-5])
        for f in os.listdir(path)
        if f.startswith("seed_") and f.endswith(".json")
    )


def verdicts(path, seed):
    """Return the verdict words of a seed, one per model."""
    words = []
    with open(os.path.join(path, "seed_%d.verdicts.txt" % seed)) as f:
        for line in f:
            line = line.strip()
            if " " in line:
                words += line.split()
            else:
                words += list(line)
    return words


def wrong(path, seed):
    """Return the wrong results of a seed: (index, set) -> its line."""
    rows = {}
    with open(os.path.join(path, "seed_%d.wrong.tsv" % seed)) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            row = dict(zip(head, line.rstrip("\n").split("\t")))
            rows[(int(row["index"]), row["set"])] = row
    return rows


def main():
    """Print the comparison and return the exit code."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = 0
    if "--list" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--list") + 1])
        args.remove(str(limit))
    base, new = args
    seeds = [s for s in seeds_of(new) if s in set(seeds_of(base))]
    count = {name: Counter() for name in ("base", "new")}
    kinds = {name: defaultdict(Counter) for name in ("base", "new")}
    turned_wrong, turned_right = defaultdict(list), Counter()
    planted_off = Counter()
    models = 0
    sets = SETS
    for seed in seeds:
        vb, vn = verdicts(base, seed), verdicts(new, seed)
        wb, wn = wrong(base, seed), wrong(new, seed)
        if len(vb) != len(vn):
            sys.exit("seed %d: %d and %d models" % (seed, len(vb), len(vn)))
        models += len(vb)
        if vb and len(vb[0]) == 1:
            sets = ["default"]
        for table, name in ((wb, "base"), (wn, "new")):
            for (_, s), row in table.items():
                for kind in row["kinds"].split("+"):
                    kinds[name][s][kind] += 1
        for (index, s), row in wn.items():
            if "point_off" in row["kinds"].split("+"):
                planted_off[(s, row["planted"])] += 1
        for index, (a, b) in enumerate(zip(vb, vn)):
            if len(a) != len(b):
                sys.exit("seed %d model %d: %s and %s" % (seed, index, a, b))
            for k, (x, y) in enumerate(zip(a, b)):
                s = sets[k] if len(a) == len(sets) else "set%d" % k
                count["base"][(s, x)] += 1
                count["new"][(s, y)] += 1
                if x in "et" and y == "W":
                    turned_wrong[s].append((seed, index, wn.get((index, s))))
                elif x == "W" and y in "et":
                    turned_right[s] += 1
    print(
        "%d seeds (%d to %d), %d models, option sets: %s"
        % (len(seeds), seeds[0], seeds[-1], models, ", ".join(sets))
    )
    bad = 0
    for s in sets:
        print("== %s" % s)
        for name in ("base", "new"):
            c = count[name]
            print(
                "  %s: exact %d, tol %d, WRONG %d, not judged %d; wrong by kind: %s"
                % (
                    name,
                    c[(s, "e")],
                    c[(s, "t")],
                    c[(s, "W")],
                    c[(s, "n")],
                    ", ".join(
                        "%s %d" % kv for kv in sorted(kinds[name][s].items())
                    )
                    or "none",
                )
            )
        rows = turned_wrong[s]
        bad += len(rows)
        by_kind = Counter((row or {}).get("kinds", "?") for _, _, row in rows)
        print(
            "  right in the base and wrong in the new run: %d%s; wrong in the "
            "base and right in the new run: %d"
            % (
                len(rows),
                " (%s)"
                % ", ".join("%s %d" % kv for kv in sorted(by_kind.items()))
                if rows
                else "",
                turned_right[s],
            )
        )
        for seed, index, row in rows[:limit]:
            row = row or {}
            print(
                "    seed %d model %d: %s, status %s, worst row %s, bound %s, planted %s"
                % (
                    seed,
                    index,
                    row.get("kinds"),
                    row.get("status"),
                    row.get("worst row"),
                    row.get("worst bound"),
                    row.get("planted"),
                )
            )
    print(
        "== wrong results of the new run with a point off, by set and what was planted"
    )
    for (s, planted), n in sorted(planted_off.items()):
        print("  %s: %s: %d" % (s, planted, n))
    guards, by_knob, planted = Counter(), defaultdict(Counter), Counter()
    results = Counter()
    for seed in seeds:
        with open(os.path.join(new, "seed_%d.json" % seed)) as f:
            item = json.load(f)
        for name, (with_one, total) in item.get("guards", {}).items():
            guards[name] += total
            results[name] += with_one
        planted.update(item.get("planted", {}))
        for knob, c in item.get("by_knob", {}).items():
            for key, n in c.items():
                if key.startswith("guard:"):
                    by_knob[knob][key[6:]] += n
    print(
        "== counters of the numerical repair in the new run: sum (results with one)"
    )
    print(
        "  "
        + ", ".join(
            "%s %d (%d)" % (name, guards[name], results[name])
            for name in sorted(guards)
        )
    )
    for knob in sorted(by_knob):
        print(
            "  knob %s, planted in %d models: results with a counter: %s"
            % (
                knob,
                planted[knob],
                ", ".join(
                    "%s %d" % kv for kv in sorted(by_knob[knob].items())
                ),
            )
        )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
