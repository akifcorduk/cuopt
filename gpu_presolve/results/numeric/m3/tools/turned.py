# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What changed between two runs of the planted campaign, by kind.

Usage: turned.py <dir a> <dir b> [--list N]

For the seeds that both directories hold (tools/numeric/campaign.py run):
the results whose verdict differs, by the pair of letters and by option
set; for those that are right (e, t) in a and wrong (W) in b the kinds of
the wrong result of b, and for those that are wrong in a and right in b
the kinds of the wrong result of a (seed_<s>.wrong.tsv). For a run with
--sets all: of the results at the default options that turned wrong, those
whose model is wrong in b with the singleton columns switched off as well
(set off_singleton_cols, which no switch of those rules changes): a wrong
result that another family makes and that the reduction of a singleton
column kept from showing. Last, the first N results that turned wrong, as
seed, index, set, kinds, status and what b is off by; the last column is
the verdict of b with the singleton columns off.
"""

import json
import os
import sys
from collections import Counter


def read_verdicts(path):
    """Return the verdict letters of a seed, one word per model."""
    words = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            words += line.split() if " " in line else list(line)
    return words


def read_wrong(path):
    """Return the lines of a wrong.tsv by (index, set)."""
    out = {}
    with open(path) as f:
        next(f)
        for line in f:
            w = line.rstrip("\n").split("\t")
            out[(int(w[0]), w[1])] = w
    return out


def set_names(directory, seed, count):
    """Return the names of the option sets of a run, in the order of a word."""
    with open(os.path.join(directory, seed + ".json")) as f:
        item = json.load(f)
    if item["sets"] != "all":
        return item["sets"].split(",")
    families = [
        "row_rules",
        "propagation",
        "tightening",
        "doubleton",
        "parallel_rows",
        "dual_fixing",
        "simple_probing",
        "singleton_cols",
    ]
    names = ["default", "primal"] + ["off_" + f for f in families]
    assert len(names) == count
    return names


def main():
    """Print the tables."""
    a, b = sys.argv[1], sys.argv[2]
    shown = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    seeds = sorted(
        f[: -len(".verdicts.txt")]
        for f in os.listdir(a)
        if f.endswith(".verdicts.txt") and os.path.exists(os.path.join(b, f))
    )
    moves, by_set = Counter(), Counter()
    lost_kinds, won_kinds = Counter(), Counter()
    default_lost, default_other_family = Counter(), Counter()
    lost, models, results = [], 0, 0
    for seed in seeds:
        va = read_verdicts(os.path.join(a, seed + ".verdicts.txt"))
        vb = read_verdicts(os.path.join(b, seed + ".verdicts.txt"))
        wa = read_wrong(os.path.join(a, seed + ".wrong.tsv"))
        wb = read_wrong(os.path.join(b, seed + ".wrong.tsv"))
        assert len(va) == len(vb), seed
        names = None
        for k, (x, y) in enumerate(zip(va, vb)):
            assert len(x) == len(y), (seed, k)
            models += 1
            results += len(x)
            if x == y:
                continue
            if names is None:
                names = set_names(b, seed, len(x))
            for s, (p, q) in enumerate(zip(x, y)):
                if p == q:
                    continue
                moves[p + "->" + q] += 1
                by_set[names[s] + " " + p + "->" + q] += 1
                if p in "et" and q == "W":
                    w = wb[(k, names[s])]
                    lost_kinds[w[2]] += 1
                    without = "-"
                    if "off_singleton_cols" in names:
                        without = y[names.index("off_singleton_cols")]
                    if names[s] == "default":
                        default_lost[w[2]] += 1
                        if without == "W":
                            default_other_family[w[2]] += 1
                    lost.append(
                        [seed, str(k), names[s], p] + w[2:] + [without]
                    )
                elif p == "W" and q in "et":
                    won_kinds[wa[(k, names[s])][2]] += 1
    print("%d seeds, %d models, %d results" % (len(seeds), models, results))
    print(
        "verdicts changed: %s"
        % (", ".join("%s %d" % (k, moves[k]) for k in sorted(moves)) or "none")
    )
    for key in sorted(by_set):
        print("  %s %d" % (key, by_set[key]))
    print("right in a, wrong in b: %d; kinds of the result of b:" % len(lost))
    for key in sorted(lost_kinds):
        print("  %s %d" % (key, lost_kinds[key]))
    print(
        "wrong in a, right in b: %d; kinds of the result of a:"
        % sum(won_kinds.values())
    )
    for key in sorted(won_kinds):
        print("  %s %d" % (key, won_kinds[key]))
    if default_lost:
        print(
            "at the default options: %d turned wrong, %d of them wrong with "
            "the singleton columns off as well; by kind:"
            % (sum(default_lost.values()), sum(default_other_family.values()))
        )
        for key in sorted(default_lost):
            print(
                "  %s %d, with the singleton columns off as well %d"
                % (key, default_lost[key], default_other_family[key])
            )
    if lost:
        print(
            "seed\tindex\tset\twas\tkinds\tstatus\tworst row\tworst bound\t"
            "planted\tsingleton columns off"
        )
        for row in lost[:shown]:
            print("\t".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
