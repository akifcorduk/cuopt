# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Many models through the exact judge (tools/numeric/judge.py), in batches.

Usage: judge_batch.py <tree (gpu_presolve dir)> <gprs_numeric> <models file>
                      <out prefix> [--sets a,b] [--flags "<flags>"]
                      [--own "O <set> <kind> ..." ...] [--format tagged|attack]

<models file>: models in the tagged form of the judge (M/C/R lines, each
model ended by a line E), or, with --format attack, the lines of the attack
generator of the independent check of the triage
(numeric_defects/models/m2c2/verify/vattack.py: id, option word, rows,
columns, offset, the rows, the columns).
Every model is judged in the named standard sets and in the own sets given
with --own (an O line of the judge each). Writes <out prefix>.tsv (model,
set, status, verdict, reduced optimum difference, the reasons) and prints
the verdicts per set.
"""

import argparse
import sys
from fractions import Fraction as F


def attack_model(line, X):
    """Return (id, model) of one line of vattack.py."""
    w = line.split()
    ident = w[0]
    nrows, ncols = int(w[2]), int(w[3])
    k = 5
    rows = []
    for _ in range(nrows):
        lower, upper, n = X.num(w[k]), X.num(w[k + 1]), int(w[k + 2])
        k += 3
        entries = {}
        for _ in range(n):
            entries[int(w[k])] = X.num(w[k + 1])
            k += 2
        rows.append([entries, lower, upper])
    cols = []
    for _ in range(ncols):
        cols.append(
            [X.num(w[k]), X.num(w[k + 1]), w[k + 3] != "0", X.num(w[k + 2])]
        )
        k += 4
    return ident, {"cols": cols, "rows": rows, "offset": F(0)}


def main():
    """Judge the models and print the table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("tree")
    parser.add_argument("driver")
    parser.add_argument("models")
    parser.add_argument("out")
    parser.add_argument("--sets", default="default")
    parser.add_argument("--flags", default="")
    parser.add_argument("--own", action="append", default=[])
    parser.add_argument("--format", default="tagged")
    parser.add_argument("--batch", type=int, default=500)
    args = parser.parse_args()
    sys.path.insert(0, args.tree + "/tools/numeric")
    import exact as X
    import judge as J

    entries = []
    if args.format == "attack":
        for line in open(args.models):
            if line.strip():
                ident, model = attack_model(line, X)
                entries.append((ident, model))
    else:
        block = []
        ident = None
        for line in open(args.models):
            w = line.split()
            if not w or w[0].startswith("#"):
                continue
            if w[0] == "M":
                ident = w[1]
            if w[0] == "E":
                entries.append((ident, X.load_tagged("\n".join(block))))
                block = []
            elif w[0] in ("M", "C", "R"):
                block.append(line.rstrip("\n"))
    own_names = [o.split()[1] for o in args.own]
    sets = [s for s in args.sets.split(",") if s] + own_names
    flags = tuple(args.flags.split())
    counts = {}
    with open(args.out + ".tsv", "w") as out:
        for start in range(0, len(entries), args.batch):
            batch = [
                {
                    "id": ident,
                    "cls": "-",
                    "note": "",
                    "model": model,
                    "own": list(args.own),
                    "points": [],
                }
                for ident, model in entries[start : start + args.batch]
            ]
            report, _ = J.judge_entries(
                args.driver, batch, ",".join(sets), flags=flags
            )
            for item in report:
                for r in item["results"]:
                    key = (r["set"], r["verdict"])
                    counts[key] = counts.get(key, 0) + 1
                    why = "; ".join(
                        r.get("wrong_because")
                        or r.get("not_exact_because")
                        or []
                    )
                    out.write(
                        "%s\t%s\t%s\t%s\t%s\t%s\n"
                        % (
                            item["id"],
                            r["set"],
                            r["status"],
                            r["verdict"],
                            item["exact"],
                            why,
                        )
                    )
    print("%d models, flags '%s'" % (len(entries), args.flags))
    for name in sets:
        row = {v: counts.get((name, v), 0) for v in ("exact", "tol", "WRONG")}
        print(
            "%-22s exact %7d  tol %7d  WRONG %7d"
            % (name, row["exact"], row["tol"], row["WRONG"])
        )


if __name__ == "__main__":
    main()
