# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steps of the cascade in three forms, per size class.

Usage: steps_table.py <runs dir> <set> <kind> [--fused LABEL] [--out FILE]

Reads <set>_<kind>_base.jsonl, <set>_<kind>_p5_c4.jsonl and
<set>_<kind>_<fused label>.jsonl (default p5_fused) of run_set.py.
Cascade families: row rules, bound propagation, row tightening, dual fixing.
  today     family calls of today's engine (a call serves its list until it is
            empty; it is no batch step)
  by family batch steps of the four family calls: rounds of the row rules,
            rounds of propagation, steps of row tightening, calls of dual
            fixing (one step each)
  fused     waves: one step serves the lists of the four families together;
            'inside' counts the families a wave served
Size classes by the nonzeros of the input model. Work is the work of the four
families in the engine's units.
"""

import argparse
import json
import sys
from pathlib import Path

CASCADE = ("row_rules", "propagation", "tightening", "dual_fixing")
CLASSES = (
    ("below 5e4", 0, 5e4),
    ("5e4 to 1e5", 5e4, 1e5),
    ("1e5 to 2e5", 1e5, 2e5),
    ("2e5 to 1e6", 2e5, 1e6),
    ("1e6 to 1e7", 1e6, 1e7),
    ("from 1e7", 1e7, float("inf")),
)


def load(path):
    """Return the records of a run by instance name."""
    records = {}
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            if "error" not in record:
                records[record["n"]] = record
    return records


def family(record, name, index):
    """Return one statistic of a family of a record."""
    return record["rules"].get(name, [0, 0, 0, 0])[index]


def steps_by_family(record):
    """Return the batch steps of the four family calls of a record."""
    probe = record["probe"]
    return (
        probe.get("rows_batch_rounds", 0)
        + probe.get("propagation_batch_rounds", 0)
        + probe.get("tightening_steps", 0)
        + family(record, "dual_fixing", 0)
    )


def main():
    """Print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs")
    parser.add_argument("set")
    parser.add_argument("kind")
    parser.add_argument("--fused", default="p5_fused")
    parser.add_argument("--out")
    args = parser.parse_args()
    runs = Path(args.runs)
    prefix = "%s_%s_" % (args.set, args.kind)
    base = load(runs / (prefix + "base.jsonl"))
    c4 = load(runs / (prefix + "p5_c4.jsonl"))
    fused = load(runs / (prefix + args.fused + ".jsonl"))
    names = sorted(n for n in base if n in c4 and n in fused)
    out = open(args.out, "w") if args.out else sys.stdout
    print(
        "== %s, %s: %d instances; fused = %s"
        % (args.set, args.kind, len(names), args.fused),
        file=out,
    )
    print(
        "%-11s %4s  %7s %9s %7s %7s  %6s  %9s %9s  %s"
        % (
            "class",
            "n",
            "today",
            "by family",
            "fused",
            "inside",
            "f / bf",
            "work bf/t",
            "work f/bf",
            "instances with more waves than steps by family",
        ),
        file=out,
    )
    rows = []
    for title, low, high in CLASSES + (("all", 0, float("inf")),):
        chosen = [n for n in names if low <= base[n]["orig"][2] < high]
        if not chosen:
            continue
        today = sum(
            sum(family(base[n], f, 0) for f in CASCADE) for n in chosen
        )
        by_family = sum(steps_by_family(c4[n]) for n in chosen)
        waves = sum(fused[n]["probe"].get("fused_waves", 0) for n in chosen)
        inside = sum(
            fused[n]["probe"].get("fused_family_steps", 0) for n in chosen
        )
        work = [
            sum(sum(family(run[n], f, 1) for f in CASCADE) for n in chosen)
            for run in (base, c4, fused)
        ]
        more = sum(
            1
            for n in chosen
            if fused[n]["probe"].get("fused_waves", 0) > steps_by_family(c4[n])
        )
        print(
            "%-11s %4d  %7d %9d %7d %7d  %6.3f  %9.4f %9.4f  %d"
            % (
                title,
                len(chosen),
                today,
                by_family,
                waves,
                inside,
                waves / max(by_family, 1),
                work[1] / max(work[0], 1),
                work[2] / max(work[1], 1),
                more,
            ),
            file=out,
        )
    for n in names:
        rows.append(
            (
                fused[n]["probe"].get("fused_waves", 0),
                steps_by_family(c4[n]),
                sum(family(base[n], f, 0) for f in CASCADE),
                fused[n]["probe"].get("fused_most_waves", 0),
                n,
            )
        )
    rows.sort(reverse=True)
    print("", file=out)
    print(
        "The ten instances with the most waves: waves, steps by family, family calls "
        "today, most waves in one cascade",
        file=out,
    )
    for waves, by_family, today, most, n in rows[:10]:
        print(
            "   %-28s %6d %6d %6d %6d" % (n, waves, by_family, today, most),
            file=out,
        )


if __name__ == "__main__":
    main()
