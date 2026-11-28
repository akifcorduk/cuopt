# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine seconds of the runs of one directory, per set, kind and mode.

Usage: seconds_table.py <runs dir> <set>[,<set>...] [--top N]

Sums the engine seconds that gprs_presolve reports (the presolve call without
the reading of the dump) over the instances of <set>_<kind>_<label>.jsonl and
gives the ratio to the base run of the same set and kind. One pass, several
instances at a time on a machine that other work uses: a rough figure and no
timing. With --top the N instances with the largest ratio to the base are
named per run (instances of at least 0.05 s in the base).
"""

import argparse
import json
from pathlib import Path


def load(path):
    """Return the engine seconds of a run by instance name."""
    seconds = {}
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            if "error" not in record:
                seconds[record["n"]] = record["seconds"]
    return seconds


def main():
    """Print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs")
    parser.add_argument("sets")
    parser.add_argument("--top", type=int, default=0)
    args = parser.parse_args()
    runs = Path(args.runs)
    for name in args.sets.split(","):
        for kind in ("default", "primal"):
            base_path = runs / ("%s_%s_base.jsonl" % (name, kind))
            if not base_path.is_file():
                continue
            base = load(base_path)
            print("== %s, %s: engine seconds, one pass" % (name, kind))
            for path in sorted(runs.glob("%s_%s_*.jsonl" % (name, kind))):
                label = path.stem[len("%s_%s_" % (name, kind)) :]
                run = load(path)
                both = [n for n in run if n in base]
                a = sum(base[n] for n in both)
                b = sum(run[n] for n in both)
                line = (
                    "   %-24s %3d instances %9.2f s, base %9.2f s, ratio %.3f"
                    % (
                        label,
                        len(both),
                        b,
                        a,
                        b / a if a else 0.0,
                    )
                )
                if args.top and label != "base":
                    worst = sorted(
                        (
                            (run[n] / base[n], n)
                            for n in both
                            if base[n] >= 0.05
                        ),
                        reverse=True,
                    )[: args.top]
                    line += "; largest: " + ", ".join(
                        "%s %.2f" % (n, r) for r, n in worst
                    )
                print(line)


if __name__ == "__main__":
    main()
