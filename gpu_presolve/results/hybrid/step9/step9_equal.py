# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the sides of the equality pass of hybrid step 9.

Usage: step9_equal.py <out dir of hybrid_step4_run.py>

Must be equal (status, reduced sizes, hash, exit code): cpu_off against
cpu_base and off against base (the new build without the rule is the
base), cpu_on_filters against cpu_on (the start filters list the rows of
the rule), on_again against on (determinism).
The rule: cpu_on against cpu_off and on against off, per set how many
instances have the same hash, the same sizes, fewer and more nonzeros,
the sums, and every instance whose result differs.
"""

import json
import pathlib
import sys

SETS = ("nine", "dev", "bench")
EQUAL = (
    ("cpu_off", "cpu_base"),
    ("off", "base"),
    ("cpu_on_filters", "cpu_on"),
    ("on_again", "on"),
)
EFFECT = (("cpu_on", "cpu_off"), ("on", "off"), ("on", "cpu_on"))


def key(report):
    """Return what must be equal between two runs of one instance."""
    return (
        report.get("status"),
        json.dumps(report.get("reduced"), sort_keys=True),
        report.get("hash"),
        report.get("exit_code"),
    )


def sizes(report):
    """Return rows, columns and nonzeros of the reduced model (0 without one)."""
    reduced = report.get("reduced") or {}
    return tuple(reduced.get(k) or 0 for k in ("rows", "cols", "nnz"))


def findings(report, rule):
    """Return the findings of one rule family of a run."""
    return ((report.get("rules") or {}).get(rule) or {}).get("findings", 0)


def equal(runs, side, base):
    """Print how many runs of `side` equal those of `base`, and the others."""
    for set_name in SETS:
        same = total = 0
        for (s, name, sd), report in sorted(runs.items()):
            if s != set_name or sd != side:
                continue
            total += 1
            other = runs.get((s, name, base))
            if other is not None and key(report) == key(other):
                same += 1
            else:
                print("DIFF", side, s, name, key(report), other and key(other))
        if total:
            print(
                "EQUAL %-14s %-5s %3d of %3d against %s (status, reduced sizes, hash, "
                "exit code)" % (side, set_name, same, total, base)
            )


def effect(runs, side, base):
    """Print what `side` changes against `base`."""
    print("\n== %s against %s" % (side, base))
    for set_name in SETS:
        names = sorted(
            n for (s, n, sd) in runs if s == set_name and sd == side
        )
        if not names:
            continue
        same_hash = same_size = fewer = more = other_status = 0
        sum_side = [0, 0, 0]
        sum_base = [0, 0, 0]
        differ = []
        for n in names:
            a = runs[(set_name, n, side)]
            b = runs.get((set_name, n, base))
            if b is None:
                continue
            if a.get("status") != b.get("status"):
                other_status += 1
                print("STATUS", set_name, n, a.get("status"), b.get("status"))
            x, y = sizes(a), sizes(b)
            for k in range(3):
                sum_side[k] += x[k]
                sum_base[k] += y[k]
            same_hash += a.get("hash") == b.get("hash")
            same_size += x == y
            fewer += x[2] < y[2]
            more += x[2] > y[2]
            if a.get("hash") != b.get("hash"):
                differ.append((n, x, y, a, b))
        print(
            "%-5s %3d instances: same hash %d, same sizes %d, fewer nonzeros %d, more "
            "nonzeros %d, other status %d"
            % (
                set_name,
                len(names),
                same_hash,
                same_size,
                fewer,
                more,
                other_status,
            )
        )
        print(
            "      %s rows %d cols %d nnz %d | %s rows %d cols %d nnz %d (nnz %+d)"
            % (
                (base,)
                + tuple(sum_base)
                + (side,)
                + tuple(sum_side)
                + (sum_side[2] - sum_base[2],)
            )
        )
        for n, x, y, a, b in differ:
            print(
                "      %-28s %s %s -> %s %s; row findings %d -> %d, dual fixing %d -> %d"
                % (
                    n,
                    base,
                    y,
                    side,
                    x,
                    findings(b, "row_rules"),
                    findings(a, "row_rules"),
                    findings(b, "dual_fixing"),
                    findings(a, "dual_fixing"),
                )
            )


def main():
    root = pathlib.Path(sys.argv[1])
    runs = {}
    for path in sorted(root.glob("pass1/*/*.json")):
        name, side = path.name[:-5].rsplit(".", 1)
        runs[(path.parent.name, name, side)] = json.load(open(path))
    sides = sorted({side for (_, _, side) in runs})
    print("sides: %s; runs %d" % (", ".join(sides), len(runs)))
    print(
        "runs with a hash %d, with an exit code other than 0: %d"
        % (
            sum(
                1
                for r in runs.values()
                if r.get("hash") not in (None, "0000000000000000")
            ),
            sum(1 for r in runs.values() if r.get("exit_code") != 0),
        )
    )
    for side, base in EQUAL:
        if side in sides and base in sides:
            equal(runs, side, base)
    for side, base in EFFECT:
        if side in sides and base in sides:
            effect(runs, side, base)


if __name__ == "__main__":
    main()
