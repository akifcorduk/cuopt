# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate G4 of a milestone: two gprs_fuzz campaigns on the same seeds.

Usage: campaign_table.py <out dir of campaign_m3.sh> [<name of a flag set> ...]

Per flag set, from the part files of <set>_base and <set>_new: models,
oracle failures, structure failures, second presolves of a fixed point
and those that changed, the findings per family with the ratio of the
branch to the base, the findings of the reductions of the singleton
columns, the guard counter band_refused, and the oracle failures by seed
(lines LIST): those of the base alone, of the branch alone and of both.
A set without a base run is printed alone.
"""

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
]
REDUCTIONS = [
    "free_singleton",
    "free_singleton_dual",
    "zero_cost_singleton",
    "forcing_column",
]


def read(directory):
    """Return the sums of the part files of one run, or None."""
    if not os.path.isdir(directory):
        return None
    total, failing = Counter(), set()
    families = []
    for name in sorted(os.listdir(directory)):
        if not name.startswith("part."):
            continue
        with open(os.path.join(directory, name)) as f:
            for line in f:
                w = line.split()
                if not w:
                    continue
                if w[0] == "models":
                    total["models"] += int(w[1])
                    total["oracle_failures"] += int(w[7])
                    at = w.index("findings") + 1
                    for k in range(at, len(w) - 1, 2):
                        if w[k] not in families:
                            families.append(w[k])
                        total["findings " + w[k]] += int(w[k + 1])
                elif w[0] == "structure":
                    total["structure_failures"] += int(w[4])
                    total["structure_alone"] += int(w[6])
                elif w[0] == "crush":
                    total["second"] += int(w[12])
                    total["second_changed"] += int(w[14])
                elif w[0] == "columns":
                    for name_ in REDUCTIONS:
                        at = w.index(name_)
                        total["results " + name_] += int(w[at + 1])
                        total["sub " + name_] += int(w[at + 2])
                elif w[0] == "guards":
                    total["band_refused"] += int(w[2])
                    total["band_results"] += int(w[4])
                elif w[0] == "LIST":
                    m = re.match(r"LIST (\S+) (\d+) ", line)
                    failing.add((m.group(1), int(m.group(2))))
    return total, families, failing


def main():
    """Print the table."""
    root = sys.argv[1]
    for name in sys.argv[2:] or SETS:
        base = read(os.path.join(root, name + "_base"))
        new = read(os.path.join(root, name + "_new"))
        if new is None:
            continue
        t, families, fails = new
        print("== %s" % name)
        runs = [("base", base), ("new", new)] if base else [("new", new)]
        for side, run in runs:
            c = run[0]
            print(
                "  %s: models %d, oracle failures %d, structure failures %d "
                "(alone %d), second presolves %d, changed %d, band_refused "
                "%d in %d results"
                % (
                    side,
                    c["models"],
                    c["oracle_failures"],
                    c["structure_failures"],
                    c["structure_alone"],
                    c["second"],
                    c["second_changed"],
                    c["band_refused"],
                    c["band_results"],
                )
            )
        if base:
            b = base[0]
            parts = []
            for family in families:
                x, y = b["findings " + family], t["findings " + family]
                ratio = "%.5f" % (y / x) if x else "-"
                parts.append("%s %d | %d (%s)" % (family, x, y, ratio))
            print("  findings, base | new (ratio): " + ", ".join(parts))
            parts = []
            for name_ in REDUCTIONS:
                x, y = b["sub " + name_], t["sub " + name_]
                ratio = "%.5f" % (y / x) if x else "-"
                parts.append("%s %d | %d (%s)" % (name_, x, y, ratio))
            print(
                "  singleton columns, base | new (ratio): " + ", ".join(parts)
            )
            print(
                "  oracle failures by seed: base alone %d, new alone %d, both %d"
                % (
                    len(base[2] - fails),
                    len(fails - base[2]),
                    len(fails & base[2]),
                )
            )
            for profile, seed in sorted(fails - base[2])[:20]:
                print("    new alone: %s %d" % (profile, seed))
        else:
            parts = [
                "%s %d" % (family, t["findings " + family])
                for family in families
            ]
            print("  findings: " + ", ".join(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
