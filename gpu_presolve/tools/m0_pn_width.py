# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Width and depth of the calls of single instances, first call against later calls.

Milestone M0 of the Stage 1 GPU plan, task "prototype-node". Reads the tables
of the instrumented engine (analysis/gpu_s1_measure/parse_traces.py:
<prefix>calls.csv and <prefix>generations.csv). Prints first, for the whole
set and per family, the share of the work and of the seconds in the first call
and in the first list of that call, the share of the units at chain level 1
and the longest chain. Then, per named instance and family, for the first call
and for the later calls together:

    calls, calls with a finding, work and its share of the family
    units       visits that changed the model
    level 1     share of the units that read nothing an earlier unit of the
                same call wrote (the width)
    batch 1     share of the units in the first batch of the greedy pass under
                the merge rule with the order kept
    chain       longest chain of units in one call (the depth)
    batches     most batches one call needs (merge rule, order kept; 65
                stands for more than 64)
    lists       takes of the list (the families that serve their list until
                it stays empty), with the largest in one call
    seconds     of the calls (level 1 run of the machine the tables name)

and then every later call with a finding that is deep (chain above 3) or holds
at least 100 units and 1% of the units of its family, and the sizes of the
lists of the call with the most lists.

    m0_pn_width.py <prefix> <instance>...
"""

import csv
import sys
from collections import defaultdict

FAMILIES = [
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "singleton_cols",
]


def first_shares(calls, lists):
    """Print, for the whole set, what the first call and its first list hold."""
    print(
        "All %d instances of the set: share of a family in its first call and in the first list "
        "of that call (for the families that take their list once, the first list is the "
        "first call), and the width and depth over all calls." % len(calls)
    )
    print(
        "  %-15s %7s %15s %11s %11s %11s %11s %11s %9s %7s"
        % (
            "family",
            "calls",
            "work",
            "first call",
            "first list",
            "sec. first",
            "sec. list",
            "units",
            "level 1",
            "chain",
        )
    )
    for family in FAMILIES:
        work = first = first_list = units = level1 = n = 0
        seconds = first_seconds = list_seconds = 0.0
        chain = 0
        for name, rows in calls.items():
            of = [r for r in rows if r["family"] == family]
            n += len(of)
            for r in of:
                work += int(r["work"])
                seconds += float(r["seconds"])
                units += int(r["units"])
                level1 += int(r["chain_level1_units"])
                chain = max(chain, int(r["chain"]))
            if of:
                first += int(of[0]["work"])
                first_seconds += float(of[0]["seconds"])
                taken = lists.get((name, int(of[0]["call"])), [])
                if taken:
                    first_list += int(taken[0]["work"])
                    list_seconds += float(taken[0]["seconds"])
                else:
                    first_list += int(of[0]["work"])
                    list_seconds += float(of[0]["seconds"])
        if not n:
            continue
        print(
            "  %-15s %7d %15d %10.1f%% %10.1f%% %10.1f%% %10.1f%% %11d %8s %7d"
            % (
                family,
                n,
                work,
                100.0 * first / max(work, 1),
                100.0 * first_list / max(work, 1),
                100.0 * first_seconds / seconds if seconds > 0 else 0.0,
                100.0 * list_seconds / seconds if seconds > 0 else 0.0,
                units,
                "%.1f%%" % (100.0 * level1 / units) if units else "-",
                chain,
            )
        )
    print()


def main():
    """Print the tables."""
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    prefix, names = sys.argv[1], sys.argv[2:]
    calls = defaultdict(list)
    with open(prefix + "calls.csv", newline="") as f:
        for row in csv.DictReader(f):
            calls[row["instance"]].append(row)
    lists = defaultdict(list)
    with open(prefix + "generations.csv", newline="") as f:
        for row in csv.DictReader(f):
            lists[(row["instance"], int(row["call"]))].append(row)
    first_shares(calls, lists)
    for name in names:
        rows = calls[name]
        if not rows:
            print("%s: no calls" % name)
            continue
        print("%s (%s nonzeros), %d calls" % (name, rows[0]["nnz"], len(rows)))
        print(
            "  %-15s %-6s %6s %6s %14s %7s %10s %8s %8s %6s %8s %12s %9s"
            % (
                "family",
                "calls",
                "n",
                "found",
                "work",
                "share",
                "units",
                "level 1",
                "batch 1",
                "chain",
                "batches",
                "lists (max)",
                "seconds",
            )
        )
        for family in FAMILIES:
            of = [r for r in rows if r["family"] == family]
            if not of:
                continue
            total = sum(int(r["work"]) for r in of) or 1
            for label, group in (("first", of[:1]), ("later", of[1:])):
                if not group:
                    continue
                units = sum(int(r["units"]) for r in group)
                level1 = sum(int(r["chain_level1_units"]) for r in group)
                batch1 = sum(
                    int(r["merge_ordered_batch1_units"]) for r in group
                )
                gens = [int(r["generations"]) for r in group]
                print(
                    "  %-15s %-6s %6d %6d %14d %6.1f%% %10d %8s %8s %6d %8d %12s %9.4f"
                    % (
                        family,
                        label,
                        len(group),
                        sum(1 for r in group if int(r["findings"]) > 0),
                        sum(int(r["work"]) for r in group),
                        100.0 * sum(int(r["work"]) for r in group) / total,
                        units,
                        "%.1f%%" % (100.0 * level1 / units) if units else "-",
                        "%.1f%%" % (100.0 * batch1 / units) if units else "-",
                        max(int(r["chain"]) for r in group),
                        max(int(r["merge_ordered_batches"]) for r in group),
                        "%d (%d)" % (sum(gens), max(gens)),
                        sum(float(r["seconds"]) for r in group),
                    )
                )
        print(
            "  later calls that are deep (chain above 3) or hold at least 100 units and 1% of the units of their family:"
        )
        shown = 0
        for family in FAMILIES:
            of = [r for r in rows if r["family"] == family]
            units = sum(int(r["units"]) for r in of) or 1
            for r in of[1:]:
                if int(r["units"]) == 0:
                    continue
                if int(r["chain"]) > 3 or (
                    int(r["units"]) >= 100 and int(r["units"]) >= 0.01 * units
                ):
                    shown += 1
                    print(
                        "    %-15s call %4s (of family %3s, round %s, pass %s): units %9s, level 1 "
                        "%5.1f%%, chain %4s, batches %3s, lists %3s, listed %9s, work %12s"
                        % (
                            family,
                            r["call"],
                            r["call_of_family"],
                            r["round"],
                            r["cascade_pass"],
                            r["units"],
                            100.0
                            * int(r["chain_level1_units"])
                            / int(r["units"]),
                            r["chain"],
                            r["merge_ordered_batches"],
                            r["generations"],
                            r["listed"],
                            r["work"],
                        )
                    )
        if not shown:
            print("    none")
        most = max(rows, key=lambda r: int(r["generations"]))
        sizes = lists.get((name, int(most["call"])), [])
        if sizes:
            print(
                "  lists of the call with the most lists (%s, call %s): live rows / live entries: %s%s"
                % (
                    most["family"],
                    most["call"],
                    " ".join(
                        "%s/%s"
                        % (
                            g["live_rows_or_listed_cols"],
                            g["live_nnz_or_listed_rows"],
                        )
                        for g in sizes[:24]
                    ),
                    " ..." if len(sizes) > 24 else "",
                )
            )
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
