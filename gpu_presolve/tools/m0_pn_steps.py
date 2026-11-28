# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One line per step of the batch run of every instance of a set.

Milestone M0 of the Stage 1 GPU plan, task "prototype-node": the input of the
time model (amendment AM-33 (h)). Reads the work directory of
tools/m0_pn_steps.sh: the traces of the trace build run with GPRS_BATCH=7 at
level 1 (l1, the seconds) and level 2 (l2, the live sizes of the lists), and
the index of the batch steps of both runs (index1, index2).

    m0_pn_steps.py <work dir of a set> <out.csv> [--note <text>]

Columns of the file:
    instance, nnz    the instance and the nonzeros of its input model
    family           the rule family of the call
    call             number of the call in the presolve, from 0
    call_of_family   from 1
    round, pass      driver round and cascade pass (0 after the cascade)
    step             number of the step in the call, from 0
    kind             batch: a batch round of the prototype (row rules and
                       propagation; find on the state as the round found it,
                       then apply)
                     list: one take of the list of a family that today's
                       loop serves until it stays empty (tightening, the
                       singleton columns): it visits its rows one after the
                       other, so it is a step only in the sense of the model
                     call: a family that takes its list once (doubleton,
                       parallel rows, dual fixing, the families without
                       rules), or a call of a batch family without a round
    listed           rows or columns of the list of the step, dead included
    live             of them alive (kind call: the items examined)
    entries          live entries of the live rows (kind list of the
                       singleton columns: rows listed; kind call: -1)
    work             work units of the step
    findings         findings of the step
    seconds          host seconds of the step in the level 1 run, on the
                       machine and under the load that the summary names
    nnz_before       live nonzeros when the call began
Prints a summary: lines per kind and family, the work per family, and the
calls whose steps do not add up to the work and the findings of the call.
"""

import argparse
import csv
import glob
import os
import sys

BATCH = {"row_rules": "rows", "propagation": "prop"}


def read_trace(path):
    """Return the header, the calls and the lists of a trace file."""
    header, calls, lists = None, [], {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split(",")
            if p[0] == "H":
                header = {"nnz": int(p[4])}
            elif p[0] == "C":
                calls.append(
                    {
                        "call": int(p[1]),
                        "family": p[2],
                        "round": int(p[3]),
                        "pass": int(p[4]),
                        "listed": int(p[5]),
                        "items": int(p[6]),
                        "findings": int(p[7]),
                        "work": int(p[9]),
                        "seconds": float(p[10]),
                        "nnz_before": int(p[18]),
                    }
                )
            elif p[0] == "G":
                lists.setdefault(int(p[1]), []).append(
                    {
                        "listed": int(p[3]),
                        "live": int(p[4]),
                        "entries": int(p[5]),
                        "findings": int(p[7]),
                        "work": int(p[8]),
                        "seconds": float(p[9]),
                    }
                )
    return header, calls, lists


def read_index(path):
    """Return the batch steps of an index file by (family, call)."""
    steps = {}
    if os.path.isfile(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                steps.setdefault((row["family"], int(row["call"])), []).append(
                    row
                )
    return steps


def main():
    """Write the file and print the summary."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("work")
    parser.add_argument("out")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    names = sorted(
        os.path.basename(p)[: -len(".rep0.json.trace")]
        for p in glob.glob(args.work + "/l2/*.rep0.json.trace")
    )
    lines = {}
    work = {}
    mismatches = []
    missing = []
    with open(args.out, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "instance nnz family call call_of_family round pass step kind listed live "
            "entries work findings seconds nnz_before".split()
        )
        for name in names:
            l1 = "%s/l1/%s.rep0.json.trace" % (args.work, name)
            if not os.path.isfile(l1):
                missing.append(name)
                continue
            header, calls, lists2 = read_trace(
                "%s/l2/%s.rep0.json.trace" % (args.work, name)
            )
            _, calls1, lists1 = read_trace(l1)
            index1 = read_index("%s/index1/%s.steps.csv" % (args.work, name))
            index2 = read_index("%s/index2/%s.steps.csv" % (args.work, name))
            of_family = {}
            for c, c1 in zip(calls, calls1):
                family = c["family"]
                of_family[family] = of_family.get(family, 0) + 1
                head = [
                    name,
                    header["nnz"],
                    family,
                    c["call"],
                    of_family[family],
                    c["round"],
                    c["pass"],
                ]
                rows = []
                key = (BATCH.get(family), of_family[family] - 1)
                if key in index2:
                    seconds = index1.get(key, [])
                    for k, s in enumerate(index2[key]):
                        t = seconds[k] if k < len(seconds) else s
                        rows.append(
                            [
                                "batch",
                                s["listed"],
                                s["live"],
                                s["entries"],
                                int(s["work"]),
                                int(s["findings"]),
                                float(t["seconds_find"])
                                + float(t["seconds_apply"]),
                            ]
                        )
                elif c["call"] in lists2:
                    seconds = lists1.get(c["call"], [])
                    for k, g in enumerate(lists2[c["call"]]):
                        t = (
                            seconds[k]["seconds"]
                            if k < len(seconds)
                            else g["seconds"]
                        )
                        rows.append(
                            [
                                "list",
                                g["listed"],
                                g["live"],
                                g["entries"],
                                g["work"],
                                g["findings"],
                                t,
                            ]
                        )
                else:
                    rows.append(
                        [
                            "call",
                            c["listed"],
                            c["items"],
                            -1,
                            c["work"],
                            c["findings"],
                            c1["seconds"],
                        ]
                    )
                if rows[0][0] != "call" and (
                    sum(r[4] for r in rows) != c["work"]
                    or sum(r[5] for r in rows) != c["findings"]
                ):
                    mismatches.append(
                        "%s call %d %s: steps work %d findings %d, call work %d findings %d"
                        % (
                            name,
                            c["call"],
                            family,
                            sum(r[4] for r in rows),
                            sum(r[5] for r in rows),
                            c["work"],
                            c["findings"],
                        )
                    )
                for k, r in enumerate(rows):
                    out.writerow(
                        head + [k] + r[:6] + ["%.9f" % r[6], c["nnz_before"]]
                    )
                    slot = lines.setdefault((family, r[0]), [0, 0, 0, 0.0])
                    slot[0] += 1
                    slot[1] += r[4]
                    slot[2] += r[5]
                    slot[3] += r[6]
                work[family] = work.get(family, 0) + c["work"]
    total = sum(v[0] for v in lines.values())
    print(
        "%d instances, %d steps; %s"
        % (len(names) - len(missing), total, args.note)
    )
    print(
        "%-16s %-6s %10s %16s %12s %12s"
        % ("family", "kind", "steps", "work", "findings", "seconds")
    )
    for (family, kind), v in sorted(lines.items()):
        print(
            "%-16s %-6s %10d %16d %12d %12.6f"
            % (family, kind, v[0], v[1], v[2], v[3])
        )
    print(
        "work of the calls per family: "
        + ", ".join("%s %d" % kv for kv in sorted(work.items()))
    )
    print(
        "instances without a level 1 trace: %s"
        % (", ".join(missing) or "none")
    )
    print("calls whose steps do not add up to the call: %d" % len(mismatches))
    for line in mismatches[:40]:
        print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
