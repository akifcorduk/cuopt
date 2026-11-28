# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run gprs_presolve on every dump of a directory in one position of GPRS_BATCH.

Milestone M0 of the Stage 1 GPU plan (scratch). One report per dump goes to
--out, and a table of what a comparison needs (status, hash, sizes, rounds,
calls, work and findings per family, the counters of the prototype, seconds)
to --table. The dumps run smallest first, --jobs at a time. With --mode unset
the variable is removed from the environment of the tool: the position off.

    m0_proto_run.py --tool build/gprs_presolve --dumps <dir> --out <dir> \
        --table <file.csv> [--mode 7] [--jobs 3] [--only a,b] [--passes 1]

With --passes N every dump is run N times and the table holds the smallest
seconds (hash and counts of the passes must agree).
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FAMILIES = (
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "simple_probing",
    "singleton_cols",
    "dual_cols",
    "parallel_cols",
)
COUNTS = ("calls", "work", "findings", "records")
PROTO = ("calls", "rounds", "max_rounds", "visits", "rounds_small")


def columns():
    """Return the column names of the table."""
    names = [
        "name",
        "status",
        "hash",
        "rows",
        "cols",
        "nnz",
        "rounds",
        "rebuilds",
        "fixed_point",
        "seconds",
    ]
    for family in FAMILIES:
        names += ["%s_%s" % (family, c) for c in COUNTS]
        names.append("%s_seconds" % family)
    names += ["mode", "kept_givers", "crossings_cut"]
    for family in FAMILIES[:2]:
        names += ["proto_%s_%s" % (family, c) for c in PROTO]
    return names


def table_row(name, report):
    """Return the table row of a gprs_presolve report or a summary row."""
    row = {
        "name": name,
        "status": report["status"],
        "hash": report["hash"],
        "rows": report["reduced"]["rows"],
        "cols": report["reduced"]["cols"],
        "nnz": report["reduced"]["nnz"],
        "rounds": report["rounds"],
        "rebuilds": report["rebuilds"],
        "fixed_point": int(report.get("fixed_point", False)),
        "seconds": report["seconds"],
    }
    for family in FAMILIES:
        stats = report["rules"][family]
        for c in COUNTS:
            row["%s_%s" % (family, c)] = stats[c]
        row["%s_seconds" % family] = stats["seconds"]
    proto = report.get("proto")
    row["mode"] = proto["mode"] if proto else ""
    row["kept_givers"] = proto.get("kept_givers", "") if proto else ""
    row["crossings_cut"] = proto.get("crossings_cut", "") if proto else ""
    for family in FAMILIES[:2]:
        for c in PROTO:
            row["proto_%s_%s" % (family, c)] = (
                proto[family][c] if proto else ""
            )
    return row


def main():
    """Run the dumps and write the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--dumps", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--mode")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--only")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("GPRS_BATCH", None)
    if args.mode is not None:
        env["GPRS_BATCH"] = args.mode
    dumps = sorted(
        Path(args.dumps).glob("*.csr"), key=lambda p: p.stat().st_size
    )
    if args.only:
        wanted = set(args.only.split(","))
        dumps = [d for d in dumps if d.stem in wanted]

    def run(job):
        dump, rep = job
        report = out / ("%s.rep%d.json" % (dump.stem, rep))
        done = subprocess.run(
            [args.tool, str(dump), "--json", str(report)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if done.returncode != 0:
            return "%s: exit code %d %s" % (
                dump.stem,
                done.returncode,
                done.stderr[-300:],
            )
        return None

    failures = []
    for rep in range(args.passes):
        with ThreadPoolExecutor(args.jobs) as pool:
            failures += [
                f for f in pool.map(run, [(d, rep) for d in dumps]) if f
            ]
    for failure in failures:
        print("FAILED", failure)

    rows = []
    for dump in dumps:
        reports = []
        for rep in range(args.passes):
            path = out / ("%s.rep%d.json" % (dump.stem, rep))
            if path.is_file():
                with open(path) as f:
                    reports.append(table_row(dump.stem, json.load(f)))
        if not reports:
            continue
        best = min(reports, key=lambda r: r["seconds"])
        for other in reports:
            for key, value in other.items():
                if "seconds" not in key and value != best[key]:
                    failures.append(
                        "%s: %s differs between passes" % (dump.stem, key)
                    )
        rows.append(best)
    with open(args.table, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "mode %s: %d dumps, %d reports, %d failures"
        % (args.mode, len(dumps), len(rows), len(failures))
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
