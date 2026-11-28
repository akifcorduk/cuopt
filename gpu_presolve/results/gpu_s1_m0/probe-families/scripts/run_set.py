# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run gprs_presolve on every dump of a directory in one probe mode.

Usage: run_set.py --tool T --dumps DIR --out FILE.jsonl [--mode N] [--primal]
                  [--jobs J] [--only NAME[,NAME]] [--skip NAME[,NAME]]
                  [--kill-after SECONDS] [--resume]

The probe mode is the value of the environment variable GPRS_PROBE
(include/gprs/probe.hpp). One line of JSON per instance, in name order, with
what the comparison of two modes reads: status, sizes and hash of the reduced
model, rounds, fixed-point flag, calls, work, findings and records per family,
the probe counters (stopped and limited calls among them) and the seconds.
--resume keeps the lines of an existing output file and runs the rest, so that
a driver that is started again continues.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def reduce_report(name, report):
    """Return the compact record of one report of gprs_presolve."""
    rules = {}
    for rule, stats in report["rules"].items():
        if stats["calls"] or stats["findings"] or stats["rows_removed"]:
            rules[rule] = [
                stats["calls"],
                stats["work"],
                stats["findings"],
                stats["records"],
            ]
    counts = report.get("column_counts", {})
    return {
        "n": name,
        "status": report["status"],
        "orig": [
            report["original"]["rows"],
            report["original"]["cols"],
            report["original"]["nnz"],
        ],
        "red": [
            report["reduced"]["rows"],
            report["reduced"]["cols"],
            report["reduced"]["nnz"],
        ],
        "hash": report["hash"],
        "rounds": report["rounds"],
        "explicit_rounds": report["explicit"]["rounds"],
        "rebuilds": report["rebuilds"],
        "fixed_point": report["fixed_point"],
        "seconds": report["seconds"],
        "merges": report["parallel_rows"]["merges"],
        "subtractions": report["parallel_rows"]["subtractions"],
        "dual_findings": report["dual_findings"],
        "sub": {k: v for k, v in report["sub_rules"].items() if v},
        "saved_row_refused": report["columns"]["saved_row_refused"],
        "growth_refused": report["columns"]["growth_refused"],
        "passes": counts.get("passes", 0),
        "start": report["start"]["findings"],
        "rules": rules,
        "probe": report.get("probe", {}),
    }


def run_one(args, env, tmp, dump):
    """Run one instance and return its record."""
    name = dump.stem
    report = Path(tmp) / (name + ".json")
    command = [args.tool, str(dump), "--json", str(report)]
    if args.primal:
        command.append("--primal-only")
    try:
        done = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
            timeout=args.kill_after,
        )
    except subprocess.TimeoutExpired:
        return {"n": name, "error": "killed after %g s" % args.kill_after}
    if done.returncode != 0 or not report.is_file():
        text = done.stderr.decode(errors="replace")[-300:]
        return {
            "n": name,
            "error": "exit code %s: %s" % (done.returncode, text),
        }
    with open(report) as f:
        record = reduce_report(name, json.load(f))
    report.unlink()
    return record


def main():
    """Run the instances and write the records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--dumps", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", type=int, default=0)
    parser.add_argument("--primal", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--only")
    parser.add_argument("--skip")
    parser.add_argument("--kill-after", type=float, default=3600.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    dumps = sorted(Path(args.dumps).glob("*.csr"))
    if args.only:
        names = set(args.only.split(","))
        dumps = [d for d in dumps if d.stem in names]
    if args.skip:
        names = set(args.skip.split(","))
        dumps = [d for d in dumps if d.stem not in names]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    if args.resume and out.is_file():
        with open(out) as f:
            for line in f:
                record = json.loads(line)
                if "error" not in record:
                    records[record["n"]] = record
    todo = [d for d in dumps if d.stem not in records]
    env = dict(os.environ)
    env["GPRS_PROBE"] = str(args.mode)
    with tempfile.TemporaryDirectory() as tmp:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for record in pool.map(lambda d: run_one(args, env, tmp, d), todo):
                records[record["n"]] = record
                if args.resume:
                    with open(out, "a") as f:
                        f.write(
                            json.dumps(record, separators=(",", ":")) + "\n"
                        )
    part = out.with_suffix(".tmp")
    with open(part, "w") as f:
        for name in sorted(records):
            f.write(json.dumps(records[name], separators=(",", ":")) + "\n")
    part.rename(out)
    errors = [r for r in records.values() if "error" in r]
    for record in errors:
        print("%s: %s" % (record["n"], record["error"]))
    print("%s: %d instances, %d errors" % (out, len(records), len(errors)))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
