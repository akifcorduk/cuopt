# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clause 1 of the gate of M2 of the GPU plan: every state array bit-equal, host and device.

    m2_arrays.py --tool <gprs_state_compare> --dumps <directory> [--testbed <list>]
                 --set all|dev|large|status --paths pinned,managed [--runs 3] [--jobs 4]
                 --out <directory> [--only a,b] [--tool-arg <argument>]... [--min-arrays 45]

Runs the comparison tool of the device project on every instance of the set, --runs times per
memory path (M2 spec, section 6.2):

    gprs_state_compare <model.csr> --memory-path <path> --json <file> [tool arguments]

The tool builds the state on the host and through the device, compares them array by array
and writes one JSON object. Read of it: "equal" (true or false), "built_by" (who built the
second state: "device"), "arrays_compared" (a count), "differ" (the arrays that differ: names,
or objects with "array", "different", "first"), "nan" (a count), "guard_changed" (true or
false). Its exit code is 0 when the states are equal and the device built the second one.

A run counts as equal only when the exit code is 0, "equal" is true, "differ" is empty, "nan"
is 0, "guard_changed" is false, "built_by" is "device", the memory path that the report names
("path", or "memory_path") is the one that was asked, and at least --min-arrays arrays were
compared (the state has 45 arrays beside the lists), so that a tool that compared nothing, a
state that the host built after a fallback, or a run on the other memory path cannot pass.

Prints per memory path one line: instances, runs, arrays compared, arrays that differ, NaN,
guard words changed, states not built by the device, instances not run; then the runs that
are not equal. Writes <out>/summary.json with the identity of the run (host, GPU, CPUs,
commit, checksum of the tool) and every run. Exit code 1 unless every instance was run --runs
times on every path and every run is equal. The seconds are not used.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import m2_common
import run_engine


def run_one(args, entry, path, run, out):
    """Run the tool once; return the row of the run."""
    name = entry["name"]
    row = {"name": name, "path": path, "run": run}
    dump = run_engine.find_dump(name, args.dumps)
    if dump is None:
        row["error"] = "no dump"
        return row
    report = out / ("%s.%s.run%d.json" % (name, path, run))
    report.unlink(missing_ok=True)
    command = [
        args.tool,
        str(dump),
        "--memory-path",
        path,
        "--json",
        str(report),
    ] + args.tool_arg
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=args.kill_after
        )
        row["exit_code"] = done.returncode
        tail = (done.stderr or "").strip()[-300:]
    except subprocess.TimeoutExpired:
        row["error"] = "killed after %g s" % args.kill_after
        return row
    except OSError as failure:
        row["error"] = str(failure)
        return row
    if not report.is_file():
        row["error"] = "no report (exit code %d%s)" % (
            done.returncode,
            ": " + tail if tail else "",
        )
        return row
    try:
        with open(report) as f:
            result = json.load(f)
    except ValueError:
        row["error"] = "the report is not JSON"
        return row
    differ = result.get("differ")
    row.update(
        {
            "equal": result.get("equal"),
            "ran_on": result.get("path", result.get("memory_path")),
            "built_by": result.get("built_by"),
            "arrays_compared": result.get("arrays_compared"),
            "differ": differ if isinstance(differ, list) else None,
            "nan": result.get("nan"),
            "guard_changed": result.get("guard_changed"),
        }
    )
    return row


def verdict(row, min_arrays):
    """Return why a run is not equal, or None."""
    if "error" in row:
        return row["error"]
    reasons = []
    if row["exit_code"] != 0:
        reasons.append("exit code %s" % row["exit_code"])
    if row["equal"] is not True:
        reasons.append("equal is %s" % json.dumps(row["equal"]))
    if row["differ"] is None:
        reasons.append("no list of differing arrays")
    elif row["differ"]:
        names = [
            d.get("array", "?") if isinstance(d, dict) else str(d)
            for d in row["differ"]
        ]
        reasons.append("differ: %s" % ", ".join(names[:6]))
    if row["nan"] != 0:
        reasons.append("NaN: %s" % json.dumps(row["nan"]))
    if row["guard_changed"] is not False:
        reasons.append(
            "guard_changed is %s" % json.dumps(row["guard_changed"])
        )
    if row["built_by"] != "device":
        reasons.append("built by %s" % row["built_by"])
    if row["ran_on"] != row["path"]:
        reasons.append(
            "ran on the memory path %s, not on %s"
            % (json.dumps(row["ran_on"]), row["path"])
        )
    if (
        not isinstance(row["arrays_compared"], int)
        or row["arrays_compared"] < min_arrays
    ):
        reasons.append("%s arrays compared" % row["arrays_compared"])
    return "; ".join(reasons) or None


def main():
    """Run the comparisons and print the line of every path; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tool", required=True)
    parser.add_argument("--dumps", action="append", required=True)
    parser.add_argument(
        "--testbed",
        default=str(m2_common.PROJECT_DIR / "testbed" / "testbed.json"),
    )
    parser.add_argument(
        "--set", choices=["dev", "large", "status", "all"], default="dev"
    )
    parser.add_argument("--paths", default="pinned,managed")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", required=True)
    parser.add_argument("--only")
    parser.add_argument("--tool-arg", action="append", default=[])
    parser.add_argument("--min-arrays", type=int, default=45)
    parser.add_argument("--kill-after", type=float, default=3600.0)
    args = parser.parse_args()
    with open(args.testbed) as f:
        entries = run_engine.select(json.load(f), args.set, args.only)
    if not entries or args.runs < 1:
        sys.exit("no instance in the set, or no run asked")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").unlink(missing_ok=True)
    identity = m2_common.tool_identity(args.tool)
    if identity["tool_checksum"] is None:
        sys.exit("cannot read the tool %s" % args.tool)
    paths = args.paths.split(",")
    rows = []
    for run in range(args.runs):
        for path in paths:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                rows += list(
                    pool.map(
                        lambda e: run_one(args, e, path, run, out), entries
                    )
                )
    failures = 0
    for path in paths:
        mine = [r for r in rows if r["path"] == path]
        ran = [r for r in mine if "error" not in r]
        not_run = len(entries) - len({r["name"] for r in ran})
        short = sum(
            1
            for e in entries
            if sum(1 for r in ran if r["name"] == e["name"]) < args.runs
        )

        def count(key):
            return sum(r[key] for r in ran if isinstance(r[key], int))

        bad = [(r, verdict(r, args.min_arrays)) for r in mine]
        bad = [(r, why) for r, why in bad if why]
        print(
            "%s %s: %d instances, %d runs, %d arrays compared, %d arrays that differ, %d NaN, "
            "%d guard words changed, %d states not built by the device, %d instances not run "
            "(%d without all %d runs)"
            % (
                args.set,
                path,
                len(entries),
                len(ran),
                count("arrays_compared"),
                sum(len(r["differ"] or []) for r in ran),
                count("nan"),
                sum(1 for r in ran if r["guard_changed"] is not False),
                sum(1 for r in ran if r["built_by"] != "device"),
                not_run,
                short,
                args.runs,
            )
        )
        for r, why in bad[:20]:
            print("  %s run %d: %s" % (r["name"], r["run"], why))
        if len(bad) > 20:
            print("  and %d more" % (len(bad) - 20))
        failures += len(bad) + short
    summary = {
        "identity": identity,
        "tool_args": args.tool_arg,
        "set": args.set,
        "paths": paths,
        "runs": args.runs,
        "jobs": args.jobs,
        "failures": failures,
        "rows": rows,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(
        "clause 1 on this set: %s"
        % ("holds" if failures == 0 else "DOES NOT HOLD")
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
