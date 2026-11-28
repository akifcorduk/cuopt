# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": run gprs_presolve in several modes.

A mode is a name and the environment variables of the probe switches
(include/gprs/probe.hpp), written NAME or NAME:VAR=value,VAR=value. The mode
"base" sets none. A mode can name another binary with TOOL=<path>.

Every pass runs the modes one after the other over the whole instance set
(base, new, ..., then the next pass), so the sides of a timed comparison
alternate. A run that has a report is skipped, so a start after a lost node
or a killed job continues. Reports go to <out>/<mode>/pass<p>/<name>.json,
a run that ended without one leaves <name>.err with the reason.

The instance set is every *.csr of the dump directories, or the names of a
testbed set (--testbed and --set, as tools/run_engine.py).
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def parse_args():
    """Return the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--dumps", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", action="append", required=True)
    parser.add_argument("--testbed")
    parser.add_argument(
        "--set", choices=["dev", "large", "status", "all"], default="all"
    )
    parser.add_argument("--only")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--first-pass", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--interleave", action="store_true")
    return parser.parse_args()


def instance_names(args):
    """Return the names of the instances to run."""
    if args.testbed:
        with open(args.testbed) as f:
            testbed = json.load(f)
        main = testbed["main"]
        sets = {
            "dev": [e for e in main if e["where"] == "dev"],
            "large": [e for e in main if e["where"] == "dev-large"],
            "status": testbed["status"],
            "all": main + testbed["status"],
        }
        names = [e["name"] for e in sets[args.set]]
    else:
        names = sorted(
            {p.stem for d in args.dumps for p in Path(d).glob("*.csr")}
        )
    if args.only:
        only = set(args.only.split(","))
        names = [n for n in names if n in only]
    return names


def find_dump(name, dirs):
    """Return the dump file of the instance, or None."""
    for d in dirs:
        path = Path(d) / (name + ".csr")
        if path.is_file():
            return path
    return None


def parse_mode(text, tool):
    """Return (name, environment additions, tool) of a mode."""
    name, _, rest = text.partition(":")
    env = {}
    for item in filter(None, rest.split(",")):
        key, _, value = item.partition("=")
        if key == "TOOL":
            tool = value
        else:
            env[key] = value
    return name, env, tool


def run_one(args, mode, env_add, tool, pass_index, name):
    """Run one instance in one mode and leave its report or its error."""
    out = Path(args.out) / mode / ("pass%d" % pass_index)
    report = out / (name + ".json")
    error = out / (name + ".err")
    if report.is_file() and report.stat().st_size > 0:
        return "skipped"
    dump = find_dump(name, args.dumps)
    if dump is None:
        error.write_text("no dump\n")
        return "no dump"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPRS_")}
    env.update(env_add)
    error.unlink(missing_ok=True)
    start = time.time()
    try:
        done = subprocess.run(
            [tool, str(dump), "--json", str(report)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=args.timeout,
        )
    except subprocess.TimeoutExpired:
        report.unlink(missing_ok=True)
        error.write_text("killed after %g s\n" % args.timeout)
        return "timeout"
    if done.returncode != 0 or not report.is_file():
        report.unlink(missing_ok=True)
        tail = done.stderr.decode(errors="replace")[-2000:]
        error.write_text("exit code %s\n%s" % (done.returncode, tail))
        return "exit %s" % done.returncode
    with open(report) as f:
        data = json.load(f)
    data["wall_seconds"] = time.time() - start
    data["load_average"] = list(os.getloadavg())
    data["host"] = platform.node()
    tmp = report.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f)
    tmp.rename(report)
    return "ok"


def main():
    """Run the passes."""
    args = parse_args()
    names = instance_names(args)
    modes = [parse_mode(m, args.tool) for m in args.mode]
    failures = 0
    if args.interleave:
        # Every instance is run by every mode before the next instance, one process at a
        # time; the order of the modes turns by one with every pass. The runs of one
        # instance then see the same load, whatever the load does during the pass.
        for pass_index in range(
            args.first_pass, args.first_pass + args.passes
        ):
            turn = pass_index % len(modes)
            start = time.time()
            for mode, _, _ in modes:
                out = Path(args.out) / mode / ("pass%d" % pass_index)
                out.mkdir(parents=True, exist_ok=True)
            bad = 0
            for name in names:
                for mode, env_add, tool in modes[turn:] + modes[:turn]:
                    result = run_one(
                        args, mode, env_add, tool, pass_index, name
                    )
                    bad += result not in ("ok", "skipped")
            failures += bad
            print(
                "%s pass %d interleaved: %d instances, %d modes, %d failed, %.1f s, load %s"
                % (
                    time.strftime("%F %T"),
                    pass_index,
                    len(names),
                    len(modes),
                    bad,
                    time.time() - start,
                    "%.2f %.2f %.2f" % os.getloadavg(),
                ),
                flush=True,
            )
        print("done, %d failures" % failures, flush=True)
        return 0
    for pass_index in range(args.first_pass, args.first_pass + args.passes):
        for mode, env_add, tool in modes:
            out = Path(args.out) / mode / ("pass%d" % pass_index)
            out.mkdir(parents=True, exist_ok=True)
            start = time.time()
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                results = list(
                    pool.map(
                        lambda n: run_one(
                            args, mode, env_add, tool, pass_index, n
                        ),
                        names,
                    )
                )
            bad = [
                (n, r)
                for n, r in zip(names, results)
                if r not in ("ok", "skipped")
            ]
            failures += len(bad)
            print(
                "%s pass %d mode %s: %d instances, %d skipped, %d failed %s, "
                "%.1f s, load %s"
                % (
                    time.strftime("%F %T"),
                    pass_index,
                    mode,
                    len(names),
                    results.count("skipped"),
                    len(bad),
                    bad[:8],
                    time.time() - start,
                    "%.2f %.2f %.2f" % os.getloadavg(),
                ),
                flush=True,
            )
    print("done, %d failures" % failures, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
