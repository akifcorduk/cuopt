# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seconds of crush and postsolve next to the presolve (milestone M0, AM-33 (g)).

Task "prototype-node" of the Stage 1 GPU plan. Runs tools/gprs_undo_time on
the dumps of a set: the presolve at the defaults (GPRS_BATCH unset), then the
crush of one point and the postsolve of the crushed point, five times each in
the process, for a synthetic point and for the best point of the solution
file of the instance where one exists ($DEPS/solutions_bench for the 240,
$DEPS/solutions for the testbed). One process at a time, passes over the set
(three on the 240 and the 31, two on the nine). One JSON line per run goes to
<out>/<set>.undo.jsonl.

    m0_pn_undo.py drive [--sets bench240,dev31,large9] [--budget 240]
    m0_pn_undo.py chunk --sets <set> [--budget 240]

chunk and drive work as in tools/m0_pn_time.py: chunk runs what is left until
the budget of seconds is used (exit code 3 when more is left), drive calls
chunk under the node lock with 20 s between two holds.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import m0_pn_time as base

PASSES = {"bench240": 3, "dev31": 3, "large9": 2}
SOLUTIONS = {
    "bench240": ["solutions_bench"],
    "dev31": ["solutions", "solutions_external"],
    "large9": ["solutions", "solutions_external"],
}
TOOL = "build/m0_%s/release/gprs_undo_time" % base.LABEL


def plan_of(set_name, only):
    """Return the runs of a set: (pass, instance)."""
    spec = base.SETS[set_name]
    entries, _ = base.entries_of(spec)
    names = [e["name"] for e in entries]
    if only:
        names = [n for n in names if n in only.split(",")]
    return [(p, n) for p in range(1, PASSES[set_name] + 1) for n in names]


def read_done(path):
    """Return the records of the file by (pass, instance)."""
    done = {}
    if path.is_file():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                done[(r["pass"], r["instance"])] = r
    return done


def chunk(args):
    """Run what fits into the budget. Return 0 when nothing is left, 3 otherwise."""
    out = (
        Path(args.out)
        if args.out
        else base.DEPS / "results" / "gpu_s1_m0" / base.LABEL / "undo"
    )
    out.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    begin = time.monotonic()
    ran = 0
    left = 0
    full = False
    for set_name in args.sets.split(","):
        spec = base.SETS[set_name]
        path = out / (set_name + ".undo.jsonl")
        done = read_done(path)
        others = {r.get("host") for r in done.values()} - {host}
        if others:
            aside = path.with_name(
                "%s.undo.%s.jsonl" % (set_name, sorted(others)[0])
            )
            os.replace(path, aside)
            base.say("records of another host: set aside as %s" % aside)
            done = {}
        expected = base.stored_seconds(spec)
        with tempfile.TemporaryDirectory() as tmp, open(path, "a") as f:
            for entry in plan_of(set_name, args.only):
                if entry in done:
                    continue
                p, instance = entry
                used = time.monotonic() - begin
                guess = expected.get(("engine", instance), 1.0) * 1.5 + 0.05
                if full or (ran > 0 and used + guess > args.budget):
                    full = True
                    left += 1
                    continue
                command = [
                    str(base.DEPS / TOOL),
                    str(base.DEPS / spec["dumps"] / (instance + ".csr")),
                ]
                for d in SOLUTIONS[set_name]:
                    solution = base.DEPS / d / (instance + ".gprssol")
                    if solution.is_file():
                        command += ["--solutions", str(solution)]
                report = os.path.join(tmp, "undo.json")
                command += ["--reps", "5", "--json", report]
                record = {
                    "set": set_name,
                    "pass": p,
                    "instance": instance,
                    "host": host,
                    "cpus": base.cpus(),
                    "load": list(os.getloadavg()),
                    "start": time.strftime("%FT%TZ", time.gmtime()),
                }
                start = time.monotonic()
                run = subprocess.run(
                    command,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    env=base.clean_env({}),
                )
                record["wall"] = time.monotonic() - start
                record["returncode"] = run.returncode
                if run.returncode == 0 and os.path.exists(report):
                    with open(report) as g:
                        record["report"] = json.load(g)
                    os.unlink(report)
                else:
                    record["error"] = run.stderr.decode(errors="replace")[
                        -400:
                    ]
                f.write(json.dumps(record) + "\n")
                f.flush()
                os.fsync(f.fileno())
                ran += 1
    base.say(
        "undo chunk: %d runs in %.0f s, %d left"
        % (ran, time.monotonic() - begin, left)
    )
    return 3 if left else 0


def drive(args):
    """Call chunk under the node lock until nothing is left."""
    command = [
        sys.executable,
        os.path.abspath(__file__),
        "chunk",
        "--sets",
        args.sets,
    ]
    command += ["--budget", str(args.budget)]
    for flag, value in (("--only", args.only), ("--out", args.out)):
        if value:
            command += [flag, value]
    if not args.no_lock:
        command = ["bash", base.LOCK, base.LABEL] + command
    failures = 0
    while True:
        code = subprocess.run(command).returncode
        if code == 0:
            base.say("undo drive: done")
            return 0
        if code != 3:
            failures += 1
            base.say("undo drive: chunk ended with exit code %d" % code)
            if failures >= 3:
                return 1
        time.sleep(args.pause)


def main():
    """Parse the command line and run the mode."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["drive", "chunk"])
    parser.add_argument("--sets", default="bench240,dev31,large9")
    parser.add_argument("--only")
    parser.add_argument("--out")
    parser.add_argument("--budget", type=float, default=240.0)
    parser.add_argument("--pause", type=float, default=20.0)
    parser.add_argument("--no-lock", action="store_true")
    args = parser.parse_args()
    return {"drive": drive, "chunk": chunk}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
