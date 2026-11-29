# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cap of explicit propagation steps under the batch order (branch m0b/batch-time).

The build m0b_cap (the family-probe engine with the scratch switch
GPRS_STEP_CAP: unset = 16 as in the engine, 0 = no cap) in the off position
(GPRS_PROBE unset, today's order) and in mode 239 (the complete batch form)
with the caps 16, 32, 64, 256 and none.

    m0b_cap.py probe    [--jobs 6]   untimed: the four named instances, every mode and cap once,
                                     and gprs_strength for O(cap) against B(cap), O(16) against
                                     B(cap) and O(16) against O(cap)
    m0b_cap.py sweep    [--jobs 12] [--set dev31|large9]
                                     untimed: the 240 (or another set), every mode and cap once
    m0b_cap.py differ   --set <set>  untimed: gprs_strength, O against B (cap 16), on the
                                     instances of the set whose hashes differ in the check pass
    m0b_cap.py time     [--until HH:MM]  timed, one process at a time under the node lock:
                                     the four instances, every mode and cap, three runs
    m0b_cap.py timed-runs            (what time calls under the lock)
    m0b_cap.py all                   probe, sweep, time

Records: $DEPS/results/gpu_s1_m0b/cap/{probe,sweep,time}.runs.jsonl (one line per run, the
whole report) and strength.jsonl (one line of gprs_strength per comparison).
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import m0b_time

DEPS = m0b_time.DEPS
OUT = DEPS / "results" / "gpu_s1_m0b" / "cap"
TOOL = DEPS / "build" / "m0b_cap" / "release" / "gprs_presolve"
STRENGTH = DEPS / "build" / "m0b_cap" / "release" / "gprs_strength"
CAPS = [16, 32, 64, 256, 0]
MODES = [("O", 0), ("B", 239)]
NAMED = ["neos-1122047", "supportcase12", "unitcal_7", "dlr2"]
DUMP_DIRS = ["csr_dumps_bench", "csr_dumps_dev", "csr_dumps"]
KILL_AFTER = 1200.0


def dump_of(name):
    """Return the dump of an instance."""
    for d in DUMP_DIRS:
        path = DEPS / d / (name + ".csr")
        if path.exists():
            return str(path)
    raise SystemExit("no dump of " + name)


def env_of(mode, cap):
    """Return the switches of a run."""
    env = {"GPRS_STEP_CAP": str(cap)}
    if mode:
        env["GPRS_PROBE"] = str(mode)
    return env


def read_keys(path, fields):
    """Return the keys of the records of a file that have no error."""
    done = set()
    if path.is_file():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "error" not in r:
                    done.add(tuple(r[k] for k in fields))
    return done


def one_run(instance, side, mode, cap, rep):
    """Run the engine once and return the record."""
    record = {
        "instance": instance,
        "side": side,
        "mode": mode,
        "cap": cap,
        "rep": rep,
        "node": os.environ.get("M0B_NODE", ""),
        "host": socket.gethostname(),
        "load": list(os.getloadavg()),
        "start": time.strftime("%FT%TZ", time.gmtime()),
    }
    m0b_time.ENGINE_KILL_AFTER = KILL_AFTER
    with tempfile.TemporaryDirectory() as tmp:
        record.update(
            m0b_time.run_engine(
                tmp, str(TOOL), env_of(mode, cap), dump_of(instance)
            )
        )
    return record


def run_many(path, todo, jobs):
    """Run the list (instance, side, mode, cap, rep) and append the records."""
    lock = threading.Lock()
    with open(path, "a") as f:

        def one(entry):
            record = one_run(*entry)
            with lock:
                f.write(json.dumps(record) + "\n")
                f.flush()
                m0b_time.append_compact(path, record)
            return "error" in record

        with ThreadPoolExecutor(jobs) as pool:
            return sum(pool.map(one, todo))


def strength_run(instance, mode_a, cap_a, mode_b, cap_b):
    """Run gprs_strength once and return its line as a dictionary."""
    command = [
        str(STRENGTH),
        dump_of(instance),
        "--base",
        str(mode_a),
        "--mode",
        str(mode_b),
        "--cap-a",
        str(cap_a),
        "--cap-b",
        str(cap_b),
    ]
    record = {
        "instance": instance,
        "mode_a": mode_a,
        "cap_a": cap_a,
        "mode_b": mode_b,
        "cap_b": cap_b,
    }
    try:
        done = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=m0b_time.clean_env({}),
            timeout=2 * KILL_AFTER,
        )
    except subprocess.TimeoutExpired:
        record["error"] = "killed"
        return record
    if done.returncode != 0:
        record["error"] = done.stderr.decode(errors="replace")[-300:]
        return record
    record["strength"] = json.loads(done.stdout.decode())
    return record


def probe(args):
    """The four instances, every mode and cap once, and the strength comparisons."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "probe.runs.jsonl"
    done = read_keys(path, ("instance", "side", "cap", "rep"))
    todo = [
        (n, side, mode, cap, 0)
        for n in NAMED
        for side, mode in MODES
        for cap in CAPS
        if (n, side, cap, 0) not in done
    ]
    m0b_time.say("cap probe: %d runs, %d jobs" % (len(todo), args.jobs))
    errors = run_many(path, todo, args.jobs)
    spath = OUT / "strength.jsonl"
    sdone = read_keys(spath, ("instance", "mode_a", "cap_a", "mode_b", "cap_b"))
    pairs = []
    for n in NAMED:
        for cap in CAPS:
            pairs.append((n, 0, cap, 239, cap))
            if cap != 16:
                pairs.append((n, 0, 16, 239, cap))
                pairs.append((n, 0, 16, 0, cap))
                pairs.append((n, 239, 16, 239, cap))
    pairs = [p for p in pairs if p not in sdone]
    m0b_time.say("cap probe: %d strength comparisons" % len(pairs))
    lock = threading.Lock()
    with open(spath, "a") as f:

        def one(pair):
            record = strength_run(*pair)
            with lock:
                f.write(json.dumps(record) + "\n")
                f.flush()
            return "error" in record

        with ThreadPoolExecutor(args.jobs) as pool:
            errors += sum(pool.map(one, pairs))
    m0b_time.say("cap probe: done, %d errors" % errors)
    return 1 if errors else 0


def sweep(args):
    """A set (default the 240) with every mode and cap, once, untimed."""
    OUT.mkdir(parents=True, exist_ok=True)
    name = "sweep" if args.set == "bench240" else "sweep_" + args.set
    path = OUT / (name + ".runs.jsonl")
    done = read_keys(path, ("instance", "side", "cap", "rep"))
    entries, _ = m0b_time.entries_of(m0b_time.SETS[args.set])
    todo = [
        (e["name"], side, mode, cap, 0)
        for cap in CAPS
        for side, mode in MODES
        for e in entries
        if (e["name"], side, cap, 0) not in done
    ]
    m0b_time.say("cap sweep %s: %d runs, %d jobs" % (args.set, len(todo), args.jobs))
    errors = run_many(path, todo, args.jobs)
    m0b_time.say("cap sweep: done, %d errors" % errors)
    return 1 if errors else 0


def differ(args):
    """gprs_strength, O against B at cap 16, on the instances of a set whose hashes differ."""
    OUT.mkdir(parents=True, exist_ok=True)
    spec = m0b_time.SETS[args.set]
    check = DEPS / "results" / "gpu_s1_m0b" / "check" / (args.set + ".runs.jsonl")
    hashes = {}
    with open(check) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "report" in r and r["side"] in ("O", "B"):
                hashes.setdefault(r["instance"], {})[r["side"]] = r["report"]["hash"]
    names = [n for n, h in hashes.items() if len(h) == 2 and h["O"] != h["B"]]
    path = OUT / ("differ_%s.jsonl" % args.set)
    done = read_keys(path, ("instance", "mode_a", "cap_a", "mode_b", "cap_b"))
    pairs = [(n, 0, 16, 239, 16) for n in names if (n, 0, 16, 239, 16) not in done]
    m0b_time.say(
        "strength of the %d instances of %s whose hashes differ: %d runs, %d jobs"
        % (len(names), args.set, len(pairs), args.jobs)
    )
    global DUMP_DIRS
    DUMP_DIRS = [spec["dumps"]]
    lock = threading.Lock()
    errors = 0
    with open(path, "a") as f:

        def one(pair):
            record = strength_run(*pair)
            record["set"] = args.set
            with lock:
                f.write(json.dumps(record) + "\n")
                f.flush()
            return "error" in record

        with ThreadPoolExecutor(args.jobs) as pool:
            errors = sum(pool.map(one, pairs))
    m0b_time.say("strength %s: done, %d errors" % (args.set, errors))
    return 1 if errors else 0


def timed_runs(args):
    """Three runs of every mode and cap on the four instances, one process at a time."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "time.runs.jsonl"
    done = read_keys(path, ("instance", "side", "cap", "rep"))
    todo = [
        (n, side, mode, cap, rep)
        for rep in (1, 2, 3)
        for n in NAMED
        for cap in CAPS
        for side, mode in MODES
        if (n, side, cap, rep) not in done
    ]
    m0b_time.say(
        "cap time: %d runs, load %.2f %.2f %.2f"
        % ((len(todo),) + os.getloadavg())
    )
    with open(path, "a") as f:
        for entry in todo:
            if m0b_time.past(args.until):
                m0b_time.say("cap time: the deadline has passed")
                return 4
            record = one_run(*entry)
            f.write(json.dumps(record) + "\n")
            f.flush()
            m0b_time.append_compact(path, record)
    m0b_time.say("cap time: done, load %.2f %.2f %.2f" % os.getloadavg())
    return 0


def timed(args):
    """Call timed-runs under the node lock."""
    command = [
        "bash",
        m0b_time.LOCK,
        m0b_time.LABEL + "-cap",
        sys.executable,
        os.path.abspath(__file__),
        "timed-runs",
    ]
    if args.until:
        command += ["--until", args.until]
    return subprocess.run(command).returncode


def main():
    """Parse the command line and run the mode."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "mode", choices=["probe", "sweep", "differ", "time", "timed-runs", "all"]
    )
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--set", default="bench240", help="of the mode sweep")
    parser.add_argument("--until")
    args = parser.parse_args()
    if args.mode == "all":
        return probe(args) or sweep(args) or timed(args)
    modes = {
        "probe": probe,
        "sweep": sweep,
        "differ": differ,
        "time": timed,
        "timed-runs": timed_runs,
    }
    return modes[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
