# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Timed runs of milestone M0 of the Stage 1 GPU plan, task "prototype-node".

The engine of the project branch, the prototype branch with its switch off and
in two batch positions, and HiGHS, in alternating passes on one machine
(amendment AM-33 (c)). One process at a time. Everything one run reports is
kept: one JSON line per run in <out>/<set>.runs.jsonl.

    m0_pn_time.py drive --set <set> [--only a,b] [--budget 240]
    m0_pn_time.py chunk --set <set> [--only a,b] [--budget 240]
    m0_pn_time.py plan  --set <set>

chunk runs the runs of the set that are not in the file yet, in the order of
the plan, until the budget of seconds is used (a run is started only when its
expected seconds, from the stored runs of the repository, fit; the first run
of a chunk always starts). Exit code 0: nothing is left; 3: more is left.
drive calls chunk under the node lock (tools/with_node_lock.sh) until nothing
is left, with 20 s between two holds of the lock, so a hold stays short and
other works get the lock in between. Restartable at every run. plan prints
the runs that are left.

Sides of the engine (--set decides the passes):
    base    the release build of the project branch (build/s1c_m1sw)
    off     the release build of the prototype branch, GPRS_BATCH unset
    b7      that build with GPRS_BATCH=7, the batch rounds as the design round
            measured them
    b31     that build with GPRS_BATCH=31, with amendments AM-1 and AM-2
    s0, s7  a copy of the release build of the task "prototype" at its commit
            7b0660504, which moved the batch rounds into source files of their
            own (results/gpu_s1_m0/prototype-node/bin/gprs_presolve_split on the
            scratch), with GPRS_BATCH unset and 7: the position off of the
            build above is slower than the project branch in propagation, and
            these two sides show the batch rounds without that
The set bench240x takes the batch position apart on the 240: base, b4 (GPRS_BATCH=4,
the ascending lists alone), b3 (the batch rounds without them) and b7.
In every pass each instance is run by every side before the next instance;
the order of the sides turns by one with every pass.

Sides of HiGHS, timed in the same passes on the same machine (seconds of
another machine are never used for a ratio):
    h1      the HiGHS Stage 1 reference of the time rule: build diag2 with
            the switch set of baseline/stage1_timing_runs.sh
    hs      stock HiGHS (build baseline_stock), its whole presolve, with a
            time limit: a run that reaches the limit says only that HiGHS
            takes longer than the limit
h1 runs in the first three passes. hs runs in the first pass and again in
passes two and three where its first run took less than 2 s. On the nine
instances above 1e7 nonzeros both run once, after the engine passes; hs is
left out on three of them (SETS, hs_skip). The limit of HiGHS also ends its
reading of the MPS file, so an instance whose file takes longer than the
limit has a longer one (SETS, hs_limit).

A record holds the host name, the CPUs and the load average at the start of
the run. A file that holds records of another host is set aside
(<set>.runs.<host>.jsonl) and the set starts again: a series is of one
machine.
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

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEPS = Path(
    os.environ.get("M0_DEPS", "/home/scratch.acoerduek_sw/gpu_presolve_deps")
)
LABEL = "prototype-node"
LOCK = "/home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh"
STAGE1_OFF = (
    "probing,enumeration,clique_substitutions,clique_merging,implied_integers,"
    "aggregator,sparsify,fourier_motzkin,strengthen_inequalities,"
    "dominated_columns,parallel_columns,simple_probing,"
    "dual_fixing_substitution,implied_equations,implied_integer_conversion"
)
ENGINE_SIDES = [
    ("base", "build/s1c_m1sw/release/gprs_presolve", {}),
    ("off", "build/m0_%s/release/gprs_presolve" % LABEL, {}),
    ("b7", "build/m0_%s/release/gprs_presolve" % LABEL, {"GPRS_BATCH": "7"}),
    ("b31", "build/m0_%s/release/gprs_presolve" % LABEL, {"GPRS_BATCH": "31"}),
    ("s0", "results/gpu_s1_m0/%s/bin/gprs_presolve_split" % LABEL, {}),
    (
        "s7",
        "results/gpu_s1_m0/%s/bin/gprs_presolve_split" % LABEL,
        {"GPRS_BATCH": "7"},
    ),
]
# Sides of the sets that take the batch position apart (bench240x): the ascending lists alone
# (bit 4) and the batch rounds without them (bits 1 and 2).
EXTRA_SIDES = [
    ("b4", "build/m0_%s/release/gprs_presolve" % LABEL, {"GPRS_BATCH": "4"}),
    ("b3", "build/m0_%s/release/gprs_presolve" % LABEL, {"GPRS_BATCH": "3"}),
]
HIGHS_SIDES = {
    "h1": {
        "tool": "build/baseline_diag2/baseline_tool",
        "env": {"HIGHS_DIAG_OFF": STAGE1_OFF},
        "args": ["--presolve-rule-off", "9175456"],
    },
    "hs": {
        "tool": "build/baseline_stock/baseline_tool",
        "env": {},
        "args": [],
    },
}
# passes: of the engine sides. highs: side -> (passes, time limit, repeat only
# below this many seconds of the first run). highs_last: HiGHS after the engine.
SETS = {
    "bench240": {
        "testbed": "benchmark240.json",
        "groups": ("main", "status"),
        "where": None,
        "dumps": "csr_dumps_bench",
        "passes": 5,
        "highs": {"h1": (3, 900.0, None), "hs": (3, 10.0, 2.0)},
        # Reading square47.mps takes longer than 10 s, and the limit ends the reading too.
        "hs_limit": {"square47": 60.0},
        "highs_last": False,
        "stored": ["results/bench240/s1c_m1sw/release_all/summary.json"],
        "stored_highs": {
            "h1": "results/bench240/highs_stage1c/summary.json",
            "hs": "results/bench240/highs_stock/summary.json",
        },
    },
    "dev31": {
        "testbed": "testbed.json",
        "groups": ("main",),
        "where": "dev",
        "dumps": "csr_dumps_dev",
        "passes": 5,
        "highs": {"h1": (3, 900.0, None), "hs": (3, 10.0, 2.0)},
        "highs_last": False,
        "stored": ["results/stage1/host/s1c_m1sw/release_dev/summary.json"],
        "stored_highs": {
            "h1": "results/stage1/refs/stage1c",
            "hs": "results/stage0/stock",
        },
    },
    "bench240x": {
        "testbed": "benchmark240.json",
        "groups": ("main", "status"),
        "where": None,
        "dumps": "csr_dumps_bench",
        "passes": 5,
        "sides": ("base", "b4", "b3", "b7"),
        "highs": {},
        "highs_last": False,
        "stored": ["results/bench240/s1c_m1sw/release_all/summary.json"],
        "stored_highs": {},
    },
    "status4": {
        "testbed": "testbed.json",
        "groups": ("status",),
        "where": None,
        "dumps": "csr_dumps_dev",
        "passes": 1,
        "highs": {},
        "highs_last": False,
        "stored": ["results/stage1/host/s1c_m1sw/assert_status/summary.json"],
        "stored_highs": {},
    },
    "large9": {
        "testbed": "testbed.json",
        "groups": ("main",),
        "where": "dev-large",
        "dumps": "csr_dumps",
        "passes": 2,
        "highs": {"h1": (1, 3600.0, None), "hs": (1, 60.0, None)},
        # The limit of HiGHS also ends its reading of the MPS file, which takes up to two
        # minutes here: a longer limit where the file needs it, and no stock run on the three
        # instances whose file alone takes more than 100 s (one hold of the lock would be
        # six minutes for a run that can only say "longer than the limit").
        "hs_limit": {"neos-4332810-sesia": 200.0, "t11nonreg": 100.0},
        "hs_skip": ("dlr2", "hawaiiv10-130", "neos-4535459-waipa"),
        "highs_last": True,
        "stored": ["results/stage1/host/s1c_m1sw/release_large/summary.json"],
        "stored_highs": {
            "h1": "results/stage1/refs/stage1c_large",
            "hs": "results/stage0/stock_large",
        },
    },
}


def cpus():
    """Return the CPUs this process may run on (nproc), not those of the host."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()


def say(text):
    """Print a line with the time."""
    print("%s %s" % (time.strftime("%FT%TZ", time.gmtime()), text), flush=True)


def entries_of(spec):
    """Return the testbed entries of a set."""
    with open(PROJECT_DIR / "testbed" / spec["testbed"]) as f:
        testbed = json.load(f)
    entries = []
    for group in spec["groups"]:
        for e in testbed[group]:
            if spec["where"] is None or e.get("where") == spec["where"]:
                entries.append(e)
    dirs = [testbed["dataset_dir"]]
    extra = testbed.get("extra_dataset_dirs") or []
    if isinstance(extra, list):
        dirs += extra
    return entries, dirs


def find_mps(dirs, name):
    """Return the MPS file of an instance, or None."""
    for d in dirs:
        for suffix in (".mps", ".mps.gz"):
            path = Path(d) / (name + suffix)
            if path.exists():
                return str(path)
    return None


def stored_seconds(spec):
    """Return the expected seconds of the runs, from the stored results."""
    expected = {}
    for rel in spec["stored"]:
        path = PROJECT_DIR / rel
        if not path.is_file():
            continue
        with open(path) as f:
            for row in json.load(f)["instances"]:
                wall = (row.get("runs") or [{}])[0].get("wall_seconds")
                expected[("engine", row["name"])] = (
                    wall or row["seconds"] * 1.3
                )
    for side, rel in spec["stored_highs"].items():
        path = PROJECT_DIR / rel
        if path.is_file():
            with open(path) as f:
                for row in json.load(f)["instances"]:
                    expected[(side, row["name"])] = (
                        row.get("presolve_seconds") or 0.0,
                        row.get("read_seconds") or 0.0,
                    )
        elif path.is_dir():
            for file in path.glob("*.json"):
                if file.name.endswith(".run.json"):
                    continue
                with open(file) as f:
                    row = json.load(f)
                expected[(side, file.name[:-5])] = (
                    (row.get("presolve") or {}).get("seconds") or 0.0,
                    row.get("read_seconds") or 0.0,
                )
    return expected


def highs_limit(spec, side, instance):
    """Return the time limit of a HiGHS run."""
    if side == "hs" and instance in spec.get("hs_limit", {}):
        return spec["hs_limit"][instance]
    return spec["highs"][side][1]


def expected_seconds(spec, expected, entry):
    """Return the seconds a run is expected to take."""
    _, instance, side = entry
    if side in HIGHS_SIDES:
        presolve, read = expected.get((side, instance), (60.0, 30.0))
        limit = highs_limit(spec, side, instance)
        return 1.4 * read + min(presolve, limit) * 1.3 + 0.2
    factor = 1.0 if side in ("base", "off", "s0", "b4") else 1.4
    return expected.get(("engine", instance), 1.0) * 1.3 * factor + 0.05


def build_plan(spec, names, sides):
    """Return the runs of a set in order: (pass, instance, side)."""
    plan = []
    highs = spec["highs"]
    for p in range(1, spec["passes"] + 1):
        here = [s[0] for s in sides]
        if not spec["highs_last"]:
            here += [s for s in highs if p <= highs[s][0]]
        turn = (p - 1) % len(here) if here else 0
        order = here[turn:] + here[:turn]
        for name in names:
            for side in order:
                plan.append((p, name, side))
    if spec["highs_last"]:
        for side in highs:
            for p in range(1, highs[side][0] + 1):
                for name in names:
                    plan.append((p, name, side))
    return plan


def read_done(path, retry_errors=False):
    """Return the records of the file by (pass, instance, side).

    With retry_errors a run that ended with an error counts as not done, unless a
    later record of the same run has none.
    """
    done = {}
    if path.is_file():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                key = (r["pass"], r["instance"], r["side"])
                if retry_errors and "error" in r:
                    continue
                done[key] = r
    return done


def wanted(spec, done, entry):
    """False for a HiGHS repetition that the rule of its side leaves out."""
    p, instance, side = entry
    if side == "hs" and instance in spec.get("hs_skip", ()):
        return False
    if side not in HIGHS_SIDES or p == 1:
        return True
    below = spec["highs"][side][2]
    if below is None:
        return True
    first = done.get((1, instance, side))
    if first is None:
        return False
    seconds = first.get("presolve_seconds")
    return (
        seconds is not None
        and seconds < below
        and not first.get("reached_time_limit")
    )


def clean_env(extra):
    """Return the environment of a run: no switch of the prototype but those given."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GPRS_", "HIGHS_DIAG"))
    }
    env.update(extra)
    return env


def run_engine(tmp, binary, env, dump):
    """Run gprs_presolve once and return what it reports."""
    report_path = os.path.join(tmp, "report.json")
    if os.path.exists(report_path):
        os.unlink(report_path)
    start = time.monotonic()
    done = subprocess.run(
        [binary, dump, "--json", report_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=clean_env(env),
    )
    record = {"wall": time.monotonic() - start, "returncode": done.returncode}
    if done.returncode != 0 or not os.path.exists(report_path):
        record["error"] = done.stderr.decode(errors="replace")[-400:]
        return record
    with open(report_path) as f:
        report = json.load(f)
    report.pop("options", None)
    report.pop("instance", None)
    record["report"] = report
    return record


def run_highs(tmp, side, limit, mps):
    """Run the HiGHS presolve once and return its seconds and sizes."""
    spec = HIGHS_SIDES[side]
    out = os.path.join(tmp, "highs.json")
    for path in (out, out + ".log", out + ".tmp"):
        if os.path.exists(path):
            os.unlink(path)
    command = [
        str(DEPS / spec["tool"]),
        mps,
        out,
        "--time-limit",
        repr(limit),
    ] + spec["args"]
    start = time.monotonic()
    try:
        done = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=clean_env(spec["env"]),
            timeout=limit * 3 + 900,
        )
        code = done.returncode
        error = done.stderr.decode(errors="replace")[-400:]
    except subprocess.TimeoutExpired:
        code, error = None, "killed after %.0f s" % (limit * 3 + 900)
    record = {
        "wall": time.monotonic() - start,
        "returncode": code,
        "time_limit": limit,
    }
    if code != 0 or not os.path.exists(out):
        record["error"] = error
        return record
    with open(out) as f:
        result = json.load(f)
    presolve = result.get("presolve") or {}
    presolved = result.get("presolved") or {}
    record.update(
        {
            "read_seconds": result.get("read_seconds"),
            "presolve_seconds": presolve.get("seconds"),
            "core_seconds": presolve.get("core_seconds"),
            "setup_seconds": presolve.get("setup_seconds"),
            "handover_seconds": presolve.get("handover_seconds"),
            "reached_time_limit": presolve.get("reached_time_limit"),
            "status": presolve.get("status"),
            "rows": presolved.get("rows"),
            "cols": presolved.get("cols"),
            "nnz": presolved.get("nnz"),
            "peak_rss_mb": result.get("peak_rss_mb"),
            "library": (result.get("highs") or {}).get("library"),
        }
    )
    return record


def setup(args):
    """Return what chunk and plan need of a set."""
    spec = SETS[args.set]
    entries, dirs = entries_of(spec)
    names = [e["name"] for e in entries]
    if args.only:
        only = set(args.only.split(","))
        names = [n for n in names if n in only]
    default = [s[0] for s in ENGINE_SIDES]
    sides = [
        s
        for s in ENGINE_SIDES + EXTRA_SIDES
        if s[0] in spec.get("sides", default)
        and (not args.sides or s[0] in args.sides.split(","))
    ]
    if args.no_highs:
        spec = dict(spec, highs={})
    if args.passes:
        spec = dict(spec, passes=args.passes)
    out = (
        Path(args.out)
        if args.out
        else DEPS / "results" / "gpu_s1_m0" / LABEL / "time"
    )
    out.mkdir(parents=True, exist_ok=True)
    return spec, names, dirs, sides, out / (args.set + ".runs.jsonl")


def chunk(args):
    """Run what fits into the budget. Return 0 when nothing is left, 3 otherwise."""
    spec, names, dirs, sides, path = setup(args)
    host = socket.gethostname()
    done = read_done(path, args.retry_errors)
    others = {r.get("host") for r in done.values()} - {host}
    if others:
        aside = path.with_name(
            "%s.runs.%s.jsonl" % (args.set, sorted(others)[0])
        )
        os.replace(path, aside)
        say(
            "records of another host (%s): set aside as %s"
            % (sorted(others), aside)
        )
        done = {}
    plan = build_plan(spec, names, sides)
    expected = stored_seconds(spec)
    binaries = {s[0]: (str(DEPS / s[1]), s[2]) for s in sides}
    begin = time.monotonic()
    ran = 0
    with tempfile.TemporaryDirectory() as tmp, open(path, "a") as f:
        for entry in plan:
            if entry in done:
                continue
            if not wanted(spec, done, entry):
                # A repetition that waits for a first run stays in the plan.
                continue
            used = time.monotonic() - begin
            if (
                ran > 0
                and used + expected_seconds(spec, expected, entry)
                > args.budget
            ):
                say("chunk: %d runs in %.0f s, more is left" % (ran, used))
                return 3
            p, instance, side = entry
            record = {
                "set": args.set,
                "pass": p,
                "instance": instance,
                "side": side,
                "host": host,
                "cpus": cpus(),
                "load": list(os.getloadavg()),
                "start": time.strftime("%FT%TZ", time.gmtime()),
            }
            if side in HIGHS_SIDES:
                mps = find_mps(dirs, instance)
                if mps is None:
                    record["error"] = "no MPS file"
                else:
                    record.update(
                        run_highs(
                            tmp, side, highs_limit(spec, side, instance), mps
                        )
                    )
            else:
                binary, env = binaries[side]
                dump = str(DEPS / spec["dumps"] / (instance + ".csr"))
                record.update(run_engine(tmp, binary, env, dump))
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
            done[entry] = record
            ran += 1
    left = [e for e in plan if e not in done and wanted(spec, done, e)]
    say(
        "chunk: %d runs in %.0f s, %d left"
        % (ran, time.monotonic() - begin, len(left))
    )
    return 3 if left else 0


def show_plan(args):
    """Print the runs that are left and their expected seconds."""
    spec, names, _, sides, path = setup(args)
    done = read_done(path, args.retry_errors)
    plan = build_plan(spec, names, sides)
    expected = stored_seconds(spec)
    left = [e for e in plan if e not in done and wanted(spec, done, e)]
    total = sum(expected_seconds(spec, expected, e) for e in left)
    errors = sum(1 for r in done.values() if "error" in r)
    print(
        "%s: %d runs in the plan, %d done (%d with an error), %d left now, "
        "about %.0f s"
        % (args.set, len(plan), len(done), errors, len(left), total)
    )
    return 0


def drive(args):
    """Call chunk under the node lock until nothing is left."""
    say(
        "drive %s on %s, %d CPUs, load %.2f %.2f %.2f"
        % ((args.set, socket.gethostname(), cpus()) + os.getloadavg())
    )
    command = [
        sys.executable,
        os.path.abspath(__file__),
        "chunk",
        "--set",
        args.set,
    ]
    command += ["--budget", str(args.budget)]
    for flag, value in (
        ("--only", args.only),
        ("--sides", args.sides),
        ("--out", args.out),
    ):
        if value:
            command += [flag, value]
    if args.no_highs:
        command.append("--no-highs")
    if args.retry_errors:
        command.append("--retry-errors")
    if args.passes:
        command += ["--passes", str(args.passes)]
    if not args.no_lock:
        command = ["bash", LOCK, LABEL] + command
    failures = 0
    while True:
        code = subprocess.run(command).returncode
        if code == 0:
            say("drive %s: done" % args.set)
            return 0
        if code != 3:
            failures += 1
            say("drive %s: chunk ended with exit code %d" % (args.set, code))
            if failures >= 3:
                return 1
        time.sleep(args.pause)


def main():
    """Parse the command line and run the mode."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["drive", "chunk", "plan"])
    parser.add_argument("--set", required=True, choices=sorted(SETS))
    parser.add_argument("--only")
    parser.add_argument("--sides")
    parser.add_argument("--out")
    parser.add_argument("--budget", type=float, default=240.0)
    parser.add_argument("--pause", type=float, default=20.0)
    parser.add_argument(
        "--passes", type=int, help="passes of the engine sides"
    )
    parser.add_argument("--no-highs", action="store_true")
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="run again what ended with an error",
    )
    parser.add_argument("--no-lock", action="store_true")
    args = parser.parse_args()
    return {"drive": drive, "chunk": chunk, "plan": show_plan}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
