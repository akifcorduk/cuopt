# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Timed runs of the complete scratch batch engine (branch m0b/batch-time).

Adapted from tools/m0_pn_time.py of milestone M0 (commit aec7746f6). Engine
sides and HiGHS sides in alternating passes on one machine, one process at a
time; everything one run reports is kept, one JSON line per run in
<out>/<set>.runs.jsonl.

    m0b_time.py drive --set <set> [--only a,b] [--budget 600]
    m0b_time.py chunk --set <set> [--only a,b] [--budget 600]
    m0b_time.py plan  --set <set>
    m0b_time.py check --set <set> [--sides P,O,B,T] [--jobs 8]

chunk runs the runs of the set that are not in the file yet, in the order of
the plan, until the budget of seconds is used. Exit code 0: nothing is left;
3: more is left; 4: the deadline (--until, a UTC time HH:MM) has passed.
drive calls chunk under the node lock (tools/with_node_lock.sh of the synced
project tree) until nothing is left. Restartable at every run.

Engine sides (all built on this node by tools/m0b_build.sh with the release
flags of the CMake project):
    P     build m0b_P, commit aa757b81f: the engine M0 measured
    O     build m0b_probe, commit 6c685e571 (family probes), GPRS_PROBE unset
    B     the same build with GPRS_PROBE=239: the complete scratch batch engine
    T     build m0b_T, commit 1913c9b88: today's engine
    B7    build m0b_proto, commit aec7746f6 (batch prototype), GPRS_BATCH=7
    F232  build m0b_probe with GPRS_PROBE=232: the batch rounds and lists of
          the prototype plus the tightening step (the nine only)
    F15, F224  build m0b_probe with GPRS_PROBE=15 (the four structural families
          as batch steps) and 224 (batch rounds of row rules and propagation,
          ascending lists): mode 239 taken apart, in the sets bench240m, dev31m
          and large9m, engine sides only, after the main series
HiGHS sides (the stored tools and installs of $DEPS, seconds are the core
seconds of the presolve):
    H1    the HiGHS Stage 1 reference: build diag2 with the switch set of the
          time rule (baseline/stage1_timing_runs.sh)
    HA    HiGHS with all its cheap rules: build diag2 with the switch set of
          the stored run results/bench240/highs_cheap_all (variant cheap_all)
    HS    stock HiGHS, its whole presolve, with a time limit; only on the
          three of the nine that M0 did not time, once, after the passes
    HSL   the same with a limit of 3600 s, once, after HS
In every pass each instance is run by every side of the pass before the next
instance; the order of the sides turns by one with every pass.

check is the untimed pass before the timed ones: every instance by every
named side once, --jobs processes at a time, no lock, into
<out>/check/<set>.runs.jsonl with pass 0 (its seconds are not used).

A record holds the node (M0B_NODE), the host name of the container, the CPUs
and the load average at the start of the run.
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
LABEL = "m0b-batch-time"
LOCK = "/home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh"
STAGE1_OFF = (
    "probing,enumeration,clique_substitutions,clique_merging,implied_integers,"
    "aggregator,sparsify,fourier_motzkin,strengthen_inequalities,"
    "dominated_columns,parallel_columns,simple_probing,"
    "dual_fixing_substitution,implied_equations,implied_integer_conversion"
)
CHEAP_ALL_OFF = (
    "probing,enumeration,clique_substitutions,clique_merging,implied_integers,"
    "aggregator,sparsify,fourier_motzkin,strengthen_inequalities,"
    "dominated_columns"
)
ENGINE_SIDES = {
    "P": ("build/m0b_P/release/gprs_presolve", {}),
    "O": ("build/m0b_probe/release/gprs_presolve", {}),
    "B": ("build/m0b_probe/release/gprs_presolve", {"GPRS_PROBE": "239"}),
    "T": ("build/m0b_T/release/gprs_presolve", {}),
    "B7": ("build/m0b_proto/release/gprs_presolve", {"GPRS_BATCH": "7"}),
    "F232": ("build/m0b_probe/release/gprs_presolve", {"GPRS_PROBE": "232"}),
    # Mode 239 taken apart (the sets with the suffix m): the four structural families alone
    # (leaders, alias batch, singleton steps, tightening step) and the batch rounds of row
    # rules and propagation with ascending lists alone.
    "F15": ("build/m0b_probe/release/gprs_presolve", {"GPRS_PROBE": "15"}),
    "F224": ("build/m0b_probe/release/gprs_presolve", {"GPRS_PROBE": "224"}),
    # The assertion build of B, for the untimed check mode only.
    "BA": ("build/m0b_probe/assert/gprs_presolve", {"GPRS_PROBE": "239"}),
}
HIGHS_SIDES = {
    "H1": {
        "tool": "build/baseline_diag2/baseline_tool",
        "env": {"HIGHS_DIAG_OFF": STAGE1_OFF},
        "args": ["--presolve-rule-off", "9175456"],
    },
    "HA": {
        "tool": "build/baseline_diag2/baseline_tool",
        "env": {"HIGHS_DIAG_OFF": CHEAP_ALL_OFF},
        "args": [],
    },
    "HS": {
        "tool": "build/baseline_stock/baseline_tool",
        "env": {},
        "args": [],
    },
    # The same with a limit of an hour, after everything else, where the clock allows it.
    "HSL": {
        "tool": "build/baseline_stock/baseline_tool",
        "env": {},
        "args": [],
    },
}
# sides: the engine sides. passes: of the engine sides. highs: side -> (passes, time limit),
# run inside the alternating passes. last: side -> (instances, time limit), once after them.
SETS = {
    "bench240": {
        "testbed": "benchmark240.json",
        "groups": ("main", "status"),
        "where": None,
        "dumps": "csr_dumps_bench",
        "sides": ("P", "O", "B", "T"),
        "passes": 5,
        "highs": {"H1": (5, 900.0), "HA": (5, 900.0)},
        "stored": "results/bench240/s1c_m1sw/release_all/summary.json",
        "stored_highs": {
            "H1": "results/bench240/highs_stage1c/summary.json",
            "HA": "results/bench240/highs_cheap_all/summary.json",
        },
    },
    "dev31": {
        "testbed": "testbed.json",
        "groups": ("main",),
        "where": "dev",
        "dumps": "csr_dumps_dev",
        "sides": ("P", "O", "B", "T"),
        "passes": 5,
        "highs": {"H1": (5, 900.0), "HA": (5, 900.0)},
        "stored": "results/stage1/host/s1c_m1sw/release_dev/summary.json",
        "stored_highs": {
            "H1": "results/stage1/refs/stage1c",
            "HA": "results/stage1c/refs/cheap_dev",
        },
    },
    # Mode 239 taken apart, after the main series: engine sides only.
    "bench240m": {
        "testbed": "benchmark240.json",
        "groups": ("main", "status"),
        "where": None,
        "dumps": "csr_dumps_bench",
        "sides": ("P", "O", "F15", "F224", "B"),
        "passes": 5,
        "highs": {},
        "stored": "results/bench240/s1c_m1sw/release_all/summary.json",
        "stored_highs": {},
    },
    "dev31m": {
        "testbed": "testbed.json",
        "groups": ("main",),
        "where": "dev",
        "dumps": "csr_dumps_dev",
        "sides": ("P", "O", "F15", "F224", "B"),
        "passes": 5,
        "highs": {},
        "stored": "results/stage1/host/s1c_m1sw/release_dev/summary.json",
        "stored_highs": {},
    },
    "large9m": {
        "testbed": "testbed.json",
        "groups": ("main",),
        "where": "dev-large",
        "dumps": "csr_dumps",
        "sides": ("O", "F15", "F224", "B"),
        "passes": 3,
        "highs": {},
        "stored": "results/stage1/host/s1c_m1sw/release_large/summary.json",
        "stored_highs": {},
    },
    "status4": {
        "testbed": "testbed.json",
        "groups": ("status",),
        "where": None,
        "dumps": "csr_dumps_dev",
        "sides": ("P", "O", "B", "T"),
        "passes": 1,
        "highs": {},
        "stored": "results/stage1/host/s1c_m1sw/assert_status/summary.json",
        "stored_highs": {},
    },
    "large9": {
        "testbed": "testbed.json",
        "groups": ("main",),
        "where": "dev-large",
        "dumps": "csr_dumps",
        "sides": ("P", "O", "B", "T", "B7", "F232"),
        "passes": 3,
        "highs": {"H1": (2, 3600.0), "HA": (2, 3600.0)},
        # Stock HiGHS where M0 has no time. M0's limit was 60 s; the limit of HiGHS also ends
        # its reading of the MPS file, which takes 107 to 129 s for these three in the stored
        # runs, so the limit is 240 s here: at least 60 s of presolve after the reading.
        "last": {
            "HS": (("dlr2", "hawaiiv10-130", "neos-4535459-waipa"), 240.0),
            # Not hawaiiv10-130: its stock presolve took 3610 s in the stored run of another
            # machine, and the clock of this node has no room for it.
            "HSL": (("dlr2", "neos-4535459-waipa"), 3600.0),
        },
        "stored": "results/stage1/host/s1c_m1sw/release_large/summary.json",
        "stored_highs": {
            "H1": "results/stage1/refs/stage1c_large",
            "HA": "results/stage1c/refs/cheap_large",
            "HS": "results/stage0/stock_large",
            "HSL": "results/stage0/stock_large",
        },
    },
}
ENGINE_KILL_AFTER = 1800.0


OUTSIDE = ["state", "start", "storage", "finish", "hash"]
FAMILIES = [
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
]
COMPACT = (
    ["set", "pass", "instance", "side", "cap", "rep", "start", "load1", "wall", "error"]
    + ["status", "rows0", "cols0", "nnz0", "rows", "cols", "nnz", "hash", "rounds"]
    + ["rebuilds", "fixed_point", "explicit_rounds", "seconds"]
    + ["s_" + part for part in OUTSIDE]
    + ["s_" + family for family in FAMILIES]
    + ["s_other"]
    + ["calls_" + family for family in FAMILIES]
    + ["work_" + family for family in FAMILIES]
    + ["findings_" + family for family in FAMILIES]
    + ["stopped", "limited", "limited_propagation", "counters"]
    + ["read_seconds", "presolve_seconds", "core_seconds", "reached_time_limit"]
    + ["time_limit"]
)


def compact_row(record):
    """Return the line of a record in the compact table (the columns of COMPACT)."""
    row = {
        "set": record.get("set", ""),
        "pass": record.get("pass", ""),
        "instance": record["instance"],
        "side": record["side"],
        "cap": record.get("cap", ""),
        "rep": record.get("rep", ""),
        "start": record.get("start", ""),
        "load1": "%.2f" % record["load"][0] if record.get("load") else "",
        "wall": "%.3f" % record["wall"] if "wall" in record else "",
        "error": (record.get("error") or "").replace("\n", " | ").replace(",", ";")[-200:],
    }
    report = record.get("report")
    if report is not None:
        row.update(
            {
                "status": report["status"],
                "rows0": report["original"]["rows"],
                "cols0": report["original"]["cols"],
                "nnz0": report["original"]["nnz"],
                "rows": report["reduced"]["rows"],
                "cols": report["reduced"]["cols"],
                "nnz": report["reduced"]["nnz"],
                "hash": report["hash"],
                "rounds": report.get("rounds", ""),
                "rebuilds": report.get("rebuilds", ""),
                "fixed_point": int(bool(report.get("fixed_point"))),
                "explicit_rounds": (report.get("explicit") or {}).get("rounds", ""),
                "seconds": "%.6f" % report["seconds"],
            }
        )
        for part in OUTSIDE:
            row["s_" + part] = "%.6f" % report["seconds_outside_rules"].get(part, 0.0)
        other = 0.0
        for family, stats in report["rules"].items():
            if family in FAMILIES:
                row["s_" + family] = "%.6f" % stats["seconds"]
                row["calls_" + family] = stats["calls"]
                row["work_" + family] = stats["work"]
                row["findings_" + family] = stats["findings"]
            else:
                other += stats["seconds"]
        row["s_other"] = "%.6f" % other
        counters = report.get("probe") or {}
        if counters:
            row["stopped"] = sum(v for k, v in counters.items() if k.startswith("stopped_"))
            row["limited"] = sum(v for k, v in counters.items() if k.startswith("limited_"))
            row["limited_propagation"] = counters.get("limited_propagation", 0)
            row["counters"] = " ".join(
                "%s=%s" % (k, v)
                for k, v in sorted(counters.items())
                if k.startswith(("stopped_", "limited_"))
            )
    elif "presolve_seconds" in record:
        row.update(
            {
                "status": record.get("status") or "",
                "rows": record.get("rows"),
                "cols": record.get("cols"),
                "nnz": record.get("nnz"),
                "read_seconds": record.get("read_seconds"),
                "presolve_seconds": record.get("presolve_seconds"),
                "core_seconds": record.get("core_seconds"),
                "reached_time_limit": int(bool(record.get("reached_time_limit"))),
                "time_limit": record.get("time_limit"),
            }
        )
    return ",".join("" if row.get(k) is None else str(row.get(k, "")) for k in COMPACT)


def append_compact(path, record):
    """Append the compact line of a record to the table beside the records."""
    table = Path(str(path)[: -len(".jsonl")] + ".csv")
    new = not table.exists()
    with open(table, "a") as f:
        if new:
            f.write(",".join(COMPACT) + "\n")
        f.write(compact_row(record) + "\n")


def compact(args):
    """Write the compact table of a file of records again (m0b_time.py compact --file <jsonl>)."""
    path = Path(args.file)
    table = Path(str(path)[: -len(".jsonl")] + ".csv")
    lines = [",".join(COMPACT)]
    with open(path) as f:
        for line in f:
            try:
                lines.append(compact_row(json.loads(line)))
            except ValueError:
                continue
    tmp = table.with_suffix(".csv.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, table)
    print("%s: %d lines" % (table, len(lines) - 1))
    return 0


def cpus():
    """Return the CPUs this process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()


def say(text):
    """Print a line with the time."""
    print("%s %s" % (time.strftime("%FT%TZ", time.gmtime()), text), flush=True)


def entries_of(spec):
    """Return the testbed entries of a set and the directories of the MPS files."""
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


def stored_rows(rel):
    """Return {instance: (presolve seconds, read seconds)} of a stored HiGHS run."""
    path = PROJECT_DIR / rel
    rows = {}
    if path.is_dir() and (path / "summary.json").is_file():
        path = path / "summary.json"
    if path.is_file():
        with open(path) as f:
            for row in json.load(f)["instances"]:
                rows[row["name"]] = (
                    row.get("presolve_seconds") or 0.0,
                    row.get("read_seconds") or 0.0,
                )
    elif path.is_dir():
        for file in path.glob("*.json"):
            if file.name.endswith(".run.json"):
                continue
            with open(file) as f:
                row = json.load(f)
            rows[file.name[:-5]] = (
                (row.get("presolve") or {}).get("seconds") or 0.0,
                row.get("read_seconds") or 0.0,
            )
    return rows


def stored_seconds(spec):
    """Return the expected seconds of the runs, from the stored results."""
    expected = {}
    path = PROJECT_DIR / spec["stored"]
    if path.is_file():
        with open(path) as f:
            for row in json.load(f)["instances"]:
                wall = (row.get("runs") or [{}])[0].get("wall_seconds")
                expected[("engine", row["name"])] = (
                    wall or row["seconds"] * 1.3
                )
    for side, rel in spec["stored_highs"].items():
        for name, value in stored_rows(rel).items():
            expected[(side, name)] = value
    return expected


def highs_limit(spec, side):
    """Return the time limit of a HiGHS run."""
    if side in spec["highs"]:
        return spec["highs"][side][1]
    return spec["last"][side][1]


def expected_seconds(spec, expected, entry):
    """Return the seconds a run is expected to take."""
    _, instance, side = entry
    if side in HIGHS_SIDES:
        presolve, read = expected.get((side, instance), (60.0, 30.0))
        limit = highs_limit(spec, side)
        return min(1.4 * read + presolve * 1.3, limit * 1.1) + 0.2
    factor = 1.0 if side in ("P", "O", "T") else 1.4
    return expected.get(("engine", instance), 1.0) * 1.3 * factor + 0.05


def build_plan(spec, names, sides, highs_passes):
    """Return the runs of a set in order: (pass, instance, side)."""
    plan = []
    for p in range(1, spec["passes"] + 1):
        here = list(sides)
        for side, (passes, _) in spec["highs"].items():
            if p <= (passes if highs_passes is None else highs_passes):
                here.append(side)
        turn = (p - 1) % len(here) if here else 0
        order = here[turn:] + here[:turn]
        for name in names:
            for side in order:
                plan.append((p, name, side))
    if highs_passes is None or highs_passes > 0:
        for side, (only, _) in spec.get("last", {}).items():
            for name in names:
                if name in only:
                    plan.append((1, name, side))
    return plan


def read_done(path, retry_errors=False):
    """Return the records of the file by (pass, instance, side)."""
    done = {}
    if path.is_file():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if retry_errors and "error" in r:
                    continue
                done[(r["pass"], r["instance"], r["side"])] = r
    return done


def clean_env(extra):
    """Return the environment of a run: no switch of a scratch build but those given."""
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
    try:
        done = subprocess.run(
            [binary, dump, "--json", report_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=clean_env(env),
            timeout=ENGINE_KILL_AFTER,
        )
        code = done.returncode
        error = done.stderr.decode(errors="replace")[-400:]
    except subprocess.TimeoutExpired:
        code, error = None, "killed after %.0f s" % ENGINE_KILL_AFTER
    record = {"wall": time.monotonic() - start, "returncode": code}
    if code != 0 or not os.path.exists(report_path):
        record["error"] = error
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
    sides = [
        s
        for s in spec["sides"]
        if not args.sides or s in args.sides.split(",")
    ]
    if args.passes:
        spec = dict(spec, passes=args.passes)
    out = (
        Path(args.out) if args.out else DEPS / "results" / "gpu_s1_m0b" / "time"
    )
    out.mkdir(parents=True, exist_ok=True)
    return spec, names, dirs, sides, out / (args.set + ".runs.jsonl")


def past(until):
    """True when the UTC time HH:MM of today has passed."""
    if not until:
        return False
    return time.strftime("%H:%M", time.gmtime()) >= until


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
        say("records of another host (%s): set aside" % sorted(others))
        done = {}
    plan = build_plan(spec, names, sides, args.highs_passes)
    expected = stored_seconds(spec)
    begin = time.monotonic()
    ran = 0
    with tempfile.TemporaryDirectory() as tmp, open(path, "a") as f:
        for entry in plan:
            if entry in done:
                continue
            used = time.monotonic() - begin
            if (
                ran > 0
                and used + expected_seconds(spec, expected, entry)
                > args.budget
            ):
                say("chunk: %d runs in %.0f s, more is left" % (ran, used))
                return 3
            if past(args.until):
                say("chunk: %d runs, the deadline %s has passed" % (ran, args.until))
                return 4
            p, instance, side = entry
            record = {
                "set": args.set,
                "pass": p,
                "instance": instance,
                "side": side,
                "node": os.environ.get("M0B_NODE", ""),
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
                        run_highs(tmp, side, highs_limit(spec, side), mps)
                    )
            else:
                tool, env = ENGINE_SIDES[side]
                dump = str(DEPS / spec["dumps"] / (instance + ".csr"))
                record.update(run_engine(tmp, str(DEPS / tool), env, dump))
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
            append_compact(path, record)
            done[entry] = record
            ran += 1
    left = [e for e in plan if e not in done]
    say(
        "chunk: %d runs in %.0f s, %d left, load %.2f %.2f %.2f"
        % ((ran, time.monotonic() - begin, len(left)) + os.getloadavg())
    )
    return 3 if left else 0


def check(args):
    """The untimed pass: every side on every instance once, several at a time."""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    spec = SETS[args.set]
    entries, _ = entries_of(spec)
    names = [e["name"] for e in entries]
    if args.only:
        only = set(args.only.split(","))
        names = [n for n in names if n in only]
    sides = args.sides.split(",") if args.sides else list(spec["sides"])
    root = Path(args.out) if args.out else DEPS / "results" / "gpu_s1_m0b"
    (root / "check").mkdir(parents=True, exist_ok=True)
    path = root / "check" / (args.set + ".runs.jsonl")
    done = read_done(path, True)
    todo = [(0, n, s) for n in names for s in sides if (0, n, s) not in done]
    host = socket.gethostname()
    lock = threading.Lock()
    say(
        "check %s: %d runs, %d jobs, load %.2f %.2f %.2f"
        % ((args.set, len(todo), args.jobs) + os.getloadavg())
    )
    with open(path, "a") as f:

        def one(entry):
            _, instance, side = entry
            tool, env = ENGINE_SIDES[side]
            record = {
                "set": args.set,
                "pass": 0,
                "instance": instance,
                "side": side,
                "node": os.environ.get("M0B_NODE", ""),
                "host": host,
                "jobs": args.jobs,
                "load": list(os.getloadavg()),
                "start": time.strftime("%FT%TZ", time.gmtime()),
            }
            dump = str(DEPS / spec["dumps"] / (instance + ".csr"))
            with tempfile.TemporaryDirectory() as tmp:
                record.update(run_engine(tmp, str(DEPS / tool), env, dump))
            with lock:
                f.write(json.dumps(record) + "\n")
                f.flush()
                append_compact(path, record)
            return "error" in record

        with ThreadPoolExecutor(args.jobs) as pool:
            errors = sum(pool.map(one, todo))
    say(
        "check %s: %d runs, %d with an error, load %.2f %.2f %.2f"
        % ((args.set, len(todo), errors) + os.getloadavg())
    )
    return 1 if errors else 0


def show_plan(args):
    """Print the runs that are left and their expected seconds."""
    spec, names, dirs, sides, path = setup(args)
    done = read_done(path, args.retry_errors)
    plan = build_plan(spec, names, sides, args.highs_passes)
    expected = stored_seconds(spec)
    left = [e for e in plan if e not in done]
    total = sum(expected_seconds(spec, expected, e) for e in left)
    errors = sum(1 for r in done.values() if "error" in r)
    by_side = {}
    for e in left:
        by_side[e[2]] = by_side.get(e[2], 0.0) + expected_seconds(
            spec, expected, e
        )
    missing = [n for n in names if find_mps(dirs, n) is None]
    print(
        "%s: %d runs in the plan, %d done (%d with an error), %d left, "
        "about %.0f s; per side %s; instances without an MPS file: %d %s"
        % (
            args.set,
            len(plan),
            len(done),
            errors,
            len(left),
            total,
            " ".join("%s %.0f" % kv for kv in sorted(by_side.items())),
            len(missing),
            missing[:5],
        )
    )
    return 0


def drive(args):
    """Call chunk under the node lock until nothing is left."""
    say(
        "drive %s on %s (%s), %d CPUs, load %.2f %.2f %.2f"
        % (
            (
                args.set,
                os.environ.get("M0B_NODE", "?"),
                socket.gethostname(),
                cpus(),
            )
            + os.getloadavg()
        )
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
        ("--until", args.until),
    ):
        if value:
            command += [flag, value]
    if args.highs_passes is not None:
        command += ["--highs-passes", str(args.highs_passes)]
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
        if code == 4:
            say("drive %s: stopped at the deadline" % args.set)
            return 4
        if code != 3:
            failures += 1
            say("drive %s: chunk ended with exit code %d" % (args.set, code))
            if failures >= 3:
                return 1
        time.sleep(args.pause)


def main():
    """Parse the command line and run the mode."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["drive", "chunk", "plan", "check", "compact"])
    parser.add_argument("--set", choices=sorted(SETS))
    parser.add_argument("--file", help="of the mode compact: a file of records")
    parser.add_argument("--only")
    parser.add_argument("--sides")
    parser.add_argument("--out")
    parser.add_argument("--budget", type=float, default=600.0)
    parser.add_argument("--pause", type=float, default=5.0)
    parser.add_argument("--until", help="UTC time HH:MM after which no run starts")
    parser.add_argument(
        "--passes", type=int, help="passes of the engine sides"
    )
    parser.add_argument(
        "--highs-passes",
        type=int,
        help="passes with the HiGHS sides (0: none, and no stock run)",
    )
    parser.add_argument("--jobs", type=int, default=8, help="of the check mode")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--no-lock", action="store_true")
    args = parser.parse_args()
    if args.mode == "compact":
        return compact(args)
    if not args.set:
        parser.error("--set is required")
    modes = {"drive": drive, "chunk": chunk, "plan": show_plan, "check": check}
    return modes[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
