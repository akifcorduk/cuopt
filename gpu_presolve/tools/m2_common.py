# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the gate scripts of milestone M2 of the GPU plan share (the device state build).

The scripts: m2_handmade.py, m2_arrays.py, m2_hashes.py, m2_seeds.py, m2_time.py, m2_gate.py;
m2_selftest.py runs them on made-up inputs, m2_review_test.py is the review's own set of
made-up inputs (every bound met exactly and missed by the smallest amount, every refusal),
m2_dry_run.sh runs every gate command on three instances.

    python3 tools/m2_common.py dumps [<set>...]    the lists against the dumps on the node

Here: the instance sets and where their dumps are on the node, the six size classes of the
plan, the order of the sides in the passes of a time series, the identity of a run (host, GPU,
CPUs allowed, commit, checksum of the tool), the flat form of a timed run, and the keys of the
tool reports that the scripts read.

Report keys read (tools/state_flags.hpp of the M2 host library writes them; the base engine has
none of them and reads as zeros and as "built by the host"):
    seconds, hash, status, original.{rows,cols,nnz}, reduced.{rows,cols,nnz}, rounds, rebuilds
    seconds_outside_rules: state, start, storage, finish, hash, and the parts of state:
        state_upload, state_device_alloc, state_device, state_device_free, state_download,
        state_landing, state_host, state_failed_attempt; state_release (no part of seconds);
        any further key state_device_<group> is printed as the device seconds of that group
    state_build: built_by, fallback, memory_path, state_build, state_build_min_nnz,
        host_arrays, huge_pages, minor_faults, bytes_uploaded, bytes_downloaded,
        device_bytes_peak, device_bytes_planned, host_bytes;
        of a tool built with the device also context_seconds, warm_up_seconds, gpu_name,
        warm_first_seconds and warm_later_seconds (--warm-check: the device seconds of the
        first build after the warm-up and the smallest of the later builds)
    build_hash, phase_hashes (with --phase-hashes)
"""

import csv
import gzip
import json
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_engine  # noqa: E402
import run_info  # noqa: E402

DEPS = Path(
    os.environ.get("M2_DEPS", "/home/scratch.acoerduek_sw/gpu_presolve_deps")
)

# name: (testbed list, set of run_engine.py, directory of the dumps below DEPS)
SETS = {
    "bench240": ("benchmark240.json", "all", "csr_dumps_bench"),
    "dev31": ("testbed.json", "dev", "csr_dumps_dev"),
    "large9": ("testbed.json", "large", "csr_dumps"),
    "status4": ("testbed.json", "status", "csr_dumps_dev"),
    "handmade": ("handmade_m2.json", "status", "csr_dumps_m2_handmade"),
}

# The six size classes of the plan by input nonzeros (PLAN:458): the lower end is inside.
CLASS_BOUNDS = (0, 50_000, 100_000, 200_000, 1_000_000, 10_000_000)
CLASS_NAMES = (
    "< 5e4",
    "5e4 to 1e5",
    "1e5 to 2e5",
    "2e5 to 1e6",
    "1e6 to 1e7",
    ">= 1e7",
)

STATE_PARTS = (
    "state_upload",
    "state_device_alloc",
    "state_device",
    "state_device_free",
    "state_download",
    "state_landing",
    "state_host",
    "state_failed_attempt",
)
STATE_RELEASE = "state_release"
OUTSIDE = ("state", "start", "storage", "finish", "hash")


def size_class(nnz):
    """Return the index of the size class of a count of input nonzeros."""
    k = 0
    for i, bound in enumerate(CLASS_BOUNDS):
        if nnz >= bound:
            k = i
    return k


def entries_of(set_name, testbed=None, only=None):
    """Return the testbed entries of a set of SETS, by the selection of run_engine.py."""
    testbed_file, selection, _ = SETS[set_name]
    path = Path(testbed) if testbed else PROJECT_DIR / "testbed" / testbed_file
    with open(path) as f:
        return run_engine.select(json.load(f), selection, only)


def dumps_of(set_name):
    """Return the directory of the dumps of a set on the node."""
    return DEPS / SETS[set_name][2]


# ---- the order of the sides ----


def side_orders(sides, passes):
    """Return the order of the sides in each pass.

    A Williams design: the first pass takes the sides in the order 1, 2, n, 3, n - 1, ..., and
    every further pass moves each side on by one. With an even number n of sides, n passes
    hold every ordered pair of neighbours exactly once; with four sides these are the orders
    1 2 4 3, 2 3 1 4, 3 4 2 1, 4 1 3 2 of the M2 spec (section 6.5). With an odd number the
    balance needs 2 n passes: the n passes and the same orders reversed.
    """
    n = len(sides)
    first, low, high = [0], 1, n - 1
    while len(first) < n:
        first.append(low)
        low += 1
        if len(first) < n:
            first.append(high)
            high -= 1
    orders = []
    for p in range(passes):
        turn, mirror = p % n, n % 2 == 1 and (p // n) % 2 == 1
        order = [sides[(k + turn) % n] for k in first]
        orders.append(order[::-1] if mirror else order)
    return orders


def follow_counts(orders, across_instances=False):
    """Return {(before, after): how often `after` runs right after `before`}.

    Inside a pass every instance is run by every side before the next instance, so a side
    follows the side before it in the order of the pass. With across_instances, the first side
    of a pass also follows the last one (the run of the instance before).
    """
    counts = {}
    for order in orders:
        pairs = list(zip(order, order[1:]))
        if across_instances and len(order) > 1:
            pairs.append((order[-1], order[0]))
        for pair in pairs:
            counts[pair] = counts.get(pair, 0) + 1
    return counts


def balanced(orders):
    """True when over the passes each side follows each other side equally often (AM-70 (c))."""
    sides = sorted({s for order in orders for s in order})
    counts = follow_counts(orders)
    wanted = {(a, b) for a in sides for b in sides if a != b}
    values = {counts.get(pair, 0) for pair in wanted}
    return len(values) == 1 and 0 not in values


# ---- the identity of a run ----


def cpu_list():
    """Return the CPUs this process may run on as a count and a text of ranges."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count(), ""
    ranges, start, last = [], None, None
    for c in cpus:
        if start is None:
            start = last = c
        elif c == last + 1:
            last = c
        else:
            ranges.append((start, last))
            start = last = c
    if start is not None:
        ranges.append((start, last))
    text = ",".join(
        "%d" % a if a == b else "%d-%d" % (a, b) for a, b in ranges
    )
    return len(cpus), text


def smi(*query):
    """Return the lines of an nvidia-smi query as lists of fields, or None without the tool."""
    try:
        done = subprocess.run(
            ("nvidia-smi",) + query + ("--format=csv,noheader,nounits",),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return [
        [w.strip() for w in line.split(",")]
        for line in done.stdout.splitlines()
        if line
    ]


def gpu_identity():
    """Return name and UUID of the GPU of this process ("" where there is none).

    The GPU is the one CUDA_VISIBLE_DEVICES names (a UUID or an index); without the variable,
    every GPU the tool lists.
    """
    lines = smi("--query-gpu=index,name,uuid")
    if not lines:
        return ""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    chosen = [
        g for g in lines if visible and (g[2] == visible or g[0] == visible)
    ]
    return "; ".join("%s %s" % (g[1], g[2]) for g in (chosen or lines))


def gpu_state():
    """Return memory in use (MiB), utilisation and the compute processes of the GPU, or None."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpus = smi("--query-gpu=index,uuid,memory.used,utilization.gpu")
    if not gpus:
        return None
    chosen = [
        g for g in gpus if visible and (g[1] == visible or g[0] == visible)
    ] or gpus
    uuids = {g[1] for g in chosen}
    apps = (
        smi("--query-compute-apps=gpu_uuid,pid,process_name,used_memory") or []
    )

    def number(text):
        return float(text) if text.replace(".", "", 1).isdigit() else 0.0

    return {
        "memory_mib": sum(number(g[2]) for g in chosen),
        "utilization": max((number(g[3]) for g in chosen), default=0.0),
        "apps": [" ".join(a[1:]) for a in apps if a[0] in uuids],
    }


def machine():
    """Return what every result file names of the machine (PLAN:458)."""
    count, text = cpu_list()
    return {
        "host": socket.gethostname(),
        "node": os.environ.get("M2_NODE", ""),
        "gpu": gpu_identity(),
        "cpus": count,
        "cpu_list": text,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }


def build_of(tool):
    """Return what a tool is the build of, as its build script wrote it, or None.

    tools/m2_build.sh writes <build>/<part>.done beside the directory of a part (the commit,
    the patch, the targets); the build scripts before it wrote <part>.commit.
    """
    part = Path(tool).resolve().parent
    for suffix in (".done", ".commit"):
        try:
            return (part.parent / (part.name + suffix)).read_text().strip()
        except OSError:
            continue
    return None


def tool_identity(tool):
    """Return the identity of a run with a tool.

    The source tree of the scripts and its commit, the checksum of the tool and the commit it
    was built from, the machine.
    """
    identity = run_info.run_identity(tool)
    identity["tool_build"] = build_of(tool)
    identity.update(machine())
    identity.update(run_info.host_state())
    return identity


# ---- a timed run as a flat row ----

# Of the object "state_build" of a report.
BUILD_COUNTS = (
    "state_build_min_nnz",
    "minor_faults",
    "bytes_uploaded",
    "bytes_downloaded",
    "device_bytes_peak",
    "device_bytes_planned",
    "host_bytes",
)
BUILD_SECONDS = (
    "context_seconds",
    "warm_up_seconds",
    "warm_first_seconds",
    "warm_later_seconds",
)
NUMBERS = (
    ["wall", "load1", "seconds"]
    + ["s_" + part for part in OUTSIDE]
    + ["s_" + part for part in STATE_PARTS]
    + ["s_" + STATE_RELEASE]
    + list(BUILD_SECONDS)
)
COUNTS = (
    [
        "pass",
        "rep",
        "cpus",
        "rows0",
        "cols0",
        "nnz0",
        "rows",
        "cols",
        "nnz",
        "rounds",
    ]
    + ["rebuilds"]
    + list(BUILD_COUNTS)
)
TEXTS = (
    [
        "series",
        "set",
        "instance",
        "side",
        "pair",
        "start",
        "host",
        "gpu",
        "error",
        "void",
    ]
    + [
        "hash_differs",
        "status",
        "hash",
        "built_by",
        "fallback",
        "memory_path",
        "state_build",
    ]
    + ["host_arrays", "huge_pages", "groups", "parts_reported", "tool"]
)
COLUMNS = (
    [
        "series",
        "set",
        "pass",
        "instance",
        "side",
        "pair",
        "rep",
        "start",
        "host",
        "gpu",
    ]
    + ["cpus", "load1", "wall", "error", "void", "hash_differs"]
    + [
        "status",
        "rows0",
        "cols0",
        "nnz0",
        "rows",
        "cols",
        "nnz",
        "hash",
        "rounds",
        "rebuilds",
    ]
    + ["seconds"]
    + ["s_" + part for part in OUTSIDE]
    + ["s_" + part for part in STATE_PARTS]
    + ["s_" + STATE_RELEASE]
    + [
        "built_by",
        "fallback",
        "memory_path",
        "state_build",
        "host_arrays",
        "huge_pages",
    ]
    + list(BUILD_COUNTS)
    + list(BUILD_SECONDS)
    + ["groups", "parts_reported", "tool"]
)


def flat_row(record):
    """Return the flat row of a run record of m2_time.py (the columns of COLUMNS).

    A report without the keys of M2 (the base engine) gives the state seconds as host seconds
    with the other parts absent, and "host" as the builder. "parts_reported" says that the
    report holds parts of the state seconds, which then have to add up to them (m2_gate.py);
    a report without state seconds has none here, and is no run for the gate.
    """
    row = {
        k: record.get(k)
        for k in ("series", "set", "pass", "instance", "side", "pair", "rep")
    }
    row.update(
        {k: record.get(k) for k in ("start", "host", "gpu", "cpus", "wall")}
    )
    row["load1"] = record["load"][0] if record.get("load") else None
    row["error"] = (record.get("error") or "").replace("\n", " | ")[
        -200:
    ] or None
    row["void"] = record.get("void") or None
    row["hash_differs"] = "1" if record.get("hash_differs") else None
    # The checksum of the tool of the run: a side has one build over a whole series.
    row["tool"] = record.get("tool_checksum") or None
    report = record.get("report")
    if report is None:
        return row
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
            "rounds": report.get("rounds"),
            "rebuilds": report.get("rebuilds"),
            "seconds": report["seconds"],
        }
    )
    outside = report.get("seconds_outside_rules") or {}
    for part in OUTSIDE:
        row["s_" + part] = outside.get(part, 0.0)
    # A report without state seconds is no run of the gate: 0 would win every sum (m2_gate.py).
    row["s_state"] = outside.get("state")
    for part in STATE_PARTS + (STATE_RELEASE,):
        row["s_" + part] = outside.get(part)
    row["parts_reported"] = (
        "1" if any(part in outside for part in STATE_PARTS) else None
    )
    if row["parts_reported"] is None:
        row["s_state_host"] = outside.get("state")
    groups = {
        k[len("state_device_") :]: v
        for k, v in outside.items()
        if k.startswith("state_device_") and k not in STATE_PARTS
    }
    row["groups"] = (
        " ".join("%s=%.6f" % kv for kv in sorted(groups.items())) or None
    )
    build = report.get("state_build") or {}
    row["built_by"] = build.get("built_by", "host")
    row["fallback"] = build.get("fallback", "none")
    for key in ("memory_path", "state_build", "host_arrays"):
        row[key] = build.get(key)
    row["huge_pages"] = (
        None
        if "huge_pages" not in build
        else str(int(bool(build["huge_pages"])))
    )
    for key in BUILD_COUNTS + BUILD_SECONDS:
        row[key] = build.get(key)
    return row


def typed(row):
    """Return a row of a compact table with its numbers as numbers and "" as None."""
    out = {}
    for key, value in row.items():
        if value is None or value == "":
            out[key] = None
        elif key in NUMBERS:
            out[key] = float(value)
        elif key in COUNTS:
            out[key] = int(float(value))
        else:
            out[key] = value
    return out


def read_runs(path):
    """Return the flat rows of a file of runs: <x>.runs.jsonl, <x>.runs.csv or <x>.runs.csv.gz.

    The compact tables of the run m0b (results/gpu_s1_m0b) are read too: their columns are a
    subset.
    """
    path = Path(path)
    rows = []
    if path.name.endswith(".jsonl"):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(typed(flat_row(json.loads(line))))
                except ValueError:
                    continue
        return rows
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(typed(row))
    return rows


def write_compact(path, rows):
    """Write flat rows as a compact table (.csv, or .csv.gz by the name)."""
    path = Path(path)
    opener = gzip.open if path.name.endswith(".gz") else open
    tmp = path.with_name(path.name + ".tmp")
    with opener(tmp, "wt", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow(
                [
                    ""
                    if row.get(k) is None
                    else (
                        "%.6f" % row[k]
                        if k in NUMBERS
                        else str(row[k]).replace(",", ";")
                    )
                    for k in COLUMNS
                ]
            )
    os.replace(tmp, path)


def run_files(directory, kind="runs"):
    """Return {set: file} of the run files of a directory; a .jsonl goes before a table.

    kind: "runs" (the passes of a series) or "confirm" (the runs of m2_time.py confirm).
    """
    found = {}
    for suffix in (".%s.csv.gz" % kind, ".%s.csv" % kind, ".%s.jsonl" % kind):
        for path in sorted(Path(directory).glob("*" + suffix)):
            found[path.name[: -len(suffix)]] = path
    return found


# ---- the lists against the dumps ----


def dump_sizes(path):
    """Return rows, columns and nonzeros of the header of a dump, or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(32)
    except OSError:
        return None
    if len(head) != 32 or head[:8] != b"GPRSCSR1":
        return None
    return struct.unpack("<qqq", head[8:])


def check_dumps(sets):
    """Print per set what the list and the dumps on the node hold; return the misfits.

    A misfit is an instance of the list without a dump, or with a dump whose header has other
    sizes than the list, so that the size classes of the list are those of the dumps.
    """
    misfits = 0
    for set_name in sets:
        try:
            entries = entries_of(set_name)
        except OSError:
            print("%s: no list %s" % (set_name, SETS[set_name][0]))
            misfits += 1
            continue
        directory = dumps_of(set_name)
        missing, other = [], []
        classes = [0] * len(CLASS_NAMES)
        for e in entries:
            sizes = dump_sizes(directory / (e["name"] + ".csr"))
            if sizes is None:
                missing.append(e["name"])
                continue
            classes[size_class(sizes[2])] += 1
            if sizes != (e["rows"], e["cols"], e["nnz"]):
                other.append(e["name"])
        count = len(list(directory.glob("*.csr"))) if directory.is_dir() else 0
        print(
            "%s: %d instances in the list, %d dumps in %s, %d without a dump, %d with other "
            "sizes than the list; by size class %s"
            % (
                set_name,
                len(entries),
                count,
                directory,
                len(missing),
                len(other),
                " ".join(str(c) for c in classes),
            )
        )
        for label, names in (
            ("without a dump", missing),
            ("other sizes", other),
        ):
            if names:
                print("  %s: %s" % (label, ", ".join(names[:10])))
        misfits += len(missing) + len(other)
    return misfits


if __name__ == "__main__":
    wanted = sys.argv[2:] or [s for s in SETS if s != "handmade"]
    if len(sys.argv) < 2 or sys.argv[1] != "dumps" or set(wanted) - set(SETS):
        sys.exit("usage: m2_common.py dumps [%s]..." % "|".join(SETS))
    sys.exit(1 if check_dumps(wanted) else 0)
