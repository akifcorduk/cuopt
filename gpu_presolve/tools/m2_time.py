# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Timed runs of the gate of milestone M2 of the GPU plan (the device state build).

Adapted from tools/m0b_time.py of branch m0b/batch-time (commit be859a0a2). The sides of a
series in alternating passes on one machine, one process at a time; everything one run reports
is kept, one JSON line per run in <out>/<set>.runs.jsonl (M2 spec, section 6.5).

    m2_time.py drive   --series off|on|extra --set <set> --out <dir> [--passes 4] [options]
    m2_time.py chunk   the same arguments: what drive calls under the node lock
    m2_time.py plan    the same arguments: the runs that are left
    m2_time.py confirm <series dir> --out <dir> [--runs 8] [options]
    m2_time.py summary <dir>        <dir>/summary/<set>_<side>/summary.json in the runner's form
    m2_time.py compact <dir>        <set>.runs.csv.gz beside every <set>.runs.jsonl
    m2_time.py order   --series <series> [--passes 4]

The sides (the builds are those of tools/m2_build.sh, below $DEPS/build):
  off    A  m2_base/release/gprs_presolve                           the base engine
         P  m2_pre15/release/gprs_presolve --state-build host       M2 before T15 (--no-pre15:
                                                                    the base build a second time)
         H  m2/release/gprs_presolve --state-build host             the M2 host build
         G  m2/device/gprs_presolve_device --state-build host       a device context, host build
  on     A  the base engine
         B  m2/device/gprs_presolve_device --state-build host
         C  the same tool with the default switch
         D  the same tool with --state-build device
  extra  one pass, no condition of the gate: B, D, DM (D with --memory-path managed), BH and DH
         (B and D with --huge-pages), D0 (D with --warm 0: the first call)
--tool <side or build>=<path> and --args <side>="<arguments>" replace a tool or the arguments
of a side (a dry run with other tools).

In every pass each instance is run by every side before the next instance. The order of the
sides changes from pass to pass so that over the passes each side follows each other side
equally often (PLAN.md, AM-70 (c)); `order` prints it with the counts. With four sides the
orders of the four passes are 1 2 4 3, 2 3 1 4, 3 4 2 1 and 4 1 3 2.

chunk runs the runs that are not in the file yet, in the order of the plan, until the budget of
seconds is used. Exit code 0: nothing is left; 3: more is left; 4: the deadline (--until, a UTC
time HH:MM) has passed; 5: another process is on the GPU; 1: the series cannot go on. drive
calls chunk through tools/with_node_lock.sh until nothing is left, and ends with exit code 1
when a run failed or a side gave another hash than the first run of the instance. Restartable
at every run.

Every record names the host, the GPU, the CPUs allowed, the load average, what the GPU held
before the run and the checksum of the tool. The GPU is looked at before every run
(nvidia-smi, the compute processes of the GPU of CUDA_VISIBLE_DEVICES). With another process on
it no run starts, and the run before is void: a line with "void" takes it back and it is run
again; a run that was voided three times stays as a run without a result. drive waits
--busy-pause seconds and gives up after --busy-limit such waits in a row (exit code 5).
<out>/<set>.series.json holds the sides with their tools; a tool that changed since the series
started is refused, because a series has one build per side.

confirm is the confirmation of the per-instance time clause, fixed before the series starts:
for every cell that fails (m2_gate.failing_cells), the instance is run --runs more times on
each of the two sides of the cell in the order side, host, host, side, repeated. The cells are
written to <out>/confirm_plan.json at the first call and never extended: no cell is confirmed
twice. The runs go to <out>/<set>.confirm.jsonl.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import m2_common
import run_info

LABEL = "m2-time"
LOCK = Path(__file__).resolve().parent / "with_node_lock.sh"
TOOLS = {
    "base": "build/m2_base/release/gprs_presolve",
    "pre15": "build/m2_pre15/release/gprs_presolve",
    "host": "build/m2/release/gprs_presolve",
    "device": "build/m2/device/gprs_presolve_device",
}
HOST, DEVICE = ("--state-build", "host"), ("--state-build", "device")
SERIES = {
    "off": (
        ("A", "base", ()),
        ("P", "pre15", HOST),
        ("H", "host", HOST),
        ("G", "device", HOST),
    ),
    "on": (
        ("A", "base", ()),
        ("B", "device", HOST),
        ("C", "device", ()),
        ("D", "device", DEVICE),
    ),
    "extra": (
        ("B", "device", HOST),
        ("D", "device", DEVICE),
        ("DM", "device", DEVICE + ("--memory-path", "managed")),
        ("BH", "device", HOST + ("--huge-pages",)),
        ("DH", "device", DEVICE + ("--huge-pages",)),
        ("D0", "device", DEVICE + ("--warm", "0")),
    ),
}
DEFAULT_PASSES = {"off": 4, "on": 4, "extra": 1}
SETS = ("bench240", "dev31", "large9", "status4", "handmade")
KILL_AFTER = 1800.0
VOID_LIMIT = 3


def say(text):
    """Print a line with the time."""
    print("%s %s" % (time.strftime("%FT%TZ", time.gmtime()), text), flush=True)


def sides_of(args):
    """Return the sides of the series with tool and arguments, after --tool and --args."""
    spec = []
    for side, build, tool_args in SERIES[args.series]:
        path = m2_common.DEPS / TOOLS[build]
        if args.no_pre15 and side == "P":
            path, tool_args = m2_common.DEPS / TOOLS["base"], ()
        for key in (build, side):
            for item in args.tool or []:
                name, _, value = item.partition("=")
                if name == key:
                    path = Path(value)
        for item in args.args or []:
            name, _, value = item.partition("=")
            if name == side:
                tool_args = tuple(shlex.split(value))
        spec.append({"side": side, "tool": str(path), "args": list(tool_args)})
    return spec


def build_plan(names, sides, passes):
    """Return the runs of a series in order, as keys (pass, instance, side)."""
    plan = []
    for p, order in enumerate(m2_common.side_orders(sides, passes), start=1):
        for name in names:
            for side in order:
                plan.append((p, name, side))
    return plan


def confirm_plan(pairs, runs):
    """Return the confirmation runs in order, as keys (pair, instance, side, repetition).

    pairs: (instance, side, host). Per pair the order is side, host, host, side, repeated, so
    that each of the two runs `runs` times and follows the other as often as itself.
    """
    plan = []
    for instance, side, host in pairs:
        count = {side: 0, host: 0}
        for k in range(2 * runs):
            who = side if k % 4 in (0, 3) else host
            count[who] += 1
            plan.append(("%s:%s" % (side, host), instance, who, count[who]))
    return plan


def key_of(record):
    """Return the key of a record in its plan."""
    if record.get("pair"):
        return (
            record["pair"],
            record["instance"],
            record["side"],
            record["rep"],
        )
    return (record["pass"], record["instance"], record["side"])


def read_done(path, retry_errors=False):
    """Return the records by key, and the voided runs counted by key.

    A line with "void" takes back the run of its key, which is then run again; a run that
    was voided VOID_LIMIT times stays, as a run without a result.
    """
    done, voids = {}, {}
    if path.is_file():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                key = key_of(r)
                if r.get("void"):
                    voids[key] = voids.get(key, 0) + 1
                    done.pop(key, None)
                    if voids[key] < VOID_LIMIT:
                        continue
                elif retry_errors and "error" in r:
                    continue
                done[key] = r
    return done, voids


def clean_env():
    """Return the environment of a run: no switch of a scratch build or of the device tools."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GPRS_")}


def run_tool(tmp, command):
    """Run the tool once and return what it reports."""
    report_path = os.path.join(tmp, "report.json")
    if os.path.exists(report_path):
        os.unlink(report_path)
    start = time.monotonic()
    try:
        done = subprocess.run(
            command + ["--json", report_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=clean_env(),
            timeout=KILL_AFTER,
        )
        code = done.returncode
        error = done.stderr.decode(errors="replace")[-400:]
    except subprocess.TimeoutExpired:
        code, error = None, "killed after %.0f s" % KILL_AFTER
    except OSError as failure:
        code, error = None, str(failure)
    record = {"wall": time.monotonic() - start, "returncode": code}
    if code != 0 or not os.path.exists(report_path):
        record["error"] = error or "exit code %s" % code
        return record
    if error.strip():
        record["stderr"] = error.strip()
    with open(report_path) as f:
        report = json.load(f)
    report.pop("options", None)
    report.pop("instance", None)
    record["report"] = report
    return record


def result_of(record):
    """Return what every side must give for an instance: status, sizes and hash."""
    report = record.get("report")
    if report is None:
        return None
    return (
        report["status"],
        json.dumps(report["reduced"], sort_keys=True),
        report["hash"],
    )


def past(until):
    """True when the UTC time HH:MM of today has passed."""
    return bool(until) and time.strftime("%H:%M", time.gmtime()) >= until


def series_file(out, set_name, sides, wanted, args):
    """Write the description of the series at its start; refuse a tool that changed since.

    Every side that runs needs its tool; a side that is left out (--sides) is described with
    the checksum its tool has, or none.
    """
    path = out / (set_name + ".series.json")
    for side in sides:
        side["checksum"] = run_info.file_checksum(side["tool"])
        side["build"] = m2_common.build_of(side["tool"])
        if side["checksum"] is None and side["side"] in wanted:
            sys.exit(
                "cannot read the tool of side %s: %s"
                % (side["side"], side["tool"])
            )
    names = [s["side"] for s in sides if s["side"] in wanted]
    description = {
        "series": args.series,
        "set": set_name,
        "passes": args.passes,
        "sides": sides,
        "orders": m2_common.side_orders(names, args.passes),
        "balanced": m2_common.balanced(
            m2_common.side_orders(names, args.passes)
        ),
        "machine": m2_common.machine(),
        "scripts": run_info.source_identity(),
        "start": time.strftime("%FT%TZ", time.gmtime()),
    }
    if path.is_file():
        with open(path) as f:
            stored = json.load(f)
        known = {s["side"]: s for s in stored["sides"]}
        for side in sides:
            old = known.get(side["side"])
            same = old is not None and all(
                old[k] == side[k] for k in ("tool", "args", "checksum")
            )
            if (
                side["side"] in wanted
                and not same
                and (old is None or old["checksum"] is not None)
            ):
                sys.exit(
                    "side %s is not the side of %s (tool, arguments or checksum changed): "
                    "a series has one build per side; start a new series in a new directory"
                    % (side["side"], path)
                )
        if (
            stored["sides"] == sides
            and stored["orders"] == description["orders"]
        ):
            return
        description["start"] = stored["start"]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(description, indent=1) + "\n")
    os.replace(tmp, path)


def run_plan(args, path, plan, sides, dumps, header, expected_of):
    """Run what fits into the budget; return the exit code of a chunk."""
    by_side = {s["side"]: s for s in sides}
    machine = m2_common.machine()
    done, voids = read_done(path, args.retry_errors)
    others = {r.get("host") for r in done.values()} - {machine["host"]}
    if others:
        say(
            "%s holds runs of another host (%s): one machine per series"
            % (path, sorted(others))
        )
        return 1
    reference, walls = {}, {}
    for r in sorted(done.values(), key=lambda r: r["side"] != "A"):
        if result_of(r) is not None:
            reference.setdefault(r["instance"], result_of(r))
        walls[r["instance"]] = max(
            walls.get(r["instance"], 0.0), r.get("wall", 0.0)
        )
    fields = (
        ("pair", "instance", "side", "rep")
        if plan and len(plan[0]) == 4
        else ("pass", "instance", "side")
    )
    begin = time.monotonic()
    ran = 0
    last = None
    with tempfile.TemporaryDirectory() as tmp, open(path, "a") as f:

        def write(record):
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())

        def gpu_is_free():
            """Look at the GPU; with another process on it, void the run before."""
            gpu = None if args.no_gpu_check else m2_common.gpu_state()
            if not gpu or not gpu["apps"]:
                return True, gpu
            say("another process is on the GPU: %s" % gpu["apps"])
            if last is not None:
                marker = dict(header)
                marker.update(zip(fields, last))
                marker["host"] = machine["host"]
                marker["gpu"] = machine["gpu"]
                marker["void"] = (
                    "another process on the GPU after the run: %s"
                    % gpu["apps"]
                )
                write(marker)
                say("%s side %s: void" % (last[1], last[2]))
            return False, gpu

        for key in plan:
            if key in done:
                continue
            instance, side = key[1], key[2]
            used = time.monotonic() - begin
            if ran > 0 and used + expected_of(instance, walls) > args.budget:
                say("chunk: %d runs in %.0f s, more is left" % (ran, used))
                return 3 if gpu_is_free()[0] else 5
            if past(args.until):
                say(
                    "chunk: %d runs, the deadline %s has passed"
                    % (ran, args.until)
                )
                # The run before is looked at here too: no later look would void it.
                gpu_is_free()
                return 4
            free, gpu = gpu_is_free()
            if not free:
                return 5
            record = dict(header)
            record.update(zip(fields, key))
            record.update(
                {
                    "node": machine["node"],
                    "host": machine["host"],
                    "gpu": machine["gpu"],
                    "cpus": machine["cpus"],
                    "cpu_list": machine["cpu_list"],
                    "load": list(os.getloadavg()),
                    "gpu_before": gpu,
                    "tool_checksum": by_side[side]["checksum"][:16],
                    "start": time.strftime("%FT%TZ", time.gmtime()),
                }
            )
            dump = str(Path(dumps) / (instance + ".csr"))
            record.update(
                run_tool(
                    tmp, [by_side[side]["tool"], dump] + by_side[side]["args"]
                )
            )
            result = result_of(record)
            if (
                result is not None
                and reference.setdefault(instance, result) != result
            ):
                record["hash_differs"] = True
                say(
                    "%s side %s: status, sizes or hash differ from the first run"
                    % (instance, side)
                )
            write(record)
            done[key] = record
            walls[instance] = max(walls.get(instance, 0.0), record["wall"])
            last = key
            ran += 1
        if not gpu_is_free()[0]:
            return 5
    left = [k for k in plan if k not in done]
    say(
        "chunk: %d runs in %.0f s, %d left, load %.2f %.2f %.2f"
        % ((ran, time.monotonic() - begin, len(left)) + os.getloadavg())
    )
    return 3 if left else 0


def expected_seconds(entries):
    """Return a function: the seconds a run of an instance is expected to take."""
    nnz = {e["name"]: e["nnz"] for e in entries}

    def expected(instance, walls):
        if walls.get(instance):
            return 1.3 * walls[instance] + 0.1
        return 1.0 + 3e-7 * nnz.get(instance, 0)

    return expected


def setup(args):
    """Return what chunk and plan need of a series."""
    entries = m2_common.entries_of(args.set, args.testbed, args.only)
    names = [e["name"] for e in entries]
    sides = sides_of(args)
    wanted = (
        args.sides.split(",") if args.sides else [s["side"] for s in sides]
    )
    order_sides = [s["side"] for s in sides if s["side"] in wanted]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dumps = args.dumps or m2_common.dumps_of(args.set)
    return entries, names, sides, order_sides, out, dumps


def chunk(args):
    """Run what fits into the budget of a series."""
    entries, names, sides, order_sides, out, dumps = setup(args)
    series_file(out, args.set, sides, order_sides, args)
    plan = build_plan(names, order_sides, args.passes)
    header = {"series": args.series, "set": args.set}
    path = out / (args.set + ".runs.jsonl")
    return run_plan(
        args, path, plan, sides, dumps, header, expected_seconds(entries)
    )


def show_plan(args):
    """Print the runs that are left."""
    entries, names, sides, order_sides, out, _ = setup(args)
    plan = build_plan(names, order_sides, args.passes)
    done, voids = read_done(
        out / (args.set + ".runs.jsonl"), args.retry_errors
    )
    left = [k for k in plan if k not in done]
    expected = expected_seconds(entries)
    walls = {}
    for r in done.values():
        walls[r["instance"]] = max(
            walls.get(r["instance"], 0.0), r.get("wall", 0.0)
        )
    print(
        "%s %s: %d runs in the plan, %d done (%d with an error, %d voided runs), %d left, "
        "about %.0f s"
        % (
            args.series,
            args.set,
            len(plan),
            len(done),
            sum(1 for r in done.values() if "error" in r),
            sum(voids.values()),
            len(left),
            sum(expected(k[1], walls) for k in left),
        )
    )
    for side in sides:
        print(
            "  %-3s %s %s"
            % (side["side"], side["tool"], " ".join(side["args"]))
        )
    return 0


def failed_runs(path):
    """Return the numbers of runs with an error and with another result than the first."""
    done, _ = read_done(path)
    errors = sum(1 for r in done.values() if "error" in r or r.get("void"))
    differ = sum(1 for r in done.values() if r.get("hash_differs"))
    return errors, differ


def loop(args, mode, path):
    """Call a chunk mode under the node lock until nothing is left."""
    machine = m2_common.machine()
    say(
        "%s on %s (%s), GPU %s, %d CPUs (%s), load %.2f %.2f %.2f"
        % (
            (" ".join(sys.argv[1:]), machine["node"] or "?", machine["host"])
            + (machine["gpu"] or "none", machine["cpus"], machine["cpu_list"])
            + os.getloadavg()
        )
    )
    command = [sys.executable, os.path.abspath(__file__), mode] + sys.argv[2:]
    if not args.no_lock:
        command = ["bash", str(LOCK), LABEL] + command
    failures = busy = 0
    while True:
        code = subprocess.run(command).returncode
        if code == 0:
            errors, differ = failed_runs(path)
            say(
                "done: %d runs with an error, %d with another result"
                % (errors, differ)
            )
            return 1 if errors or differ else 0
        if code == 4:
            say("stopped at the deadline")
            return 4
        if code == 5:
            busy += 1
            if busy > args.busy_limit:
                say("another process stayed on the GPU: stopped")
                return 5
            time.sleep(args.busy_pause)
            continue
        busy = 0
        if code != 3:
            failures += 1
            say("the chunk ended with exit code %d" % code)
            if code == 1 or failures >= 3:
                return 1
        time.sleep(args.pause)


def confirm_setup(args):
    """Return the cells, the sets with their pairs, and the output directory of confirm."""
    import m2_gate

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "confirm_plan.json"
    if plan_path.is_file():
        with open(plan_path) as f:
            stored = json.load(f)
        if os.path.abspath(stored["series_directory"]) != os.path.abspath(
            args.directory
        ):
            sys.exit(
                "%s is the plan of another series: %s"
                % (plan_path, stored["series_directory"])
            )
        return stored, out
    series = m2_gate.load_series(args.directory)
    cells = m2_gate.failing_cells(series)
    stored = {
        "series_directory": str(args.directory),
        "runs": args.runs,
        "time": time.strftime("%FT%TZ", time.gmtime()),
        "cells": cells,
    }
    tmp = plan_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(stored, indent=1) + "\n")
    os.replace(tmp, plan_path)
    say(
        "%d failing cells: the confirmation is fixed in %s"
        % (len(cells), plan_path)
    )
    return stored, out


def confirm_chunk(args):
    """Run what fits into the budget of the confirmation."""
    stored, out = confirm_setup(args)
    code = 0
    for set_name in sorted({c["set"] for c in stored["cells"]}):
        pairs = sorted(
            {
                (c["instance"], c["side"], c["host"])
                for c in stored["cells"]
                if c["set"] == set_name
            }
        )
        with open(Path(args.directory) / (set_name + ".series.json")) as f:
            description = json.load(f)
        sides = description["sides"]
        for side in sides:
            if run_info.file_checksum(side["tool"]) != side["checksum"]:
                sys.exit(
                    "the tool of side %s changed since the series"
                    % side["side"]
                )
        entries = m2_common.entries_of(set_name, args.testbed, None)
        plan = confirm_plan(pairs, stored["runs"])
        header = {"series": "confirm", "set": set_name}
        dumps = args.dumps or m2_common.dumps_of(set_name)
        path = out / (set_name + ".confirm.jsonl")
        code = run_plan(
            args, path, plan, sides, dumps, header, expected_seconds(entries)
        )
        if code != 0:
            return code
    return code


def confirm(args):
    """The confirmation of the failing cells of a series, under the node lock."""
    stored, out = confirm_setup(args)
    if not stored["cells"]:
        say("no failing cell: nothing to confirm")
        return 0
    code = 0
    for set_name in sorted({c["set"] for c in stored["cells"]}):
        (out / (set_name + ".confirm.jsonl")).touch()
    code = loop(args, "confirm-chunk", out / "none")
    for set_name in sorted({c["set"] for c in stored["cells"]}):
        errors, differ = failed_runs(out / (set_name + ".confirm.jsonl"))
        code = 1 if errors or differ else code
    return code


def summary(args):
    """Write per set and side a summary in the form of run_engine.py: the fastest pass."""
    directory = Path(args.directory)
    written = 0
    for path in sorted(directory.glob("*.runs.jsonl")):
        set_name = path.name[: -len(".runs.jsonl")]
        bands = {}
        if set_name in m2_common.SETS:
            bands = {
                e["name"]: e.get("band")
                for e in m2_common.entries_of(set_name, args.testbed)
            }
        # The runs that count, as the gate reads them: of several lines of one run the last
        # one, and no run that a line with "void" took back.
        last = {}
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                last[key_of(r)] = r
        records = {}
        for r in last.values():
            if "report" in r and not r.get("void"):
                records.setdefault(r["side"], {}).setdefault(
                    r["instance"], []
                ).append(r)
        description = {}
        if (directory / (set_name + ".series.json")).is_file():
            with open(directory / (set_name + ".series.json")) as f:
                description = json.load(f)
        for side, by_instance in sorted(records.items()):
            instances = []
            for name, runs in by_instance.items():
                best = min(runs, key=lambda r: r["report"]["seconds"])
                report = best["report"]
                row = {
                    "name": name,
                    "band": bands.get(name),
                    "rows": report["original"]["rows"],
                    "cols": report["original"]["cols"],
                    "nnz": report["original"]["nnz"],
                    "status": report["status"],
                    "reduced": report["reduced"],
                    "seconds": report["seconds"],
                    "all_seconds": [r["report"]["seconds"] for r in runs],
                    "hash": report["hash"],
                    "same_hash": len({r["report"]["hash"] for r in runs}) == 1,
                    "runs": [
                        {
                            "pass": r.get("pass"),
                            "start_time": r.get("start"),
                            "wall_seconds": r["wall"],
                        }
                        for r in runs
                    ],
                }
                for key in (
                    "rounds",
                    "rebuilds",
                    "rules",
                    "seconds_outside_rules",
                    "state_build",
                ):
                    if key in report:
                        row[key] = report[key]
                instances.append(row)
            target = directory / "summary" / ("%s_%s" % (set_name, side))
            target.mkdir(parents=True, exist_ok=True)
            text = {
                "series": description.get("series"),
                "set": set_name,
                "side": side,
                "tool": next(
                    (
                        s
                        for s in description.get("sides", [])
                        if s["side"] == side
                    ),
                    None,
                ),
                "machine": description.get("machine"),
                "instances": instances,
            }
            (target / "summary.json").write_text(
                json.dumps(text, indent=1) + "\n"
            )
            written += 1
            print(
                "%s: %d instances" % (target / "summary.json", len(instances))
            )
    return 0 if written else 1


def compact(args):
    """Write the compact table of every file of records of a directory."""
    directory = Path(args.directory)
    files = sorted(directory.glob("*.runs.jsonl")) + sorted(
        directory.glob("*.confirm.jsonl")
    )
    for path in files:
        rows = m2_common.read_runs(path)
        suffix = (
            ".runs.csv.gz"
            if path.name.endswith(".runs.jsonl")
            else ".confirm.csv.gz"
        )
        table = path.with_name(path.name.rsplit(".", 2)[0] + suffix)
        m2_common.write_compact(table, rows)
        print("%s: %d runs" % (table, len(rows)))
    return 0 if files else 1


def show_order(args):
    """Print the order of the sides of a series and how often each side follows each other."""
    sides = [s[0] for s in SERIES[args.series]]
    orders = m2_common.side_orders(sides, args.passes)
    for p, order in enumerate(orders, start=1):
        print("pass %d: %s" % (p, " ".join(order)))
    for across in (False, True):
        counts = m2_common.follow_counts(orders, across)
        print(
            "right after (row) runs (column)%s:"
            % (
                ", the last side of an instance before the first of the next included"
                if across
                else ""
            )
        )
        print("     " + " ".join("%3s" % s for s in sides))
        for a in sides:
            cells = [
                "  -" if a == b else "%3d" % counts.get((a, b), 0)
                for b in sides
            ]
            print("%4s %s" % (a, " ".join(cells)))
    ok = m2_common.balanced(orders)
    print(
        "each side follows each other side equally often: %s"
        % ("yes" if ok else "no")
    )
    return 0 if ok else 1


def main():
    """Parse the command line and run the mode."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    modes = [
        "drive",
        "chunk",
        "plan",
        "confirm",
        "confirm-chunk",
        "summary",
        "compact",
        "order",
    ]
    parser.add_argument("mode", choices=modes)
    parser.add_argument(
        "directory", nargs="?", help="of confirm, summary and compact"
    )
    parser.add_argument("--series", choices=sorted(SERIES))
    parser.add_argument("--set", choices=SETS)
    parser.add_argument("--out")
    parser.add_argument("--passes", type=int)
    parser.add_argument(
        "--runs", type=int, default=8, help="of confirm: more runs per side"
    )
    parser.add_argument("--only")
    parser.add_argument("--sides")
    parser.add_argument(
        "--tool", action="append", help="<side or build>=<path>"
    )
    parser.add_argument("--args", action="append", help='<side>="<arguments>"')
    parser.add_argument(
        "--no-pre15", action="store_true", help="side P is the base build"
    )
    parser.add_argument("--dumps", help="the directory of the dumps")
    parser.add_argument("--testbed", help="the list of the set")
    parser.add_argument("--budget", type=float, default=600.0)
    parser.add_argument("--pause", type=float, default=5.0)
    parser.add_argument("--busy-pause", type=float, default=60.0)
    parser.add_argument("--busy-limit", type=int, default=30)
    parser.add_argument(
        "--until", help="UTC time HH:MM after which no run starts"
    )
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--no-lock", action="store_true")
    parser.add_argument("--no-gpu-check", action="store_true")
    args = parser.parse_args()
    if args.mode in ("summary", "compact", "confirm", "confirm-chunk"):
        if not args.directory:
            parser.error("%s needs a directory" % args.mode)
        if args.mode == "summary":
            return summary(args)
        if args.mode == "compact":
            return compact(args)
        if not args.out:
            parser.error("confirm needs --out")
        return confirm(args) if args.mode == "confirm" else confirm_chunk(args)
    if not args.series:
        parser.error("--series is required")
    if args.passes is None:
        args.passes = DEFAULT_PASSES[args.series]
    if args.mode == "order":
        return show_order(args)
    if not args.set or not args.out:
        parser.error("--set and --out are required")
    if args.mode == "drive":
        order_sides = setup(args)[3]
        orders = m2_common.side_orders(order_sides, args.passes)
        if not m2_common.balanced(orders):
            say(
                "%d sides in %d passes: no side follows each other side equally often"
                % (len(order_sides), args.passes)
            )
        return loop(args, "chunk", Path(args.out) / (args.set + ".runs.jsonl"))
    return {"chunk": chunk, "plan": show_plan}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
