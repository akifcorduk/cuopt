# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attack on the gate scripts of milestone M2 of the GPU plan, kept as tests.

    python3 tools/m2_review_test.py [<part of a test name>] [--keep <directory>]

A second set of tests beside m2_selftest.py, written by the review of the scripts with series
of its own: another time model, its own records, its own stand-in tools, and its own
recomputation of the tables and of the crossover rule. Nothing of m2_selftest.py is used. A
gate script that passes a failing series is the worst defect of the milestone, so every case
names the exit code that the M2 spec (section 6) asks, and the bounds are met exactly and
missed by the smallest amount:

  the off position      1.02 times A in every size class, at the bound (the sums are exact
                        binary numbers) and one unit in the last place above it
  clause 4              the larger of 5% and 2 ms, each binding, at the bound and one unit in
                        the last place above; each of the eight readings alone; the three sets
  clause 5              equal sums, one microsecond below and above, against B and against A,
                        on the 240 and on the 40; the release; the instance at the threshold
  the confirmation      eight runs of each side, once: a second confirmation, a run written
                        twice, another result than the series, a trial with another number
  what is refused       a missing instance, pass, side or set; a run written twice; seconds
                        that are NaN, infinite, negative, 0 or absent; parts of the state
                        seconds that do not add up; a negative host part; a fallback; the
                        wrong builder; two hosts; no host; another hash without the driver's mark
  the tables            three tables of a noisy series against sums computed here; the
                        crossover, the break-even and the threshold with its margin against a
                        brute-force form of the spec's sentences on random instance lists
  the other scripts     m2_hashes.py, m2_arrays.py, m2_seeds.py (a planted difference in one
                        instance of three; a silent fallback; the other memory path; a build
                        hash of 0), m2_time.py summary (a voided run), analysis/overheads.py
                        (parts that do not add up), m2_handmade.py (a line before the M line)

Prints one line per test; exit code 1 when one fails.
"""

import copy
import csv
import hashlib
import json
import os
import random
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import m2_common
import m2_gate
import m2_handmade
import m2_time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
THRESHOLD = 1_300_000
CLASSES = (
    "< 5e4",
    "5e4 to 1e5",
    "1e5 to 2e5",
    "2e5 to 1e6",
    "1e6 to 1e7",
    ">= 1e7",
)
BOUNDS = (0, 50_000, 100_000, 200_000, 1_000_000, 10_000_000)
ORDERS = {
    "off": ("APGH", "PHAG", "HGPA", "GAHP"),
    "on": ("ABDC", "BCAD", "CDBA", "DACB"),
}
TESTS = []
ROOT = None


def test(function):
    TESTS.append(function)
    return function


def check(condition, text):
    if not condition:
        raise AssertionError(text)


def next_up(x):
    """Return the next double above a positive double."""
    return struct.unpack(
        "<d",
        struct.pack("<q", struct.unpack("<q", struct.pack("<d", x))[0] + 1),
    )[0]


def fresh(name):
    path = ROOT / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def run(script, *args, env=None, where=HERE):
    full = dict(os.environ)
    full.update(env or {})
    done = subprocess.run(
        [sys.executable, str(where / script)] + [str(a) for a in args],
        capture_output=True,
        text=True,
        env=full,
    )
    return done.returncode, done.stdout + done.stderr


def want(result, code, *needles, absent=(), label=""):
    got, text = result
    check(
        got == code,
        "%s: exit code %d, the spec asks %d:\n%s"
        % (label, got, code, text[-1200:]),
    )
    for needle in needles:
        check(
            needle in text,
            "%s: the output lacks %r:\n%s" % (label, needle, text[-1200:]),
        )
    for needle in absent:
        check(needle not in text, "%s: the output holds %r" % (label, needle))


# ---- the lists, read here ----


def read_lists():
    with open(PROJECT / "testbed" / "testbed.json") as f:
        testbed = json.load(f)
    with open(PROJECT / "testbed" / "benchmark240.json") as f:
        bench = json.load(f)
    return {
        "bench240": bench["main"] + bench["status"],
        "dev31": [e for e in testbed["main"] if e["where"] == "dev"],
        "large9": [e for e in testbed["main"] if e["where"] == "dev-large"],
    }


LISTS = read_lists()


def klass(nnz):
    return max(k for k, bound in enumerate(BOUNDS) if nnz >= bound)


def by_class(set_name):
    out = {}
    for e in LISTS[set_name]:
        out.setdefault(klass(e["nnz"]), []).append(e)
    return out


def entry(set_name, name):
    return next(e for e in LISTS[set_name] if e["name"] == name)


def first_between(set_name, low, high):
    """The instance of a set with low <= nonzeros < high that is first by name."""
    return sorted(
        (e for e in LISTS[set_name] if low <= e["nnz"] < high),
        key=lambda e: e["name"],
    )[0]


# ---- a made-up engine: whole = 3e-4 + 2.5e-7 nnz + state; host state 2e-5 + 6e-8 nnz; device
# state 0.03 + 2e-8 nnz (the device wins from 7.5e5 nonzeros) ----


def host_state(nnz):
    return 2e-5 + 6e-8 * nnz


def device_state(nnz):
    return 0.03 + 2e-8 * nnz


def other(nnz):
    return 3e-4 + 2.5e-7 * nnz


def record(series, set_name, p, e, side, threshold=THRESHOLD):
    nnz = e["nnz"]
    device = side == "D" or (side == "C" and nnz >= threshold)
    state = device_state(nnz) if device else host_state(nnz)
    outside = {
        "state": state,
        "start": 1e-6,
        "storage": 0.0,
        "finish": 2e-6,
        "hash": 1e-6,
    }
    report = {
        "status": "reduced",
        "original": {"rows": e["rows"], "cols": e["cols"], "nnz": nnz},
        "reduced": {
            "rows": max(e["rows"] - 1, 0),
            "cols": e["cols"],
            "nnz": nnz,
        },
        "seconds": other(nnz) + state,
        "seconds_outside_rules": outside,
        "hash": hashlib.sha1(e["name"].encode()).hexdigest()[:16],
        "rounds": 2,
        "rebuilds": 0,
        "rules": {},
    }
    if side != "A":
        shares = (
            (0.1, 0.05, 0.3, 0.05, 0.2, 0.2, 0.1, 0.0)
            if device
            else (0, 0, 0, 0, 0, 0, 1, 0)
        )
        for part, share in zip(m2_common.STATE_PARTS, shares):
            outside[part] = share * state
        outside["state_release"] = 5e-10 * nnz
        report["state_build"] = {
            "built_by": "device" if device else "host",
            "fallback": "none",
            "memory_path": "pinned" if device else "automatic",
            "state_build": {"C": "auto", "D": "device"}.get(side, "host"),
            "state_build_min_nnz": threshold,
            "host_arrays": "zero_filled",
            "huge_pages": False,
            "minor_faults": 7,
            "bytes_uploaded": 12 * nnz if device else 0,
            "bytes_downloaded": 28 * nnz if device else 0,
            "device_bytes_peak": 60 * nnz if device else 0,
            "device_bytes_planned": 64 * nnz + 4096 if device else 0,
            "host_bytes": 28 * nnz if device else 0,
        }
        if side not in ("P", "H"):
            report["state_build"].update(
                {"context_seconds": 0.5, "warm_up_seconds": 0.04}
            )
    return {
        "series": series,
        "set": set_name,
        "pass": p,
        "instance": e["name"],
        "side": side,
        "node": "review",
        "host": "review-host",
        "gpu": "H200 GPU-review",
        "cpus": 28,
        "cpu_list": "0-27",
        "load": [0.5, 0.5, 0.5],
        "gpu_before": {"memory_mib": 0.0, "utilization": 0.0, "apps": []},
        "tool_checksum": "0123456789abcdef",
        "start": "2026-11-29T12:00:00Z",
        "wall": report["seconds"] + 0.6,
        "returncode": 0,
        "report": report,
    }


CLEAN = {}


def series(kind, threshold=THRESHOLD):
    """Return {set: [records]} of a series that meets every clause (a copy)."""
    key = (kind, threshold)
    if key not in CLEAN:
        CLEAN[key] = {
            s: [
                record(kind, s, p, e, side, threshold)
                for p, order in enumerate(ORDERS[kind], start=1)
                for e in LISTS[s]
                for side in order
            ]
            for s in LISTS
        }
    return copy.deepcopy(CLEAN[key])


def pick(recs, set_name=None, instance=None, side=None, passes=None):
    for s, rows in recs.items():
        if set_name and s != set_name:
            continue
        for r in rows:
            if instance and r["instance"] != instance:
                continue
            if side and r["side"] != side:
                continue
            if passes and r["pass"] not in passes:
                continue
            yield r


def drop(recs, pred):
    for s in recs:
        recs[s] = [r for r in recs[s] if not pred(s, r)]
    return recs


def set_whole(r, seconds):
    r["report"]["seconds"] = seconds


def set_state(r, seconds, keep_whole=False):
    """Set the state seconds with their parts in proportion; the rest of the call stays."""
    o = r["report"]["seconds_outside_rules"]
    old = o["state"]
    if not keep_whole:
        r["report"]["seconds"] += seconds - old
    for k in list(o):
        if k.startswith("state_") and k != "state_release":
            o[k] = (
                o[k] / old * seconds
                if old > 0
                else (seconds if k == "state_host" else 0.0)
            )
    o["state"] = seconds


def smallest(recs, set_name, name, side, metric, passes=(1, 2, 3, 4)):
    return min(
        value(r, metric) for r in pick(recs, set_name, name, side, passes)
    )


def value(r, metric):
    o = r["report"]["seconds_outside_rules"]
    if metric == "whole":
        return r["report"]["seconds"]
    if metric == "state":
        return o["state"]
    return r["report"]["seconds"] + (o.get("state_release") or 0.0)


def write(directory, recs, kind="runs"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for s, rows in recs.items():
        with open(directory / ("%s.%s.jsonl" % (s, kind)), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return directory


def gate(mode, recs, *args, confirm=None, name="gate"):
    directory = write(fresh(name), recs)
    extra = list(args)
    if confirm is not None:
        extra += [
            "--confirm",
            write(fresh(name + "_confirm"), confirm, "confirm"),
        ]
    return run("m2_gate.py", mode, directory, *extra)


def cases(mode, table):
    """Run (label, records, exit code, needles, arguments) and check every one."""
    for label, recs, code, needles, args in table:
        want(gate(mode, recs, *args), code, *needles, label=label)


# ---- the off position ----


@test
def off_position_at_the_bound_in_every_class():
    """Every class, sides H and G: exactly 1.02 times A holds, one unit in the last place fails.

    Whole-call seconds of 16 s on every side make the sum of A the exact number 16 n; one
    instance of the side carries the excess, so that the side's sum is the double 1.02 * 16 n
    itself in any order of the addition.
    """
    want(
        gate("off", series("off")),
        0,
        "the off position holds",
        label="a clean series",
    )
    for k, entries in sorted(by_class("bench240").items()):
        names = {e["name"] for e in entries}
        n = len(entries)
        at = 1.02 * (16.0 * n)
        for side, excess in (("H", at), ("G", next_up(at))):
            recs = series("off")
            del recs["dev31"], recs["large9"]
            for r in pick(recs, "bench240"):
                if r["instance"] in names:
                    set_whole(r, 16.0)
            for r in pick(
                recs, "bench240", instance=entries[0]["name"], side=side
            ):
                set_whole(r, excess - 16.0 * (n - 1))
            label = "class %s (%d instances), side %s at %.17g of %.17g" % (
                CLASSES[k],
                n,
                side,
                excess,
                at,
            )
            if excess == at:
                want(
                    gate("off", recs), 0, "the off position holds", label=label
                )
            else:
                want(
                    gate("off", recs),
                    1,
                    "MISS: the 240, class %s: side G" % CLASSES[k],
                    "a miss of G alone",
                    label=label,
                )


@test
def off_position_with_one_instance_in_a_class():
    """A class of one instance, through the functions: the smallest class of the 240 holds two."""
    check(
        min(len(v) for v in by_class("bench240").values()) == 2,
        "the smallest class of the 240",
    )
    sizes = (10_000, 60_000, 150_000, 500_000, 5_000_000, 50_000_000)
    for excess, holds in ((1.02 * 16.0, True), (next_up(1.02 * 16.0), False)):
        rows = []
        for k, nnz in enumerate(sizes):
            e = {"name": "one%d" % k, "rows": 10, "cols": 10, "nnz": nnz}
            for p, order in enumerate(ORDERS["off"], start=1):
                for side in order:
                    r = record("off", "bench240", p, e, side)
                    set_whole(r, excess if (side == "G" and k == 3) else 16.0)
                    rows.append(m2_common.typed(m2_common.flat_row(r)))
        made = m2_gate.series_t({"bench240": rows})
        check(
            not m2_gate.problems(made, required=(), lists=False),
            "the made-up set is refused",
        )
        table, ok = m2_gate.off_position(made)
        check(
            len(table) == 12 and all(row[1] == 1 for row in table),
            "one instance in every class",
        )
        check(
            ok == holds,
            "one instance in a class at %.17g: holds %s" % (excess, ok),
        )


@test
def off_position_what_is_no_condition():
    recs = series("off")
    for r in pick(recs, side="P"):
        set_whole(r, 2.0 * r["report"]["seconds"])
    for s in ("dev31", "large9"):
        for r in pick(recs, s, side="H"):
            set_whole(r, 2.0 * r["report"]["seconds"])
    want(gate("off", recs), 0, label="P and the 40 twice as slow")
    recs = series("off")
    del recs["dev31"], recs["large9"]
    want(gate("off", recs), 0, label="the 240 alone")
    # The smallest over four passes: a side that is slow in three of them holds by the rule,
    # and the range per pass shows it.
    recs = series("off")
    for r in pick(recs, "bench240", side="H", passes=(1, 2, 3)):
        set_whole(r, 1.5 * r["report"]["seconds"])
    want(
        gate("off", recs),
        0,
        "1.000 (1.000 to 1.500)",
        label="H slow in three passes",
    )
    recs = series("off")
    for r in pick(recs, "bench240", side="H"):
        set_whole(r, 1.5 * r["report"]["seconds"])
    want(
        gate("off", recs),
        1,
        "a miss of H is repaired",
        label="H slow in four passes",
    )


def refusals(kind, mode, big, side=None):
    """The series that every mode must refuse: (label, records, needle)."""
    victim = sorted(by_class("bench240")[3], key=lambda e: e["name"])[5][
        "name"
    ]
    side = side or ("H" if kind == "off" else "C")
    fell = (
        "calls that fell back to the host: 1"
        if mode == "default"
        else "1 fallbacks"
    )
    out = []

    def add(label, recs, needle="REFUSED"):
        out.append((label, recs, 1, (needle,), ()))

    add(
        "a missing instance",
        drop(
            series(kind),
            lambda s, r: s == "bench240" and r["instance"] == victim,
        ),
        "instances of the list were not run",
    )
    add(
        "a missing run",
        drop(
            series(kind),
            lambda s, r: s == "bench240"
            and r["instance"] == victim
            and r["side"] == side
            and r["pass"] == 4,
        ),
        "1 runs of passes 1 to 4 are missing",
    )
    add(
        "a side with three passes",
        drop(
            series(kind),
            lambda s, r: s == "bench240"
            and r["side"] == side
            and r["pass"] == 2,
        ),
        "240 runs of passes 1 to 4 are missing",
    )
    add(
        "three passes",
        drop(series(kind), lambda s, r: r["pass"] == 4),
        "runs of passes 1 to 4 are missing",
    )
    add(
        "no runs of the side",
        drop(series(kind), lambda s, r: r["side"] == side),
        "no runs of side %s" % side,
    )
    add(
        "a size class left out",
        drop(
            series(kind),
            lambda s, r: s == "bench240"
            and klass(r["report"]["original"]["nnz"]) == 5,
        ),
        "2 instances of the list were not run",
    )
    recs = series(kind)
    del recs["bench240"]
    add("no runs of the 240", recs, "no runs of the set bench240")
    # A run written twice: slow, then fast. The driver never runs a run again that it did
    # not take back, so two results of one run are no series.
    recs, extra = series(kind), []
    for r in pick(recs, "bench240", instance=big, side=side):
        extra.append(copy.deepcopy(r))
        set_whole(r, 1.2 * r["report"]["seconds"])
    recs["bench240"] += extra
    add("a run written twice", recs, "4 runs with two results")
    for label, change in (
        ("NaN seconds in one run", lambda r: set_whole(r, float("nan"))),
        ("infinite seconds in one run", lambda r: set_whole(r, float("inf"))),
        ("negative seconds in one run", lambda r: set_whole(r, -1.0)),
        ("seconds of 0 in one run", lambda r: set_whole(r, 0.0)),
        ("no seconds in one run", lambda r: set_whole(r, None)),
        (
            "NaN state seconds",
            lambda r: r["report"]["seconds_outside_rules"].update(
                state=float("nan")
            ),
        ),
        (
            "no state seconds",
            lambda r: r["report"]["seconds_outside_rules"].pop("state"),
        ),
        (
            "state seconds above the whole call",
            lambda r: set_state(
                r, 2.0 * r["report"]["seconds"], keep_whole=True
            ),
        ),
        (
            "a negative host part",
            lambda r: r["report"]["seconds_outside_rules"].update(
                state_host=-0.001
            ),
        ),
        (
            "parts that do not add up",
            lambda r: r["report"]["seconds_outside_rules"].update(
                state_landing=0.5
                * r["report"]["seconds_outside_rules"]["state"]
            ),
        ),
    ):
        recs = series(kind)
        change(
            next(pick(recs, "bench240", instance=big, side=side, passes=(2,)))
        )
        add(label, recs, "1 runs without a result")
    recs = series(kind)
    next(pick(recs, "dev31", side=side, passes=(3,)))["host"] = "another-host"
    add("two hosts", recs, "more than one host")
    recs = series(kind)
    next(pick(recs, "large9", side="A", passes=(1,)))["gpu"] = "H200 GPU-other"
    add("two GPUs", recs, "more than one GPU")
    recs = series(kind)
    for r in pick(recs):
        r["host"] = ""
    add("no host named", recs, "runs that name no host")
    recs = series(kind)
    r = next(pick(recs, "bench240", instance=big, side=side, passes=(2,)))
    del r["report"]
    r["error"] = "exit code 3"
    add("a run with an error", recs, "1 runs without a result")
    recs = series(kind)
    r = next(pick(recs, "bench240", instance=big, side=side, passes=(2,)))
    marker = {
        k: r[k]
        for k in ("series", "set", "pass", "instance", "side", "host", "gpu")
    }
    marker["void"] = "another process on the GPU after the run"
    recs["bench240"].append(marker)
    add("a run taken back and not run again", recs, "1 runs without a result")
    for label, key, other_value in (
        ("another hash", "hash", "f" * 16),
        ("another status", "status", "infeasible"),
    ):
        recs = series(kind)
        next(pick(recs, "bench240", instance=big, side=side, passes=(2,)))[
            "report"
        ][key] = other_value
        add(
            label + " without the driver's mark",
            recs,
            "1 runs with another status, size or hash",
        )
    recs = series(kind)
    next(pick(recs, "bench240", instance=big, side=side, passes=(2,)))[
        "report"
    ]["reduced"]["rows"] += 1
    add(
        "another reduced size without the driver's mark",
        recs,
        "1 runs with another status, size or hash",
    )
    recs = series(kind)
    next(pick(recs, "bench240", instance=big, side=side, passes=(2,)))[
        "hash_differs"
    ] = True
    add("the driver's mark", recs, "1 runs with another status, size or hash")
    recs = series(kind)
    build = next(
        pick(
            recs,
            "bench240",
            instance=big,
            side="G" if kind == "off" else "C",
            passes=(2,),
        )
    )["report"]["state_build"]
    build.update(built_by="host_after_device", fallback="device_memory")
    add("a fallback", recs, fell)
    recs = series(kind)
    o = next(
        pick(
            recs,
            "bench240",
            instance=big,
            side="G" if kind == "off" else "B",
            passes=(2,),
        )
    )["report"]["seconds_outside_rules"]
    o["state_host"] -= 0.5 * o["state"]
    o["state_failed_attempt"] = 0.5 * o["state"]
    add("seconds of a failed attempt under the builder 'host'", recs, fell)
    # One build per side over the whole series: the three sets are three commands.
    recs = series(kind)
    next(pick(recs, "dev31", side=side, passes=(3,)))["tool_checksum"] = (
        "f" * 16
    )
    add(
        "a side with two tool binaries",
        recs,
        "side %s ran with more than one tool binary" % side,
    )
    return out


@test
def off_position_what_is_refused():
    big = first_between("bench240", 800_000, THRESHOLD)["name"]
    cases("off", refusals("off", "off", big))
    recs = series("off")
    for r in pick(recs, "bench240", side="G"):
        r["report"]["state_build"]["built_by"] = "device"
    want(
        gate("off", recs),
        1,
        "runs with a state build that is not the side's",
        label="side G built by the device",
    )
    # A line that was cut while it was written is a missing run.
    directory = write(fresh("cut"), series("off"))
    path = directory / "bench240.runs.jsonl"
    lines = path.read_text().splitlines()
    lines[-1] = lines[-1][: len(lines[-1]) // 2]
    path.write_text("\n".join(lines) + "\n")
    want(
        run("m2_gate.py", "off", directory),
        1,
        "1 runs of passes 1 to 4 are missing",
        label="a cut line",
    )


@test
def crossover_what_is_refused():
    big = first_between("bench240", 800_000, THRESHOLD)["name"]
    want(
        gate("crossover", series("on")),
        0,
        "clause 3 holds",
        label="a clean series",
    )
    cases("crossover", refusals("on", "crossover", big, side="D"))
    recs = series("on")
    next(pick(recs, "bench240", instance=big, side="D", passes=(2,)))[
        "report"
    ]["state_build"]["built_by"] = "host"
    want(
        gate("crossover", recs),
        1,
        "1 runs with a state build that is not the side's",
        label="side D built by the host",
    )
    # Side C is no side of the crossover.
    want(
        gate("crossover", drop(series("on"), lambda s, r: r["side"] == "C")),
        0,
        label="no runs of side C",
    )


# ---- clause 4 ----

BIG = first_between(
    "bench240", 800_000, THRESHOLD
)  # host code on side C; 5% binds
TINY = first_between("bench240", 1_000, 20_000)  # 2 ms binds


@test
def clause_4_at_the_bound_and_one_step_above():
    want(
        gate("default", series("on")),
        0,
        "the gate of the time clauses (written): holds",
        label="a clean series",
    )
    for inst, binding in ((BIG, "5%"), (TINY, "2 ms")):
        for metric in ("whole", "state"):
            base = series("on")
            host = smallest(base, "bench240", inst["name"], "A", metric)
            limit = max(1.05 * host, host + 0.002)
            check(
                (1.05 * host >= host + 0.002) == (binding == "5%"),
                "%s does not bind on %s" % (binding, inst["name"]),
            )
            for label, seconds, code in (
                ("at", limit, 0),
                ("above", next_up(limit), 1),
            ):
                recs = copy.deepcopy(base)
                for r in pick(
                    recs, "bench240", instance=inst["name"], side="C"
                ):
                    if metric == "whole":
                        set_whole(r, seconds)
                    else:
                        # The state seconds alone: the whole call stays inside its own bound.
                        set_state(r, seconds, keep_whole=True)
                        set_whole(
                            r, max(r["report"]["seconds"], seconds + 1e-5)
                        )
                text = (
                    "%s binding, %s seconds %s the bound (%.17g against %.17g)"
                    % (binding, metric, label, seconds, host)
                )
                result = gate("default", recs)
                want(result, code, label=text)
                if code:
                    check(
                        "%-5s seconds against A on passes 1-3: 1 failing cells"
                        % metric
                        in result[1],
                        text + ": the reading is not named",
                    )
                    other_metric = "state" if metric == "whole" else "whole"
                    check(
                        "%-5s seconds against A on passes 1-3: holds"
                        % other_metric
                        in result[1],
                        text + ": the other seconds fail too",
                    )
    # A host of 0 seconds (a state build below half a microsecond): the bound is 2 ms.
    for seconds, code in ((0.002, 0), (next_up(0.002), 1)):
        recs = series("on")
        for r in pick(recs, "bench240", instance=TINY["name"]):
            set_state(r, seconds if r["side"] == "C" else 0.0, keep_whole=True)
            if r["side"] == "C":
                set_whole(r, r["report"]["seconds"] + 0.0015)
        want(
            gate("default", recs),
            code,
            label="state seconds of 0 on the hosts, %.17g on C" % seconds,
        )


@test
def clause_4_each_reading_alone():
    """One instance fails in exactly one of the eight readings; the gate ends with 1 each time."""
    name = BIG["name"]
    for metric in ("whole", "state"):
        for host in ("A", "B"):
            for label in ("1-3", "1-4"):
                recs = series("on")
                # The host of the reading is 7% faster in the passes that make only this
                # pass set fail; on passes 1-3 side C then gets a fast fourth pass.
                slow = (4,) if label == "1-4" else (1, 2, 3)
                changed = list(
                    pick(
                        recs, "bench240", instance=name, side=host, passes=slow
                    )
                )
                if label == "1-3":
                    changed += list(
                        pick(
                            recs,
                            "bench240",
                            instance=name,
                            side="C",
                            passes=(4,),
                        )
                    )
                for r in changed:
                    if metric == "whole":
                        set_whole(r, r["report"]["seconds"] / 1.07)
                    else:
                        set_state(
                            r,
                            r["report"]["seconds_outside_rules"]["state"]
                            / 1.07,
                            keep_whole=True,
                        )
                result = gate("default", recs)
                reading = "%s against %s on passes %s" % (metric, host, label)
                want(
                    result,
                    1,
                    "verdict of clause 4 as written: FAILS, 1 cells",
                    label=reading,
                )
                lines = [
                    ln
                    for ln in result[1].splitlines()
                    if " seconds against " in ln and " on passes " in ln
                ]
                failing = [ln for ln in lines if "failing cells" in ln]
                check(
                    len(lines) == 8 and len(failing) == 1,
                    "%s: %d of %d readings fail"
                    % (reading, len(failing), len(lines)),
                )
                check(
                    "%-5s seconds against %s on passes %s: 1 failing cells"
                    % (metric, host, label)
                    in failing[0],
                    "%s: another reading fails: %s" % (reading, failing[0]),
                )
                # With that reading taken out by the orchestrator's switch, the gate holds.
                rest = ",".join(
                    "%s:%s:%s" % (m, h, p)
                    for m in ("whole", "state")
                    for h in ("A", "B")
                    for p in ("1-3", "1-4")
                    if (m, h, p) != (metric, host, label)
                )
                want(
                    gate("default", recs, "--readings", rest),
                    0,
                    "(no condition: --readings)",
                    label=reading + " taken out",
                )


@test
def clause_4_in_every_set():
    both = sorted(
        {e["name"] for e in LISTS["dev31"]}
        & {e["name"] for e in LISTS["bench240"]}
    )
    check(len(both) == 28, "%d instances of the 31 are in the 240" % len(both))
    for set_name, name in (
        ("dev31", max(LISTS["dev31"], key=lambda e: e["nnz"])["name"]),
        ("large9", max(LISTS["large9"], key=lambda e: e["nnz"])["name"]),
        ("dev31", max(both, key=lambda n: entry("dev31", n)["nnz"])),
    ):
        recs = series("on")
        host = smallest(recs, set_name, name, "A", "whole")
        for r in pick(recs, set_name, instance=name, side="C"):
            set_whole(r, next_up(1.05 * host))
        want(
            gate("default", recs),
            1,
            "FAILS %-9s %s" % (set_name, name),
            "verdict of clause 4 as written: FAILS, 4 cells",
            label="%s of %s" % (name, set_name),
        )


# ---- clause 5 and the threshold ----


def summed(recs, sets, side, metric, threshold=THRESHOLD):
    return sum(
        smallest(recs, s, e["name"], side, metric)
        for s in sets
        for e in LISTS[s]
        if e["nnz"] >= threshold
    )


@test
def clause_5_equal_sums_and_one_microsecond():
    counts = {
        g: sum(1 for s in sets for e in LISTS[s] if e["nnz"] >= THRESHOLD)
        for g, sets in (("240", ("bench240",)), ("40", ("dev31", "large9")))
    }
    check(
        counts == {"240": 25, "40": 18},
        "instances from 1.3e6 nonzeros: %s" % counts,
    )
    for group, sets in (("240", ("bench240",)), ("40", ("dev31", "large9"))):
        for host in ("B", "A"):
            for kind, eps, code in (
                ("equal", 0.0, 1),
                ("one microsecond below", -1e-6, 0),
                ("one microsecond above", 1e-6, 1),
            ):
                recs = series("on")
                first = True
                for s in sets:
                    for e in LISTS[s]:
                        if e["nnz"] < THRESHOLD:
                            continue
                        target = smallest(
                            recs, s, e["name"], host, "state"
                        ) + (eps if first else 0.0)
                        first = False
                        for r in pick(recs, s, instance=e["name"], side="C"):
                            set_state(r, target, keep_whole=True)
                        # The other host is slower, so that this host alone decides.
                        for r in pick(
                            recs,
                            s,
                            instance=e["name"],
                            side="A" if host == "B" else "B",
                        ):
                            set_state(
                                r,
                                1.5
                                * r["report"]["seconds_outside_rules"][
                                    "state"
                                ],
                            )
                mine = summed(recs, sets, "C", "state") < summed(
                    recs, sets, host, "state"
                )
                check(
                    mine == (code == 0), "my own sums disagree with the case"
                )
                label = "the %s against %s, %s" % (group, host, kind)
                result = gate("default", recs)
                want(
                    result,
                    code,
                    "verdict of clause 5: %s"
                    % ("holds" if code == 0 else "FAILS"),
                    label=label,
                )
                line = next(
                    ln
                    for ln in result[1].splitlines()
                    if ln.startswith("  the %s, " % group)
                )
                check(
                    line.endswith("holds" if code == 0 else "FAILS")
                    and "%d instances" % counts[group] in line,
                    "%s: %s" % (label, line),
                )


@test
def clause_5_release_and_missing_seconds():
    recs = series("on")
    for e in LISTS["bench240"]:
        if e["nnz"] >= THRESHOLD:
            for r in pick(recs, "bench240", instance=e["name"], side="C"):
                r["report"]["seconds_outside_rules"]["state_release"] = 1.0
    want(
        gate("default", recs),
        1,
        "NOT FASTER: not shipped",
        "verdict of clause 5: FAILS",
        label="the release takes the gain back",
    )
    recs = series("on")
    for r in pick(recs, side="C"):
        del r["report"]["seconds_outside_rules"]["state_release"]
    want(
        gate("default", recs),
        1,
        "REFUSED: side C reports no release of the state",
        label="C without a release, B with one",
    )
    recs = series("on")
    for r in pick(recs, side="C"):
        o = r["report"]["seconds_outside_rules"]
        for k in [k for k in o if k.startswith("state")]:
            del o[k]
    want(
        gate("default", recs),
        1,
        "runs without a result",
        label="C without state seconds",
    )
    want(
        gate("default", series("on", 10**12)),
        1,
        "the 240, 0 instances",
        "verdict of clause 5: FAILS",
        label="a threshold above every instance",
    )


@test
def threshold_at_an_instance():
    at = first_between("bench240", 1_000_000, 5_000_000)
    above = sum(1 for e in LISTS["bench240"] if e["nnz"] >= at["nnz"])
    want(
        gate("default", series("on", at["nnz"])),
        0,
        "the default switch: the device from %d input nonzeros" % at["nnz"],
        "the 240, %d instances" % above,
        label="the threshold at an instance",
    )
    want(
        gate("default", series("on", at["nnz"] + 1)),
        0,
        "the 240, %d instances" % (above - 1),
        label="the threshold one above it",
    )
    recs = series("on", at["nnz"])
    for r in pick(recs, instance=at["name"], side="C"):
        r["report"]["state_build"]["built_by"] = "host"
    want(
        gate("default", recs),
        1,
        "%s side C pass 1: built by host" % at["name"],
        label="the instance at the threshold built by the host",
    )
    recs = series("on")
    next(pick(recs, "dev31", side="C", passes=(3,)))["report"]["state_build"][
        "state_build_min_nnz"
    ] = 999
    want(
        gate("default", recs),
        1,
        "give --min-nnz",
        label="two thresholds in the reports of C",
    )
    want(
        gate("default", series("on"), "--min-nnz", 1_000_000),
        1,
        "--min-nnz 1000000, but the runs of side C report",
        label="--min-nnz against the reports",
    )
    recs = series("on")
    for r in pick(recs, side="C"):
        del r["report"]["state_build"]
    want(
        gate("default", recs, "--min-nnz", THRESHOLD),
        1,
        "built by host",
        label="C without a builder in its reports",
    )


@test
def default_what_is_refused():
    table = refusals("on", "default", BIG["name"])
    for side in ("A", "B"):
        table.append(
            (
                "no runs of side " + side,
                drop(series("on"), lambda s, r, side=side: r["side"] == side),
                1,
                ("no runs of side " + side,),
                (),
            )
        )
    recs = series("on")
    del recs["large9"]
    table.append(
        ("no runs of the nine", recs, 1, ("no runs of the set large9",), ())
    )
    recs = series("on")
    next(pick(recs, "dev31", side="B", passes=(3,)))["report"]["state_build"][
        "built_by"
    ] = "device"
    table.append(
        ("side B built by the device", recs, 1, ("built by device",), ())
    )
    recs = series("on")
    next(pick(recs, "dev31", side="D", passes=(3,)))["report"][
        "state_build"
    ].update(built_by="host_after_device", fallback="byte_budget")
    table.append(
        (
            "a fallback on side D",
            recs,
            1,
            ("calls that fell back to the host: 1",),
            (),
        )
    )
    recs = series("on")
    next(pick(recs, "bench240", instance=BIG["name"], side="C", passes=(4,)))[
        "report"
    ]["state_build"]["device_bytes_peak"] = 10**12
    table.append(
        ("a device peak above its plan", recs, 1, ("above the plan",), ())
    )
    cases("default", table)
    want(
        gate("default", drop(series("on"), lambda s, r: r["side"] == "D")),
        0,
        label="side D is no side of clauses 4 and 5",
    )


@test
def compact_tables_refuse_the_same():
    """The compact table of a series gives the verdict of its records, the new refusals included."""
    for label, change, code in (
        ("clean", lambda recs: None, 0),
        (
            "a negative host part",
            lambda recs: next(
                pick(
                    recs,
                    "bench240",
                    instance=BIG["name"],
                    side="C",
                    passes=(2,),
                )
            )["report"]["seconds_outside_rules"].update(state_host=-0.001),
            1,
        ),
        (
            "NaN seconds",
            lambda recs: set_whole(
                next(
                    pick(
                        recs,
                        "bench240",
                        instance=BIG["name"],
                        side="C",
                        passes=(2,),
                    )
                ),
                float("nan"),
            ),
            1,
        ),
        (
            "a run written twice",
            lambda recs: recs["bench240"].append(
                copy.deepcopy(
                    next(
                        pick(
                            recs,
                            "bench240",
                            instance=BIG["name"],
                            side="C",
                            passes=(2,),
                        )
                    )
                )
            ),
            1,
        ),
    ):
        recs = series("on")
        change(recs)
        directory = write(fresh("compact"), recs)
        want(
            run("m2_gate.py", "default", directory),
            code,
            label=label + ", records",
        )
        want(run("m2_time.py", "compact", directory), 0, label="compact")
        for path in directory.glob("*.jsonl"):
            path.unlink()
        want(
            run("m2_gate.py", "default", directory),
            code,
            label=label + ", compact table",
        )


# ---- the confirmation ----


def confirmation(recs, name, host, seconds_of, runs=8, first=1):
    """Confirmation runs of the pair C and a host in the order side, host, host, side."""
    out, count = [], {"C": 0, host: 0}
    for k in range(2 * runs):
        who = "C" if k % 4 in (0, 3) else host
        count[who] += 1
        r = copy.deepcopy(
            next(pick(recs, "bench240", instance=name, side=who, passes=(1,)))
        )
        del r["pass"]
        r.update(
            series="confirm", pair="C:%s" % host, rep=count[who] + first - 1
        )
        set_whole(r, seconds_of(who, count[who]))
        out.append(r)
    return out


def both_pairs(recs, name, seconds_of, **more):
    return confirmation(recs, name, "A", seconds_of, **more) + confirmation(
        recs, name, "B", seconds_of, **more
    )


@test
def confirmation_once_and_with_eight_runs():
    name = BIG["name"]
    recs = series("on")
    host = smallest(recs, "bench240", name, "A", "whole")
    for r in pick(recs, "bench240", instance=name, side="C"):
        set_whole(r, 1.08 * host)

    def slow(who, k):
        return 1.08 * host if who == "C" else host

    def fast(who, k):
        return host

    def confirmed(
        label, conf, code, *needles, args=("--verdict", "confirmed")
    ):
        want(
            gate("default", recs, *args, confirm={"bench240": conf}),
            code,
            *needles,
            label=label,
        )

    confirmed(
        "no loss in the confirmation",
        both_pairs(recs, name, fast),
        0,
        "verdict of clause 4 as written: FAILS, 4 cells",
        "verdict of clause 4 with the confirmation: holds",
    )
    confirmed(
        "the verdict as written",
        both_pairs(recs, name, fast),
        1,
        "the gate of the time clauses (written): DOES NOT HOLD",
        args=(),
    )
    want(
        gate("default", recs, "--verdict", "confirmed"),
        1,
        "no confirmation was given",
        label="no confirmation given",
    )
    confirmed("a real loss", both_pairs(recs, name, slow), 1, "STILL FAILS")
    confirmed(
        "at the bound",
        both_pairs(
            recs, name, lambda who, k: 1.05 * host if who == "C" else host
        ),
        0,
        "CLEARED",
    )
    confirmed(
        "one step above the bound",
        both_pairs(
            recs,
            name,
            lambda who, k: next_up(1.05 * host) if who == "C" else host,
        ),
        1,
        "STILL FAILS",
    )
    # The rule is the smallest of all runs: one fast run of side C among eight clears.
    confirmed(
        "one fast run of eight",
        both_pairs(
            recs,
            name,
            lambda who, k: host if who == "C" and k == 5 else slow(who, k),
        ),
        0,
        "CLEARED",
    )
    confirmed(
        "one pair of two",
        confirmation(recs, name, "A", fast),
        1,
        "0 of 8 confirmation runs of side C",
    )
    short = [
        r
        for r in both_pairs(recs, name, fast)
        if not (r["pair"] == "C:B" and r["side"] == "B" and r["rep"] == 8)
    ]
    confirmed(
        "seven runs of a host", short, 1, "7 of 8 confirmation runs of side B"
    )
    # No cell is confirmed twice: a second confirmation, appended or written over the first.
    confirmed(
        "a second confirmation appended",
        both_pairs(recs, name, slow) + both_pairs(recs, name, fast, first=9),
        1,
        "32 runs beyond the 8 of a side",
    )
    confirmed(
        "the runs written twice",
        both_pairs(recs, name, slow) + both_pairs(recs, name, fast),
        1,
        "32 with two results",
    )
    confirmed(
        "four runs asked by --runs",
        [r for r in both_pairs(recs, name, fast) if r["rep"] <= 4],
        1,
        "TRIAL: --runs 4",
        "verdict of clause 4 with the confirmation: holds",
        args=("--verdict", "confirmed", "--runs", 4),
    )
    other = both_pairs(recs, name, fast)
    for r in other:
        r["host"] = "elsewhere"
    confirmed("on another host", other, 1, "another host or GPU")
    other = both_pairs(recs, name, fast)
    del other[3]["report"]
    other[3]["error"] = "exit code 1"
    confirmed("a run with an error", other, 1, "1 runs without a result")
    other = both_pairs(recs, name, fast)
    for r in other:
        if r["side"] == "C":
            r["report"]["hash"] = "1" * 16
    confirmed(
        "another hash than the series",
        other,
        1,
        "another status, size or hash than the series",
    )
    other = both_pairs(recs, name, slow)
    set_whole(other[0], float("nan"))
    confirmed(
        "NaN seconds in the confirmation", other, 1, "1 runs without a result"
    )
    other = both_pairs(recs, name, fast)
    for r in other:
        if r["side"] == "C":
            r["tool_checksum"] = "e" * 16
    confirmed(
        "another tool binary than the series",
        other,
        1,
        "the confirmation ran side C with another tool binary",
    )
    stray = both_pairs(recs, name, fast) + [
        dict(r, instance=TINY["name"])
        for r in confirmation(recs, name, "A", fast)
    ]
    confirmed(
        "runs of a cell that does not fail",
        stray,
        1,
        "do not fail in the series",
    )
    # The plan that m2_time.py confirm leaves names the runs per side.
    directory = write(fresh("planned"), recs)
    conf = write(
        fresh("planned_confirm"),
        {"bench240": both_pairs(recs, name, fast)},
        "confirm",
    )
    (conf / "confirm_plan.json").write_text(
        json.dumps({"runs": 16, "cells": []})
    )
    want(
        run(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            conf,
            "--verdict",
            "confirmed",
        ),
        1,
        "planned with 16 runs per side",
        label="a plan with sixteen runs",
    )
    (conf / "confirm_plan.json").write_text(
        json.dumps({"runs": 8, "cells": []})
    )
    want(
        run(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            conf,
            "--verdict",
            "confirmed",
        ),
        0,
        label="a plan with eight runs",
    )
    # A cell of the state seconds is not cleared by whole-call seconds.
    recs = series("on")
    state = smallest(recs, "bench240", name, "A", "state")
    for r in pick(recs, "bench240", instance=name, side="C"):
        set_state(r, 1.08 * state, keep_whole=True)
    want(
        gate(
            "default",
            recs,
            "--verdict",
            "confirmed",
            confirm={"bench240": both_pairs(recs, name, fast)},
        ),
        1,
        "STILL FAILS",
        label="a state cell",
    )


# ---- the arithmetic ----


def slower(side, host):
    return side > max(1.05 * host, host + 0.002)


def brute_crossover(inst, per_instance=True):
    """AS-307 as the spec says it, without a running sum."""
    alone = sum(r[2] for r in inst)
    allowed = []
    for size in sorted({r[1] for r in inst}):
        if per_instance and any(
            slower(r[3], r[2]) for r in inst if r[1] >= size
        ):
            continue
        allowed.append(
            (sum(r[3] if r[1] >= size else r[2] for r in inst), size)
        )
    if not allowed or not min(t for t, _ in allowed) < alone:
        return None, alone
    best = min(t for t, _ in allowed)
    return max(size for t, size in allowed if t == best), best


def brute_margin(inst, start):
    if start is None:
        return None
    for size in sorted({r[1] for r in inst if r[1] >= start}):
        window = [r for r in inst if size <= r[1] <= 2 * size]
        if sum(r[3] for r in window) <= 0.9 * sum(r[2] for r in window):
            return size
    return None


def brute_gain(inst):
    for size in sorted({r[1] for r in inst}):
        if sum(r[3] - r[2] for r in inst if r[1] >= size) < 0:
            return size
    return None


@test
def crossover_rule_against_brute_force():
    """Random instance lists with seconds that are exact binary numbers, so that ties are ties."""
    rng = random.Random(7)
    for trial in range(5000):
        inst = []
        for i in range(rng.randint(1, 9)):
            host = rng.choice([1, 2, 3, 4, 8, 16, 32, 64]) / 64.0
            device = host * rng.choice(
                [0.5, 0.75, 1.0, 1.0, 1.03125, 1.0625, 1.25]
            ) + rng.choice([0, 0, 0, 1 / 1024, 1 / 256])
            inst.append(
                (
                    "i%d" % i,
                    rng.choice([10, 20, 30, 40, 50, 60, 80, 100, 160]),
                    host,
                    device,
                )
            )
        inst.sort(key=lambda r: (r[1], r[0]))
        got = m2_gate.crossover(inst)
        check(
            got[:2] == brute_crossover(inst),
            "crossover of %s: %s, brute force %s"
            % (inst, got[:2], brute_crossover(inst)),
        )
        even = m2_gate.crossover(inst, per_instance=False)
        check(
            even[:2] == brute_crossover(inst, False),
            "break-even of %s" % (inst,),
        )
        check(
            m2_gate.threshold_with_margin(inst, got[0])
            == brute_margin(inst, got[0]),
            "margin of %s" % (inst,),
        )
        check(
            m2_gate.first_gain(inst) == brute_gain(inst),
            "first gain of %s" % (inst,),
        )
    h = 0.064
    for label, inst, wanted in (
        ("a tie goes to the host", [("a", 100, h, h)], None),
        (
            "an instance exactly 5% slower forbids nothing",
            [
                ("a", 100, h, h / 2),
                ("b", 200, h, 1.05 * h),
                ("c", 300, h, h / 2),
            ],
            100,
        ),
        (
            "one step above 5% forbids everything at or below it",
            [
                ("a", 100, h, h / 4),
                ("b", 200, h, next_up(1.05 * h)),
                ("c", 300, h, h / 2),
            ],
            300,
        ),
        (
            "2 ms binds: 12 ms against 10 ms forbids nothing",
            [
                ("a", 100, 0.064, 0.016),
                ("b", 200, 0.010, 0.012),
                ("c", 300, 0.064, 0.060),
            ],
            100,
        ),
        (
            "2 ms binds: one step above forbids",
            [
                ("a", 100, 0.064, 0.016),
                ("b", 200, 0.010, next_up(0.012)),
                ("c", 300, 0.064, 0.060),
            ],
            300,
        ),
        (
            "of two equal sums the larger threshold",
            [("a", 100, 0.5, 0.5), ("b", 200, 0.5, 0.25)],
            200,
        ),
    ):
        check(
            m2_gate.crossover(inst)[0] == wanted,
            "%s: %s" % (label, m2_gate.crossover(inst)[0]),
        )
    for label, inst, start, wanted in (
        ("exactly 10% faster", [("a", 100, 1.0, 0.9)], 100, 100),
        (
            "9.99% faster",
            [("a", 100, 1.0, 0.9001), ("b", 300, 1.0, 0.5)],
            100,
            300,
        ),
        (
            "the window holds 2 S",
            [("a", 100, 1.0, 1.0), ("b", 200, 1.0, 0.8)],
            100,
            100,
        ),
        (
            "the window ends at 2 S",
            [("a", 100, 1.0, 1.0), ("b", 201, 1.0, 0.8)],
            100,
            201,
        ),
        ("no size with the margin", [("a", 100, 1.0, 0.95)], 100, None),
    ):
        check(m2_gate.threshold_with_margin(inst, start) == wanted, label)


def noisy(kind):
    rng = random.Random(20261129)
    recs = series(kind)
    for rows in recs.values():
        for r in rows:
            o = r["report"]["seconds_outside_rules"]
            rest = r["report"]["seconds"] - o["state"]
            set_state(r, o["state"] * (1.0 + abs(rng.gauss(0.0, 0.03))))
            r["report"]["seconds"] = (
                rest * (1.0 + abs(rng.gauss(0.0, 0.02))) + o["state"]
            )
    return recs


def indexed(recs):
    out = {}
    for s, rows in recs.items():
        for r in rows:
            out.setdefault((s, r["instance"], r["side"]), {})[r["pass"]] = r
    return out


@test
def three_tables_recomputed():
    """The summed smallest seconds per size class, the ratios, the crossover and clause 5."""
    # 1. The off position.
    recs = noisy("off")
    ix = indexed(recs)
    code, text = gate("off", recs)
    check(code == 0, "the noisy off series: exit code %d" % code)
    lines = text.splitlines()
    start = next(
        i
        for i, ln in enumerate(lines)
        if ln.startswith("bench240, whole-call seconds")
    )
    for k, entries in sorted(by_class("bench240").items()):
        sums = {
            s: sum(
                min(
                    value(r, "whole")
                    for r in ix[("bench240", e["name"], s)].values()
                )
                for e in entries
            )
            for s in "APHG"
        }
        mine = "  %-11s %4d" % (CLASSES[k], len(entries)) + "".join(
            " %10.4f" % sums[s] for s in "APHG"
        )
        for s in "PHG":
            per_pass = [
                sum(
                    value(ix[("bench240", e["name"], s)][p], "whole")
                    for e in entries
                )
                / sum(
                    value(ix[("bench240", e["name"], "A")][p], "whole")
                    for e in entries
                )
                for p in (1, 2, 3, 4)
            ]
            mine += "  %.3f (%.3f to %.3f)" % (
                sums[s] / sums["A"],
                min(per_pass),
                max(per_pass),
            )
        got = next(
            ln for ln in lines[start:] if ln.startswith("  %-11s" % CLASSES[k])
        )
        check(
            got == mine, "off table:\n  script %s\n  mine   %s" % (got, mine)
        )
    # 2. The crossover.
    recs = noisy("on")
    ix = indexed(recs)
    code, text = gate("crossover", recs)
    check(code == 0, "the noisy on series, crossover: exit code %d" % code)
    lines = text.splitlines()
    start = next(
        i
        for i, ln in enumerate(lines)
        if ln.startswith("bench240, state seconds")
    )
    for k, entries in sorted(by_class("bench240").items()):
        b = sum(
            min(
                value(r, "state")
                for r in ix[("bench240", e["name"], "B")].values()
            )
            for e in entries
        )
        d = sum(
            min(
                value(r, "state")
                for r in ix[("bench240", e["name"], "D")].values()
            )
            for e in entries
        )
        per_pass = [
            sum(
                value(ix[("bench240", e["name"], "D")][p], "state")
                for e in entries
            )
            / sum(
                value(ix[("bench240", e["name"], "B")][p], "state")
                for e in entries
            )
            for p in (1, 2, 3, 4)
        ]
        mine = "  %-11s %4d %10.4f %10.4f  %.3f (%.3f to %.3f)" % (
            CLASSES[k],
            len(entries),
            b,
            d,
            d / b,
            min(per_pass),
            max(per_pass),
        )
        got = next(
            ln for ln in lines[start:] if ln.startswith("  %-11s" % CLASSES[k])
        )
        check(
            got == mine,
            "crossover table:\n  script %s\n  mine   %s" % (got, mine),
        )
    pool = {}
    for s in recs:
        for e in LISTS[s]:
            b = min(
                value(r, "state") for r in ix[(s, e["name"], "B")].values()
            )
            d = min(
                value(r, "state") for r in ix[(s, e["name"], "D")].values()
            )
            old = pool.get(e["name"])
            pool[e["name"]] = (
                (e["nnz"], b, d)
                if old is None
                else (e["nnz"], min(b, old[1]), min(d, old[2]))
            )
    inst = sorted((n, v[0], v[1], v[2]) for n, v in pool.items())
    check(len(inst) == 251, "%d instances, one in two sets once" % len(inst))
    threshold, at = brute_crossover(inst)
    even, even_at = brute_crossover(inst, False)
    for needle in (
        "(AS-307; 251 instances",
        "the host alone: %.4f s" % sum(r[2] for r in inst),
        "crossover: %d nonzeros, %.4f s" % (threshold, at),
        "per instance): %d nonzeros, %.4f s" % (even, even_at),
        "at or above it: %d nonzeros" % brute_gain(inst),
        "S to 2 S): %s" % brute_margin(inst, threshold),
    ):
        check(needle in text, "the crossover output lacks %r" % needle)
    # 3. Clauses 4 and 5.
    code, text = gate("default", recs)
    lines = text.splitlines()
    for label, sets in (
        ("the 240", ("bench240",)),
        ("the 40", ("dev31", "large9")),
    ):
        chosen = [
            (s, e["name"])
            for s in sets
            for e in LISTS[s]
            if e["nnz"] >= THRESHOLD
        ]
        st = {
            side: sum(
                min(value(r, "state") for r in ix[(s, n, side)].values())
                for s, n in chosen
            )
            for side in "CBA"
        }
        mine = (
            "  %s, %d instances: state seconds C %.4f, B %.4f, A %.4f: %s"
            % (
                label,
                len(chosen),
                st["C"],
                st["B"],
                st["A"],
                "holds" if st["C"] < min(st["B"], st["A"]) else "FAILS",
            )
        )
        got = next(ln for ln in lines if ln.startswith("  %s, " % label))
        check(got == mine, "clause 5:\n  script %s\n  mine   %s" % (got, mine))
        whole = {
            side: sum(
                min(value(r, m) for r in ix[(s, n, side)].values())
                for s, n in chosen
            )
            for side, m in (("C", "release"), ("B", "release"))
        }
        check(
            "with the release of the state: C %.4f against B %.4f"
            % (whole["C"], whole["B"])
            in text,
            "clause 5, whole call with the release, %s" % label,
        )
        plain = {
            side: sum(
                min(value(r, "whole") for r in ix[(s, n, side)].values())
                for s, n in chosen
            )
            for side in "CA"
        }
        check(
            "(side A reports no release): C %.4f against A %.4f"
            % (plain["C"], plain["A"])
            in text,
            "clause 5, whole call against A, %s" % label,
        )
    mine = set()
    for s in recs:
        for e in LISTS[s]:
            for metric in ("whole", "state"):
                for host in "AB":
                    for label, passes in (
                        ("1-3", (1, 2, 3)),
                        ("1-4", (1, 2, 3, 4)),
                    ):
                        c = min(
                            value(ix[(s, e["name"], "C")][p], metric)
                            for p in passes
                        )
                        h = min(
                            value(ix[(s, e["name"], host)][p], metric)
                            for p in passes
                        )
                        if slower(c, h):
                            mine.add((s, e["name"], metric, host, label))
    got = {
        tuple(ln.split()[k] for k in (1, 2, 5, 7, 9))
        for ln in lines
        if ln.startswith("  FAILS ")
    }
    got = {(c[0], c[1], c[2], c[3], c[4].rstrip(":")) for c in got}
    check(
        got == mine,
        "failing cells: script %s, mine %s"
        % (sorted(got)[:3], sorted(mine)[:3]),
    )
    check(
        code == (1 if mine else 0),
        "exit code %d with %d failing cells" % (code, len(mine)),
    )


@test
def order_of_the_sides_counted_here():
    """Who follows whom, counted from the plan of the driver, for 2 to 8 sides."""

    def follows(sides, passes):
        plan = m2_time.build_plan(["x", "y", "z"], list(sides), passes)
        inside, position = {}, {}
        for p in range(1, passes + 1):
            seq = [(n, s) for (q, n, s) in plan if q == p]
            for (n0, s0), (n1, s1) in zip(seq, seq[1:]):
                if n0 == n1:
                    inside[(s0, s1)] = inside.get((s0, s1), 0) + 1
            for k, (n, s) in enumerate(seq[: len(sides)]):
                position[(s, k)] = position.get((s, k), 0) + 1
        pairs = [(a, b) for a in sides for b in sides if a != b]
        return {inside.get(pair, 0) // 3 for pair in pairs}, {
            position.get((s, k), 0) for s in sides for k in range(len(sides))
        }

    check(
        m2_common.side_orders(list("1234"), 4)
        == [list("1243"), list("2314"), list("3421"), list("4132")],
        "the four orders of the spec",
    )
    for n in range(2, 9):
        sides = [chr(ord("A") + i) for i in range(n)]
        for passes in sorted({3, 4, n, 2 * n}):
            counts, positions = follows(sides, passes)
            balanced = len(counts) == 1 and 0 not in counts
            # An even number of sides is balanced in every multiple of it, an odd number in
            # every multiple of twice it; three and five sides are not balanced in four passes.
            expected = passes % (n if n % 2 == 0 else 2 * n) == 0
            check(
                balanced == expected,
                "%d sides in %d passes: %s" % (n, passes, sorted(counts)),
            )
            check(
                m2_common.balanced(m2_common.side_orders(sides, passes))
                == expected,
                "%d sides in %d passes: the module" % (n, passes),
            )
            if expected:
                check(
                    len(positions) == 1,
                    "%d sides in %d passes: positions %s"
                    % (n, passes, sorted(positions)),
                )
    for kind in ("off", "on"):
        counts, positions = follows(
            [s[0] for s in m2_time.SERIES[kind]], m2_time.DEFAULT_PASSES[kind]
        )
        check(counts == {1} and positions == {1}, "the series %s" % kind)
    seq = [k[2] for k in m2_time.confirm_plan([("i", "C", "A")], 8)]
    check(
        "".join(seq) == "CAAC" * 4,
        "the order of a confirmation: %s" % "".join(seq),
    )


# ---- m2_hashes.py ----


def digest(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def hash_report(name, built_by=None, fallback="none", path=None):
    r = {
        "status": "reduced",
        "original": {"rows": 3, "cols": 3, "nnz": 9},
        "reduced": {"rows": 2, "cols": 2, "nnz": 4},
        "seconds": 0.01,
        "hash": digest(name),
        "phase_hashes": [digest(name + "1"), digest(name + "2")],
        "build_hash": digest(name + "b"),
    }
    if built_by is not None:
        r["state_build"] = {"built_by": built_by, "fallback": fallback}
        if path:
            r["state_build"]["memory_path"] = path
    return r


def run_directory(
    root,
    name,
    tool_args,
    reps,
    make,
    names=("one", "two", "three"),
    listed=None,
):
    d = root / name
    d.mkdir()
    for n in names:
        for rep in range(reps):
            report = make(n, rep)
            if report is not None:
                (d / ("%s.rep%d.run.json" % (n, rep))).write_text(
                    json.dumps(
                        {
                            "identity": {"tool_checksum": "c" * 64},
                            "report": report,
                        }
                    )
                )
    (d / "summary.json").write_text(
        json.dumps(
            {
                "identity": {"tool_checksum": "c" * 64},
                "tool_args": list(tool_args),
                "reps": reps,
                "instances": [{"name": n} for n in (listed or names)],
            }
        )
    )
    return d


@test
def hash_clause_on_run_directories_of_my_own():
    root = fresh("hashes")
    forced = (
        "--state-build",
        "device",
        "--memory-path",
        "pinned",
        "--phase-hashes",
    )

    def device(n, r):
        return hash_report(n, "device", path="pinned")

    def changed(change, when=lambda n, r: n == "two" and r == 1, base=device):
        def make(n, r):
            report = base(n, r)
            if when(n, r):
                change(report)
            return report

        return make

    def on_host(n, r):
        return hash_report(n, "host")

    def managed(n, r):
        return hash_report(n, "device", path="managed")

    base = run_directory(
        root, "base", ["--phase-hashes"], 1, lambda n, r: hash_report(n)
    )
    host = run_directory(
        root,
        "host",
        ["--phase-hashes"],
        1,
        lambda n, r: hash_report(n, "host"),
    )
    good = run_directory(root, "good", forced, 3, device)
    want(
        run("m2_hashes.py", base, host, good),
        0,
        "clause 2 on these runs: holds (1 runs with the device forced)",
        label="equal hashes",
    )
    count = [0]

    def differs(
        label,
        make,
        *needles,
        tool_args=forced,
        reps=3,
        args=(),
        code=1,
        reference=base,
        **more,
    ):
        count[0] += 1
        d = run_directory(
            root, "run%d" % count[0], tool_args, reps, make, **more
        )
        want(
            run("m2_hashes.py", reference, d, *args),
            code,
            *needles,
            label=label,
        )

    # A planted difference in one repetition of one instance of three, in each kind of hash.
    differs(
        "the hash",
        changed(lambda r: r.update(hash="0" * 16)),
        '1 reports whose "hash" differs',
        "hash: two rep 1",
    )
    differs(
        "a phase hash",
        changed(
            lambda r: r.update(phase_hashes=[r["phase_hashes"][0], "0" * 16])
        ),
        '1 reports whose "phase_hashes" differs',
    )
    differs(
        "the phase hashes in another order",
        changed(lambda r: r["phase_hashes"].reverse()),
        '1 reports whose "phase_hashes" differs',
    )
    differs(
        "a phase hash less",
        changed(lambda r: r["phase_hashes"].pop()),
        '1 reports whose "phase_hashes" differs',
    )
    differs(
        "the build hash",
        changed(lambda r: r.update(build_hash="0" * 15 + "1")),
        '1 reports whose "build_hash" differs',
    )
    differs(
        "no build hash",
        changed(lambda r: r.pop("build_hash")),
        '1 reports whose "build_hash" differs',
    )
    differs(
        "a build hash of 0",
        changed(lambda r: r.update(build_hash="0" * 16)),
        '1 reports whose "build_hash" differs',
    )
    # A build hash of 0 on both sides is the hash of two tools that did not compute it.
    zero = run_directory(
        root,
        "zero",
        ["--phase-hashes"],
        1,
        lambda n, r: dict(hash_report(n), build_hash="0" * 16),
    )
    differs(
        "a build hash of 0 in the reference and in the run",
        changed(
            lambda r: r.update(build_hash="0" * 16), when=lambda n, r: True
        ),
        "3 without hash or phase_hashes or build_hash",
        reference=zero,
    )
    # A run that fell back silently is reported and is no device run.
    differs(
        "a fallback",
        changed(
            lambda r: r["state_build"].update(
                built_by="host_after_device", fallback="device_memory"
            )
        ),
        "1 reports not built by the device",
        "builder: two rep 1 (host_after_device, fallback device_memory)",
    )
    differs(
        "built by the host without a word",
        changed(lambda r: r["state_build"].update(built_by="host")),
        "1 reports not built by the device",
    )
    differs(
        "the device with a fallback reason",
        changed(lambda r: r["state_build"].update(fallback="size_plan")),
        "1 reports not built by the device",
    )
    differs(
        "no builder in the report",
        changed(lambda r: r.pop("state_build")),
        "1 reports not built by the device",
    )
    differs(
        "the option in one word",
        changed(lambda r: r["state_build"].update(built_by="host")),
        "1 reports not built by the device",
        tool_args=("--state-build=device", "--phase-hashes"),
    )
    differs(
        "a run that forces nothing, with a fallback",
        changed(
            lambda r: r["state_build"].update(
                built_by="host_after_device", fallback="device_memory"
            ),
            base=on_host,
        ),
        "1 reports not built by the host (the run forces nothing)",
        tool_args=("--phase-hashes",),
    )
    differs(
        "a run that forces nothing, built by the device",
        device,
        "9 reports not built by the host (the run forces nothing)",
        tool_args=("--phase-hashes",),
    )
    differs(
        "the other memory path",
        changed(
            lambda r: r["state_build"].update(memory_path="pinned"),
            base=managed,
        ),
        "1 on another memory path than managed",
        tool_args=(
            "--state-build",
            "device",
            "--memory-path",
            "managed",
            "--phase-hashes",
        ),
    )
    differs(
        "the asked memory path",
        managed,
        "holds (1 runs",
        tool_args=(
            "--state-build",
            "device",
            "--memory-path",
            "managed",
            "--phase-hashes",
        ),
        code=0,
    )
    differs(
        "a missing repetition",
        lambda n, r: None if (n, r) == ("one", 0) else device(n, r),
        "1 repetitions without a report",
    )
    differs(
        "a missing instance",
        device,
        "three (in one run only)",
        names=("one", "two"),
    )
    differs(
        "an instance without a record",
        device,
        "3 repetitions without a report",
        names=("one", "two"),
        listed=("one", "two", "three"),
    )
    differs(
        "one repetition of a forced run",
        device,
        "1 repetitions, the clause asks 3",
        reps=1,
    )
    differs(
        "one repetition, asked once",
        device,
        "holds (1 runs",
        reps=1,
        args=("--reps", 1),
        code=0,
    )
    # Host builds alone: equal hashes and exit code 0, and no word that the clause holds.
    want(
        run("m2_hashes.py", base, host),
        0,
        "no run of these forces the device, so they do not show clause 2",
        absent=("clause 2 on these runs: holds",),
        label="host builds alone",
    )


# ---- m2_arrays.py and m2_seeds.py with stand-in tools ----

FAKE_COMPARE = """#!%s
import json, os, sys
args = sys.argv[1:]
name = os.path.basename(args[0])[:-4]
out = args[args.index("--json") + 1]
path = args[args.index("--memory-path") + 1]
mode = os.environ.get("REVIEW_MODE", "")
r = {"instance": name, "path": path, "arrays_compared": 45, "differ": [], "nan": 0, "guard_changed": False, "built_by": "device", "equal": True}
code = 0
if name == "two":
    if mode == "differ":
        r.update(differ=[{"array": "csc.twin", "different": 3, "first": 17}], equal=False); code = 3
    elif mode == "managed_only" and path == "managed":
        r.update(differ=["up_locks"], equal=False); code = 3
    elif mode == "differ_exit_0":
        r.update(differ=["up_locks"])
    elif mode == "not_equal_exit_0":
        r.update(equal=False)
    elif mode == "exit_3":
        code = 3
    elif mode == "fallback":
        r.update(built_by="host_after_device")
    elif mode == "host":
        r.update(built_by="host")
    elif mode == "nan":
        r.update(nan=1)
    elif mode == "guard":
        r.update(guard_changed=True)
    elif mode == "few":
        r.update(arrays_compared=44)
    elif mode == "other_path":
        r.update(path="pinned")
    elif mode == "no_path":
        r.pop("path")
    elif mode == "third_run":
        mark = out + ".count"
        marks = [f for f in os.listdir(os.path.dirname(out)) if f.startswith(name + "." + path) and f.endswith(".seen")]
        open(os.path.join(os.path.dirname(out), "%%s.%%s.%%d.seen" %% (name, path, len(marks))), "w").close()
        if len(marks) == 2:
            r.update(differ=["csr.twin"], equal=False); code = 3
    elif mode == "no_report":
        sys.exit(0)
    elif mode == "crash":
        sys.exit(139)
json.dump(r, open(out, "w"))
sys.exit(code)
"""

FAKE_IDENT = """#!%s
import hashlib, os, sys
args = sys.argv[1:]
first, count = int(args[1]), int(args[2])
mode = os.environ.get("REVIEW_MODE", "")
device = "GPRS_STATE_BUILD" in os.environ
lines = ["%%d %%s" %% (s, hashlib.sha1((" ".join(args[3:]) + str(s)).encode()).hexdigest()) for s in range(first, first + count)]
if device and mode == "line" and "--columns" in args and os.environ.get("GPRS_MEMORY_PATH") == "managed":
    lines[3] += "x"
if device and mode == "short":
    lines.pop()
print("\\n".join(lines))
if device:
    calls = built = 2 * count
    fallbacks = 0
    if mode == "fallback":
        built, fallbacks = calls - 1, 1
    if mode == "host":
        built = calls - 1
    if mode == "few_calls":
        calls = built = 1
    if mode != "no_summary":
        open(os.environ["GPRS_DEVICE_SUMMARY"], "w").write("calls=%%d device_builds=%%d fallbacks=%%d\\n" %% (calls, built, fallbacks))
"""


def stand_in(root, name, text):
    path = root / name
    path.write_text(text % sys.executable)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@test
def array_clause_with_a_tool_of_my_own():
    root = fresh("arrays")
    tool = stand_in(root, "compare.py", FAKE_COMPARE)
    names = ("one", "two", "three")
    (root / "dumps").mkdir()
    for n in names:
        (root / "dumps" / (n + ".csr")).write_bytes(b"GPRSCSR1" + b"\0" * 24)
    (root / "list.json").write_text(
        json.dumps(
            {
                "main": [
                    {
                        "name": n,
                        "role": "main",
                        "rows": 1,
                        "cols": 1,
                        "nnz": 1,
                        "where": "dev",
                    }
                    for n in names
                ],
                "status": [],
            }
        )
    )

    def arrays(mode, dumps="dumps"):
        return run(
            "m2_arrays.py",
            "--tool",
            tool,
            "--dumps",
            root / dumps,
            "--testbed",
            root / "list.json",
            "--set",
            "dev",
            "--paths",
            "pinned,managed",
            "--runs",
            3,
            "--jobs",
            2,
            "--out",
            root / ("out_" + mode),
            env={"REVIEW_MODE": mode},
        )

    want(
        arrays("clean"),
        0,
        "dev pinned: 3 instances, 9 runs, 405 arrays compared, 0 arrays that differ, 0 NaN, 0 guard words changed, 0 states not built by the device, 0 instances not run",
        "clause 1 on this set: holds",
        label="equal",
    )
    for mode, needle in (
        ("differ", "3 arrays that differ"),
        (
            "managed_only",
            "dev managed: 3 instances, 9 runs, 405 arrays compared, 3 arrays that differ",
        ),
        ("differ_exit_0", "differ: up_locks"),
        ("not_equal_exit_0", "equal is false"),
        ("exit_3", "exit code 3"),
        ("fallback", "3 states not built by the device"),
        ("host", "built by host"),
        ("nan", "3 NaN"),
        ("guard", "3 guard words changed"),
        ("few", "44 arrays compared"),
        ("other_path", 'ran on the memory path "pinned", not on managed'),
        ("no_path", "ran on the memory path null"),
        ("third_run", "1 arrays that differ"),
        ("no_report", "1 instances not run"),
        ("crash", "1 instances not run"),
    ):
        want(
            arrays(mode),
            1,
            needle,
            "clause 1 on this set: DOES NOT HOLD",
            label=mode,
        )
    (root / "fewer").mkdir()
    for n in names[:2]:
        (root / "fewer" / (n + ".csr")).write_bytes(b"GPRSCSR1" + b"\0" * 24)
    want(
        arrays("clean", dumps="fewer"),
        1,
        "1 instances not run",
        label="a missing dump",
    )


@test
def seed_list_with_a_tool_of_my_own():
    root = fresh("seeds")
    tool = stand_in(root, "ident.py", FAKE_IDENT)

    def seeds(mode):
        return run(
            "m2_seeds.py",
            "--base",
            tool,
            "--device",
            tool,
            "--seeds",
            "1:10",
            "--paths",
            "pinned,managed",
            "--runs",
            3,
            "--out",
            root / mode,
            env={"REVIEW_MODE": mode},
        )

    want(
        seeds("clean"),
        0,
        "48 comparisons, 0 fail: the seed list holds",
        label="equal lines",
    )
    for mode, needle in (
        ("line", "48 comparisons, 6 fail"),
        ("short", "1 lines differ"),
        ("fallback", "the device built 19 of 20 states, 1 fallbacks"),
        ("host", "the device built 19 of 20 states, 0 fallbacks"),
        ("no_summary", "no summary of the device tool"),
        ("few_calls", "the summary counts 1 calls for 10 seeds"),
    ):
        want(seeds(mode), 1, needle, "DOES NOT HOLD", label=mode)


# ---- the overhead columns, the summary, the hand-made models ----


@test
def overhead_parts_add_up_or_are_refused():
    root = fresh("overheads")
    parts = m2_common.STATE_PARTS

    def overheads(name, rows):
        d = root / name
        d.mkdir()
        (d / "summary.json").write_text(json.dumps({"instances": rows}))
        track = root / (name + ".csv")
        result = run(
            "overheads.py",
            "--track",
            track,
            "--dir",
            name,
            d,
            where=PROJECT / "analysis",
        )
        line = (
            list(csv.DictReader(open(track)))[-1] if track.is_file() else None
        )
        return result, line

    def row(name, band, state, values, release=0.004):
        outside = {
            "state": state,
            "start": 0.001,
            "storage": 0.002,
            "finish": 0.003,
            "hash": 0.004,
            "state_release": release,
        }
        outside.update(zip(parts, values))
        return {
            "name": name,
            "band": band,
            "nnz": 1000,
            "seconds": 0.1 + state + 0.01,
            "rules": {"row_rules": {"seconds": 0.1}},
            "seconds_outside_rules": outside,
            "state_build": {"context_seconds": 0.5, "warm_up_seconds": 0.05},
        }

    rows = [
        row(
            "a",
            "A1",
            0.100,
            (0.010, 0.005, 0.030, 0.005, 0.020, 0.020, 0.010, 0.0),
        ),
        row(
            "b",
            "B2",
            0.250,
            (0.020, 0.010, 0.060, 0.010, 0.050, 0.070, 0.030, 0.0),
        ),
    ]
    result, line = overheads("adds_up", rows)
    want(result, 0, label="parts that add up")
    mine = {
        p + "_seconds": round(
            sum(r["seconds_outside_rules"][p] for r in rows), 3
        )
        for p in parts
    }
    check(
        all(float(line[k]) == v for k, v in mine.items()),
        "the columns of the parts: %s" % line,
    )
    check(
        abs(sum(mine.values()) - float(line["state_seconds"])) < 1e-9,
        "the parts are the state seconds: %s" % line,
    )
    # The parts are in no sum a second time; the release is beside the total; context and warm-up apart.
    check(
        float(line["overhead_seconds"]) == 0.37
        and float(line["total_seconds"]) == 0.57,
        "the sums: %s" % line,
    )
    check(
        float(line["state_release_seconds"]) == 0.008
        and float(line["context_seconds"]) == 1.0
        and float(line["warm_up_seconds"]) == 0.1,
        "release and context: %s" % line,
    )
    for label, values in (
        (
            "a negative host part",
            (0.010, 0.005, 0.030, 0.005, 0.020, 0.040, -0.010, 0.0),
        ),
        (
            "parts above the state seconds",
            (0.010, 0.005, 0.030, 0.005, 0.020, 0.020, 0.090, 0.0),
        ),
        (
            "parts below the state seconds",
            (0.010, 0.005, 0.030, 0.005, 0.020, 0.020, 0.0, 0.0),
        ),
        (
            "parts 6 microseconds off",
            (0.010, 0.005, 0.030, 0.005, 0.020, 0.020, 0.010006, 0.0),
        ),
    ):
        result, line = overheads(
            label.replace(" ", "_"), [row("a", "A1", 0.100, values)]
        )
        want(result, 1, "REFUSED", label=label)
        check(line is None, "%s: a line was kept" % label)
    result, line = overheads(
        "rounding",
        [
            row(
                "a",
                "A1",
                0.100,
                (0.010, 0.005, 0.030, 0.005, 0.020, 0.020, 0.010004, 0.0),
            )
        ],
    )
    want(
        result,
        0,
        label="parts 4 microseconds off (the rounding of nine numbers)",
    )
    # The seconds of a failed attempt are a column of their own, not host seconds.
    result, line = overheads(
        "attempt", [row("a", "A1", 0.100, (0, 0, 0, 0, 0, 0, 0.060, 0.040))]
    )
    check(
        float(line["state_host_seconds"]) == 0.06
        and float(line["state_failed_attempt_seconds"]) == 0.04,
        "the failed attempt: %s" % line,
    )


@test
def summary_leaves_voided_runs_out():
    directory = fresh("summary")
    recs = [
        r
        for r in series("on")["dev31"]
        if r["instance"] == LISTS["dev31"][0]["name"] and r["side"] == "C"
    ]
    lines = []
    for r in recs:
        if r["pass"] == 2:
            fast = copy.deepcopy(r)
            set_whole(fast, 0.5 * r["report"]["seconds"])
            lines.append(fast)
            marker = {
                k: r[k]
                for k in (
                    "series",
                    "set",
                    "pass",
                    "instance",
                    "side",
                    "host",
                    "gpu",
                )
            }
            marker["void"] = (
                "another process on the GPU after the run: 4242 python 100"
            )
            lines.append(marker)
        lines.append(r)
    (directory / "dev31.runs.jsonl").write_text(
        "".join(json.dumps(ln) + "\n" for ln in lines)
    )
    want(run("m2_time.py", "summary", directory), 0, label="summary")
    with open(directory / "summary" / "dev31_C" / "summary.json") as f:
        instance = json.load(f)["instances"][0]
    check(
        len(instance["all_seconds"]) == 4
        and instance["seconds"] == recs[0]["report"]["seconds"],
        "the voided run is in the summary: %s" % instance["all_seconds"],
    )


@test
def handmade_models_all_become_dumps_or_are_listed():
    models = PROJECT / "tools" / "numeric" / "models"
    files = [
        p
        for g in ("catalogue", "critics", "tests")
        for p in sorted((models / g).iterdir())
    ]
    texts = [p for p in files if p.name != "index.txt"]
    check(
        len(files) == 133 and len(texts) == 131,
        "%d files, %d models" % (len(files), len(texts)),
    )
    check(
        all(
            sum(
                1
                for ln in p.read_text().splitlines()
                if ln.split()[:1] == ["M"]
            )
            == 1
            for p in texts
        ),
        "a file with another number of models than one",
    )
    check(
        all(
            not any(
                ln.split()[:1] == ["M"] for ln in p.read_text().splitlines()
            )
            for p in files
            if p.name == "index.txt"
        ),
        "an index file holds a model",
    )
    with open(PROJECT / "testbed" / "handmade_m2.json") as f:
        listing = json.load(f)
    covered = {e["source"] for e in listing["status"]} | {
        e["source"] for e in listing["left_out"]
    }
    check(
        all(str(p.relative_to(PROJECT)) in covered for p in texts),
        "a text model that is neither in the list nor left out",
    )
    check(
        sum(1 for e in listing["status"] if e["group"] == "unit")
        + sum(1 for e in listing["left_out"] if e["group"] == "unit")
        == 24,
        "the 24 models of the device unit test",
    )
    # A model that cannot become a dump is listed with its reason; none stops the script.
    root = fresh("models")
    for g in ("catalogue", "critics", "tests"):
        (root / g).mkdir()
    good = "M ok 2 1 0\nC 0 1 0 1\nC 0 1 1 1\nR -inf 1 2 0 1 1 1\nE\n"
    bodies = {
        "good": (good, None),
        "hex_and_inf": (
            "M h 1 1 0x1p-3\nC -Infinity 1e999 1 0x1.8p1\nR -INF 0X1P3 1 0 -0x1p-1074\nE\n",
            None,
        ),
        "bad_number": (
            good.replace("C 0 1 0 1", "C 0 1x 0 1", 1),
            "cannot be read",
        ),
        "line_before_m": (
            "C 0 1 0 1\nM x 1 1\nR 0 1 1 0 1\n",
            "a C line before the M line",
        ),
        "row_before_m": ("R 0 1 1 0 1\n", "a R line before the M line"),
        "two_models": (good + good, "more than one model"),
        "unsorted": (
            "M u 2 1\nC 0 1 0 1\nC 0 1 0 1\nR 0 1 2 1 1 0 1\nE\n",
            "columns not increasing",
        ),
        "zero": ("M z 1 1\nC 0 1 0 1\nR 0 1 1 0 0\nE\n", "coefficient 0.0"),
        "nan": ("M n 1 1\nC nan 1 0 1\nR 0 1 1 0 1\nE\n", "bounds nan"),
        "short_row": (
            "M s 1 1\nC 0 1 0 1\nR 0 1 2 0 1\nE\n",
            "cannot be read",
        ),
        "too_few_columns": (
            "M f 2 1\nC 0 1 0 1\nR 0 1 1 0 1\nE\n",
            "do not fit the header",
        ),
        "empty": ("", "no M line"),
    }
    for name, (body, _) in bodies.items():
        (root / "catalogue" / (name + ".txt")).write_text(body)
    old = m2_handmade.MODELS, m2_handmade.PROJECT_DIR
    m2_handmade.MODELS, m2_handmade.PROJECT_DIR = root, root
    try:
        got = {
            n[len("num_catalogue_") :]: (m, e)
            for n, _, m, e in m2_handmade.numeric_models()
        }
    finally:
        m2_handmade.MODELS, m2_handmade.PROJECT_DIR = old
    for name, (_, reason) in bodies.items():
        m, error = got[name]
        error = error or m2_handmade.not_well_formed(m)
        check(
            (error is None) == (reason is None)
            and (reason is None or reason in error),
            "%s: %s" % (name, error),
        )


def main():
    global ROOT
    args = sys.argv[1:]
    keep = None
    if "--keep" in args:
        keep = args[args.index("--keep") + 1]
        del args[args.index("--keep") : args.index("--keep") + 2]
    wanted = args[0] if args else ""
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        ROOT = Path(keep) if keep else Path(tmp)
        ROOT.mkdir(parents=True, exist_ok=True)
        chosen = [t for t in TESTS if wanted in t.__name__]
        for function in chosen:
            try:
                function()
                print("ok    %s" % function.__name__, flush=True)
            except AssertionError as failure:
                failed += 1
                print(
                    "FAIL  %s: %s" % (function.__name__, failure), flush=True
                )
    print("%d tests, %d failed" % (len(chosen), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
