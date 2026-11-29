# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gate scripts of milestone M2 of the GPU plan on made-up inputs.

    python3 tools/m2_selftest.py [<part of a test name>] [--keep <directory>]

No engine, no device and no node: time series that are made here over the instances of the
three lists (the 240, the 31, the nine), and stand-ins for the tools that the scripts drive.
A check counts only after it failed on its wrong input, so every clause of the gate is made to
fail once and m2_gate.py must end with exit code 1 each time, and with 0 on a series that
meets every clause:

  the order of the sides        each side follows each other side equally often (AM-70 (c))
  the off position              each side within 1.02 of the base engine per size class
  the crossover                 the rule of AS-307, ties to the host, the break-even
  the threshold with its margin open decision 9.28 (b)
  the per-instance clause       the strictest reading, on passes 1 to 3 and on all four
  the confirmation              fixed in advance, every failing cell once
  the sum clause                from the threshold up, the 240 and the 40
  what a series is refused for  two hosts, two GPUs, a missing run, another hash, a fallback

and the same for m2_time.py (the order of the runs, the restart at every run, the hash check,
one build per side, the confirmation runs, summary and compact), m2_arrays.py, m2_hashes.py
and m2_seeds.py with their stand-in tools, m2_handmade.py, and the new columns of
analysis/overheads.py and analysis/stage1c_time.py.

Prints one line per test; exit code 1 when one fails.
"""

import contextlib
import copy
import importlib.util
import io
import json
import os
import random
import shutil
import stat
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import m2_common
import m2_gate
import m2_handmade
import m2_time

HERE = Path(__file__).resolve().parent
SETS = ("bench240", "dev31", "large9")
LISTS = {s: m2_common.entries_of(s) for s in SETS}
MIN_NNZ = 1_300_000
TESTS = []
ROOT = None


def test(function):
    TESTS.append(function)
    return function


def check(condition, text):
    if not condition:
        raise AssertionError(text)


def fresh(name):
    """Return a new directory of this run."""
    path = ROOT / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def script(name, *args, env=None):
    """Run a script of tools/; return its exit code and what it printed."""
    full = dict(os.environ)
    full.update(env or {})
    done = subprocess.run(
        [sys.executable, str(HERE / name)] + [str(a) for a in args],
        capture_output=True,
        text=True,
        env=full,
    )
    return done.returncode, done.stdout + done.stderr


def expect(result, code, *needles, absent=()):
    """Check the exit code of a script and what it printed."""
    got, text = result
    check(
        got == code,
        "exit code %d, expected %d:\n%s" % (got, code, text[-1500:]),
    )
    for needle in needles:
        check(
            needle in text, "the output lacks %r:\n%s" % (needle, text[-1500:])
        )
    for needle in absent:
        check(needle not in text, "the output holds %r" % needle)


# ---- a made-up series ----


def host_state(nnz):
    return 1e-5 + 4e-8 * nnz


def device_state(nnz):
    return 0.025 + 1.5e-8 * nnz


def rest(nnz):
    return 1e-4 + 3e-7 * nnz


def make_record(series, set_name, p, entry, side, device=None):
    """Return one run of the made-up engine in the form of m2_time.py."""
    nnz = entry["nnz"]
    if device is None:
        device = side in ("D", "DM", "DH", "D0") or (
            side == "C" and nnz >= MIN_NNZ
        )
    state = device_state(nnz) if device else host_state(nnz)
    outside = {
        "state": state,
        "start": 0.0,
        "storage": 0.0,
        "finish": 0.0,
        "hash": 0.0,
    }
    report = {
        "status": "reduced",
        "original": {"rows": entry["rows"], "cols": entry["cols"], "nnz": nnz},
        "reduced": {
            "rows": entry["rows"] // 2,
            "cols": entry["cols"] // 2,
            "nnz": nnz // 2,
        },
        "seconds": rest(nnz) + state,
        "seconds_outside_rules": outside,
        "hash": "%016x" % zlib.crc32(entry["name"].encode()),
        "rounds": 3,
        "rebuilds": 1,
        "rules": {},
    }
    if side != "A":
        shares = (
            (0.2, 0.05, 0.15, 0.05, 0.25, 0.2, 0.1, 0.0)
            if device
            else (0, 0, 0, 0, 0, 0, 1, 0)
        )
        for part, share in zip(m2_common.STATE_PARTS, shares):
            outside[part] = share * state
        outside["state_release"] = (1e-9 if device else 2e-9) * nnz
        report["state_build"] = {
            "built_by": "device" if device else "host",
            "fallback": "none",
            "memory_path": "pinned" if device else "auto",
            "state_build": {"B": "host", "D": "device"}.get(side, "auto"),
            "state_build_min_nnz": MIN_NNZ,
            "host_arrays": "zero_filled",
            "huge_pages": False,
            "minor_faults": nnz // 100,
            "bytes_uploaded": 12 * nnz if device else 0,
            "bytes_downloaded": 28 * nnz if device else 0,
            "device_bytes_peak": 60 * nnz if device else 0,
            "device_bytes_planned": 64 * nnz + 1000 if device else 0,
            "host_bytes": 28 * nnz if device else 0,
        }
        if side not in ("P", "H"):
            report["state_build"].update(
                {"context_seconds": 0.6, "warm_up_seconds": 0.05}
            )
    return {
        "series": series,
        "set": set_name,
        "pass": p,
        "instance": entry["name"],
        "side": side,
        "node": "made-up",
        "host": "host-1",
        "gpu": "H200 GPU-1",
        "cpus": 28,
        "cpu_list": "0-27",
        "load": [1.0, 1.0, 1.0],
        "start": "2026-11-29T00:00:00Z",
        "wall": report["seconds"] + 0.01,
        "returncode": 0,
        "report": report,
    }


def good_series(series):
    """Return {set: [runs]} of a series that meets every clause."""
    sides = [s[0] for s in m2_time.SERIES[series]]
    out = {}
    for set_name in SETS:
        out[set_name] = [
            make_record(series, set_name, p, entry, side)
            for p, order in enumerate(m2_common.side_orders(sides, 4), start=1)
            for entry in LISTS[set_name]
            for side in order
        ]
    return out


GOOD = {}


def series_copy(series):
    if series not in GOOD:
        GOOD[series] = good_series(series)
    return copy.deepcopy(GOOD[series])


def runs_of(
    records, set_name=None, instance=None, side=None, passes=None, where=None
):
    """Yield the runs of a made-up series that match."""
    for name, rows in records.items():
        if set_name is not None and name != set_name:
            continue
        for r in rows:
            if instance is not None and r["instance"] != instance:
                continue
            if side is not None and r["side"] != side:
                continue
            if passes is not None and r["pass"] not in passes:
                continue
            if where is not None and not where(r):
                continue
            yield r


def scale(run, whole=1.0, state=1.0, add=0.0):
    """Change the whole-call seconds of a run, or its state seconds with their parts."""
    report = run["report"]
    report["seconds"] = report["seconds"] * whole + add
    outside = report["seconds_outside_rules"]
    for part in ("state",) + m2_common.STATE_PARTS:
        if part in outside:
            outside[part] *= state


def write_series(directory, records, kind="runs"):
    for set_name, rows in records.items():
        with open(
            Path(directory) / ("%s.%s.jsonl" % (set_name, kind)), "w"
        ) as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return directory


def nearest(set_name, nnz, low=0, high=10**12):
    """Return the entry of a list whose nonzeros are nearest to a count, inside a range."""
    inside = [e for e in LISTS[set_name] if low <= e["nnz"] < high]
    return min(inside, key=lambda e: abs(e["nnz"] - nnz))


def gate(mode, records, *args, name=None):
    directory = write_series(fresh(name or "gate"), records)
    return script("m2_gate.py", mode, directory, *args)


def nnz_of(run):
    return run["report"]["original"]["nnz"]


# ---- the functions of the gate ----


@test
def order_of_the_sides():
    orders = m2_common.side_orders(["1", "2", "3", "4"], 4)
    check(
        [" ".join(o) for o in orders]
        == ["1 2 4 3", "2 3 1 4", "3 4 2 1", "4 1 3 2"],
        "not the orders of the spec: %s" % orders,
    )
    counts = m2_common.follow_counts(orders)
    pairs = {(a, b) for a in "1234" for b in "1234" if a != b}
    check(
        set(counts) == pairs and set(counts.values()) == {1},
        "not each pair once: %s" % counts,
    )
    check(m2_common.balanced(orders), "four sides, four passes: balanced")
    for k in range(4):
        check(
            sorted(o[k] for o in orders) == list("1234"),
            "each side once in every position",
        )
    check(
        not m2_common.balanced(m2_common.side_orders(list("1234"), 3)),
        "three passes cannot balance",
    )
    check(
        not m2_common.balanced(m2_common.side_orders(list("1234"), 5)),
        "five passes cannot balance",
    )
    check(
        m2_common.balanced(m2_common.side_orders(list("1234"), 8)),
        "eight passes balance",
    )
    check(
        m2_common.balanced(m2_common.side_orders(list("123456"), 6)),
        "six sides, six passes",
    )
    check(
        m2_common.balanced(m2_common.side_orders(list("123"), 6)),
        "three sides, six passes",
    )
    check(
        not m2_common.balanced(m2_common.side_orders(list("123"), 3)),
        "three sides, three passes",
    )
    across = m2_common.follow_counts(orders, across_instances=True)
    check(
        sorted(across.values()) == [1] * 8 + [2] * 4,
        "with the instance before: four pairs twice",
    )
    expect(
        script("m2_time.py", "order", "--series", "on"),
        0,
        "pass 1: A B D C",
        "equally often: yes",
    )
    expect(
        script("m2_time.py", "order", "--series", "off"), 0, "pass 4: G A H P"
    )
    expect(
        script("m2_time.py", "order", "--series", "on", "--passes", "3"),
        1,
        "equally often: no",
    )
    plan = m2_time.build_plan(["x", "y"], ["A", "B", "C", "D"], 4)
    check(
        plan[:8]
        == [(1, "x", s) for s in "ABDC"] + [(1, "y", s) for s in "ABDC"],
        "the plan",
    )
    check(
        len(plan) == 32 and plan[-4:] == [(4, "y", s) for s in "DACB"],
        "the last pass",
    )


@test
def size_classes():
    borders = [
        (49_999, 0),
        (50_000, 1),
        (99_999, 1),
        (100_000, 2),
        (199_999, 2),
        (200_000, 3),
    ]
    borders += [
        (999_999, 3),
        (1_000_000, 4),
        (9_999_999, 4),
        (10_000_000, 5),
        (0, 0),
    ]
    for nnz, wanted in borders:
        check(
            m2_common.size_class(nnz) == wanted,
            "%d nonzeros: class %d" % (nnz, wanted),
        )
    counts = [0] * 6
    for e in LISTS["bench240"]:
        counts[m2_common.size_class(e["nnz"])] += 1
    check(
        counts == [93, 21, 29, 67, 28, 2],
        "the classes of the 240 (PLAN:458): %s" % counts,
    )
    check(
        len(LISTS["dev31"]) == 31 and len(LISTS["large9"]) == 9,
        "the 31 and the nine",
    )
    both = {e["name"] for e in LISTS["bench240"]} & {
        e["name"] for s in SETS[1:] for e in LISTS[s]
    }
    check(len(both) == 29, "29 of the 40 are in the 240: %d" % len(both))
    for label, sets, wanted in (
        ("the 240", SETS[:1], 25),
        ("the 40", SETS[1:], 18),
    ):
        n = sum(1 for s in sets for e in LISTS[s] if e["nnz"] >= MIN_NNZ)
        check(
            n == wanted,
            "%s from 1.3e6 nonzeros: %d, the spec says %d"
            % (label, n, wanted),
        )


@test
def the_bound_of_the_clause():
    check(not m2_gate.slower(1.05, 1.0), "exactly 5% slower is inside")
    check(m2_gate.slower(1.0501, 1.0), "5.01% slower is outside")
    check(
        not m2_gate.slower(0.0119, 0.010),
        "1.9 ms slower is inside, whatever the ratio",
    )
    check(m2_gate.slower(0.0121, 0.010), "2.1 ms and 21% slower is outside")
    check(
        not m2_gate.slower(0.5, 1.0) and not m2_gate.slower(1.0, 1.0),
        "faster and equal",
    )
    check(
        m2_gate.slower(0.1061, 0.1) and not m2_gate.slower(0.1049, 0.1),
        "6% and 4.9% at 100 ms",
    )


@test
def crossover_rule():
    def rows(*triples):
        return [("i%d" % k, n, h, d) for k, (n, h, d) in enumerate(triples)]

    t, at, host, candidates = m2_gate.crossover(
        rows((100, 1, 2), (200, 1, 0.9), (300, 1, 0.5))
    )
    check(
        (t, host) == (200, 3) and abs(at - 2.4) < 1e-12,
        "the smallest summed time: %s %s" % (t, at),
    )
    check(
        [c[2] for c in candidates] == [True, True, False],
        "the candidate with a slower instance",
    )
    check(candidates[2][3] == "i0", "the instance that forbids it")
    t = m2_gate.crossover(rows((100, 1, 2), (200, 1, 1.04), (300, 1, 0.5)))[0]
    check(
        t == 300,
        "an instance inside the bound that costs time moves the threshold up: %s"
        % t,
    )
    blocked = rows((100, 1, 0.1), (200, 1, 1.2), (300, 1, 0.5))
    check(
        m2_gate.crossover(blocked)[0] == 300,
        "nothing below a slower instance is allowed",
    )
    check(
        m2_gate.crossover(blocked, per_instance=False)[0] == 100,
        "the break-even ignores it",
    )
    check(
        m2_gate.first_gain(blocked) == 100,
        "faster in the sum from the smallest size",
    )
    check(
        m2_gate.crossover(rows((100, 1, 1), (200, 1, 1)))[0] is None,
        "ties go to the host",
    )
    check(
        m2_gate.crossover(rows((200, 1, 1), (300, 1, 0.5)))[0] == 300,
        "equal sums: the larger",
    )
    check(
        m2_gate.crossover(rows((100, 1, 1.5), (200, 1, 1.01)))[0] is None,
        "the host alone",
    )
    check(
        m2_gate.first_gain(rows((100, 1, 1.5), (200, 1, 1.01))) is None,
        "no gain anywhere",
    )
    same = rows((200, 1, 0.5), (200, 1, 1.3), (300, 1, 0.9))
    check(
        m2_gate.crossover(same)[0] == 300,
        "two instances of one size, one of them slower",
    )
    check(
        m2_gate.crossover(rows((100, 0.010, 0.0119)))[0] is None,
        "allowed, but no gain",
    )
    check(m2_gate.crossover([])[0] is None, "no instance")


@test
def threshold_with_the_margin():
    rows = [
        ("a", 100, 1, 0.95),
        ("b", 150, 1, 0.95),
        ("c", 250, 1, 0.8),
        ("d", 400, 1, 0.5),
    ]
    rows.append(("e", 900, 1, 0.5))
    check(
        m2_gate.threshold_with_margin(rows, 100) == 150,
        "5% from 100 to 200, 12.5% from 150 to 300",
    )
    check(
        m2_gate.threshold_with_margin(rows, 400) == 400,
        "at the crossover itself",
    )
    check(
        m2_gate.threshold_with_margin(rows, None) is None,
        "no crossover, no default",
    )
    check(
        m2_gate.threshold_with_margin(rows[:2], 100) is None,
        "no size with the margin",
    )
    check(
        m2_gate.threshold_with_margin(rows, 100, margin=0.3) == 250,
        "a margin of 30%",
    )
    edge = [("a", 100, 1, 0.9), ("b", 201, 1, 5)]
    check(
        m2_gate.threshold_with_margin(edge, 100) == 100,
        "exactly 10% faster, 2 S + 1 is outside",
    )


# ---- the modes of m2_gate.py on made-up series ----


def expected_crossover():
    """The crossover of the made-up engine, computed without the gate's function."""
    sizes = sorted({e["nnz"] for s in SETS for e in LISTS[s]})
    best, best_sum = None, 0.0
    for t in sizes:
        gain = sum(device_state(n) - host_state(n) for n in sizes if n >= t)
        allowed = all(
            not m2_gate.slower(device_state(n), host_state(n))
            for n in sizes
            if n >= t
        )
        if allowed and gain <= best_sum - 1e-15:
            best, best_sum = t, gain
    with_margin = None
    for s in [n for n in sizes if n >= best]:
        window = [n for n in sizes if s <= n <= 2 * s]
        if sum(map(device_state, window)) <= 0.9 * sum(
            map(host_state, window)
        ):
            with_margin = s
            break
    return best, with_margin


@test
def a_series_that_meets_every_clause():
    expect(
        gate("off", series_copy("off")),
        0,
        "the off position holds",
        absent=("MISS", "REFUSED"),
    )
    crossover, default = expected_crossover()
    check(
        crossover is not None and default is not None and default >= crossover,
        "the made-up engine",
    )
    expect(
        gate("crossover", series_copy("on")),
        0,
        "crossover: %d nonzeros" % crossover,
        "the smallest size S at or above the crossover with the device at least 10%% faster in "
        "the sum from S to 2 S): %d" % default,
        "clause 3 holds",
        absent=("REFUSED",),
    )
    expect(
        gate("default", series_copy("on")),
        0,
        "the device from %d input nonzeros" % MIN_NNZ,
        "calls that fell back to the host: 0",
        "verdict of clause 4 as written: holds",
        "verdict of clause 5: holds",
        "the gate of the time clauses (written): holds",
        "the 240, 25 instances",
        "the 40, 18 instances",
        absent=("FAILS", "REFUSED"),
    )


@test
def off_position_each_side_within_two_percent():
    def slow(side, set_name, klass, factor):
        records = series_copy("off")
        for r in runs_of(records, set_name, side=side):
            if m2_common.size_class(nnz_of(r)) == klass:
                scale(r, whole=factor)
        return records

    for klass in range(6):
        label = m2_common.CLASS_NAMES[klass]
        expect(
            gate("off", slow("H", "bench240", klass, 1.03)),
            1,
            "MISS: the 240, class %s: side H is 1.030 times A" % label,
            "a miss of H is repaired",
        )
        expect(
            gate("off", slow("G", "bench240", klass, 1.03)),
            1,
            "MISS: the 240, class %s: side G" % label,
            "a miss of G alone",
        )
    expect(
        gate("off", slow("H", "bench240", 2, 1.019)),
        0,
        "the off position holds",
    )
    expect(gate("off", slow("H", "bench240", 2, 1.021)), 1, "MISS")
    expect(
        gate("off", slow("P", "bench240", 2, 1.5)), 0, "the off position holds"
    )
    expect(
        gate("off", slow("H", "dev31", 2, 1.5)), 0, "the off position holds"
    )
    records = slow("H", "bench240", 3, 1.03)
    for r in runs_of(records, "bench240", side="G"):
        scale(r, whole=1.03)
    expect(
        gate("off", records),
        1,
        "a miss of H is repaired",
        absent=("a miss of G alone",),
    )
    records = series_copy("off")
    for r in runs_of(records, "bench240", side="H", passes=(2,)):
        scale(r, whole=3.0)
    expect(gate("off", records), 0, "the off position holds")
    records = series_copy("off")
    records["bench240"] = [r for r in records["bench240"] if r["side"] != "G"]
    expect(gate("off", records), 1, "the series has no side G")
    records = series_copy("off")
    del records["bench240"]
    expect(gate("off", records), 1, "no runs of the set bench240")
    records = series_copy("off")
    del records["dev31"], records["large9"]
    expect(gate("off", records), 0, "the off position holds")


@test
def a_series_is_refused():
    def refused(change, *needles, mode="default", series="on", absent=()):
        records = series_copy(series)
        change(records)
        expect(gate(mode, records), 1, *needles, absent=absent)

    big = nearest("bench240", 3_000_000)["name"]

    def two_hosts(records):
        for r in runs_of(records, "dev31", passes=(4,)):
            r["host"] = "host-2"

    def two_gpus(records):
        for r in runs_of(records, "large9", passes=(1,)):
            r["gpu"] = "H200 GPU-2"

    def a_run_less(records):
        records["bench240"] = [
            r
            for r in records["bench240"]
            if (r["instance"], r["side"], r["pass"]) != (big, "C", 3)
        ]

    def an_instance_less(records):
        records["dev31"] = [
            r
            for r in records["dev31"]
            if r["instance"] != LISTS["dev31"][0]["name"]
        ]

    def an_error(records):
        run = next(runs_of(records, "bench240", big, "B", (2,)))
        del run["report"]
        run["error"] = "exit code 3"

    def another_hash(records):
        next(runs_of(records, "bench240", big, "D", (2,)))["hash_differs"] = (
            True
        )

    def a_void_run(records):
        next(runs_of(records, "bench240", big, "D", (2,)))["void"] = (
            "another process on the GPU"
        )

    def a_fallback(records):
        build = next(runs_of(records, "bench240", big, "C", (2,)))["report"][
            "state_build"
        ]
        build.update(
            {"built_by": "host_after_device", "fallback": "device_memory"}
        )

    def a_fallback_by_its_builder_alone(records):
        build = next(runs_of(records, "dev31", side="D", passes=(2,)))[
            "report"
        ]["state_build"]
        build["built_by"] = "host_after_device"

    def a_fallback_by_its_reason_alone(records):
        build = next(runs_of(records, "dev31", side="B", passes=(3,)))[
            "report"
        ]["state_build"]
        build["fallback"] = "byte_budget"

    def host_built_above(records):
        next(runs_of(records, "bench240", big, "C", (1,)))["report"][
            "state_build"
        ]["built_by"] = "host"

    def device_built_below(records):
        small = nearest("bench240", 100_000)["name"]
        next(runs_of(records, "bench240", small, "C", (1,)))["report"][
            "state_build"
        ]["built_by"] = "device"

    def peak_above_the_plan(records):
        build = next(runs_of(records, "large9", side="D", passes=(3,)))[
            "report"
        ]["state_build"]
        build["device_bytes_peak"] = build["device_bytes_planned"] + 1

    def forced_run_on_the_host(records):
        next(runs_of(records, "large9", side="D", passes=(1,)))["report"][
            "state_build"
        ]["built_by"] = "host"

    for mode, series in (
        ("default", "on"),
        ("crossover", "on"),
        ("off", "off"),
    ):
        refused(
            two_hosts,
            "REFUSED: the runs name more than one host",
            mode=mode,
            series=series,
        )
        refused(
            two_gpus,
            "REFUSED: the runs name more than one GPU",
            mode=mode,
            series=series,
        )
    for mode in ("default", "crossover"):
        refused(
            a_run_less,
            "REFUSED: bench240: 1 runs of passes 1 to 4 are missing",
            mode=mode,
        )
        refused(
            an_instance_less,
            "REFUSED: dev31: 1 instances of the list were not run",
            mode=mode,
        )
        refused(an_error, "REFUSED: 1 runs without a result", mode=mode)
        refused(
            another_hash,
            "REFUSED: 1 runs with another status, size or hash",
            mode=mode,
        )
        refused(a_void_run, "REFUSED: 1 runs without a result", mode=mode)
        refused(
            forced_run_on_the_host, "side D pass 1: built by host", mode=mode
        )
        refused(
            peak_above_the_plan,
            "side D pass 3: device peak of",
            mode=mode,
        )
    refused(a_fallback, "calls that fell back to the host: 1")
    refused(
        a_fallback_by_its_builder_alone,
        "calls that fell back to the host: 1",
    )
    refused(
        a_fallback_by_its_reason_alone,
        "calls that fell back to the host: 1",
        absent=("state build that is not the side's",),
    )
    refused(
        a_fallback_by_its_reason_alone,
        "REFUSED: 0 runs with a state build that is not the side's, 1 fallbacks",
        mode="crossover",
    )
    refused(host_built_above, "side C pass 1: built by host")
    refused(device_built_below, "side C pass 1: built by device")

    def without(side, set_name):
        def change(records):
            records[set_name] = [
                r for r in records[set_name] if r["side"] != side
            ]

        return change

    def a_fifth_pass(records):
        more = [
            copy.deepcopy(r) for r in runs_of(records, "dev31", passes=(4,))
        ]
        for r in more:
            r["pass"] = 5
        records["dev31"] += more

    refused(without("C", "large9"), "REFUSED: large9: no runs of side C")
    refused(without("A", "dev31"), "REFUSED: dev31: no runs of side A")
    refused(
        without("D", "bench240"),
        "REFUSED: bench240: no runs of side D",
        mode="crossover",
    )
    refused(
        without("A", "bench240"),
        "REFUSED: bench240: no runs of side A",
        mode="off",
        series="off",
    )
    for mode in ("default", "crossover"):
        refused(
            a_fifth_pass,
            "REFUSED: dev31: runs of passes 5, the series has passes 1 to 4",
            mode=mode,
        )

    # A line with "void" takes a run back; the run that follows it replaces it.
    records = series_copy("on")
    run = next(runs_of(records, "bench240", big, "D", (2,)))
    marker = {k: run[k] for k in ("series", "set", "pass", "instance", "side")}
    marker.update({"host": run["host"], "gpu": run["gpu"]})
    marker["void"] = "another process on the GPU"
    records["bench240"].append(marker)
    expect(gate("default", records), 1, "REFUSED: 1 runs without a result")
    rows = [
        m2_common.typed(m2_common.flat_row(r)) for r in records["bench240"]
    ]
    series = m2_gate.series_t({"bench240": rows})
    check(
        sorted(series.runs[("bench240", "D", big)]) == [1, 3, 4],
        "the seconds of a run that was taken back are in no sum",
    )
    records["bench240"].append(copy.deepcopy(run))
    expect(
        gate("default", records),
        0,
        "the gate of the time clauses (written): holds",
    )
    expect(
        gate("default", series_copy("on"), "--min-nnz", "1000000"),
        1,
        "the runs of side C report",
    )
    records = series_copy("on")
    for r in runs_of(records, side="C"):
        del r["report"]["state_build"]["state_build_min_nnz"]
    expect(gate("default", records), 1, "give --min-nnz")
    expect(
        gate("default", records, "--min-nnz", str(MIN_NNZ)),
        0,
        "(written): holds",
    )
    records = series_copy("on")
    del records["large9"]
    expect(gate("default", records), 1, "no runs of the set large9")


@test
def crossover_table_of_all_six_classes():
    records = series_copy("on")
    for set_name in SETS:
        records[set_name] = [
            r for r in records[set_name] if nnz_of(r) < 10_000_000
        ]
    expect(
        gate("crossover", records),
        1,
        "the table lacks the size classes: >= 1e7",
    )
    records = series_copy("on")
    for r in runs_of(records, side="D"):
        before = r["report"]["seconds_outside_rules"]["state"]
        scale(r, state=100.0)
        # The state seconds are a part of the whole call: the gate takes a run whose state
        # seconds are above its whole call as a run without a result.
        r["report"]["seconds"] += 99.0 * before
    expect(
        gate("crossover", records),
        0,
        "crossover: none: no allowed threshold beats the host",
    )
    mid = nearest("bench240", 3_000_000)
    records = series_copy("on")
    for r in runs_of(records, instance=mid["name"], side="D"):
        scale(r, state=2.0)
    crossover = min(
        e["nnz"] for s in SETS for e in LISTS[s] if e["nnz"] > mid["nnz"]
    )
    expect(
        gate("crossover", records),
        0,
        "crossover: %d nonzeros" % crossover,
        "instances that keep the threshold above the break-even:",
        "no: %s" % mid["name"],
    )


def reading_lines(text):
    """Return {(seconds, host, passes): the verdict text} of the readings of clause 4."""
    found = {}
    for line in text.splitlines():
        w = line.split()
        if (
            len(w) > 7
            and w[1:3] == ["seconds", "against"]
            and w[4:6] == ["on", "passes"]
        ):
            found[(w[0], w[3], w[6].rstrip(":"))] = " ".join(w[7:])
    return found


def readings_that_fail(records, *args):
    code, text = gate("default", records, *args)
    lines = reading_lines(text)
    check(len(lines) == 8, "eight readings are printed:\n%s" % text[-800:])
    return (
        code,
        sorted(k for k, v in lines.items() if not v.startswith("holds")),
        text,
    )


@test
def per_instance_clause_in_every_reading():
    every = ",".join(
        "%s:%s:%s" % (m, h, p)
        for m in ("whole", "state")
        for h in "AB"
        for p in ("1-3", "1-4")
    )
    small = nearest("bench240", 500_000)["name"]
    mid = nearest("bench240", 900_000, high=MIN_NNZ)["name"]

    def case(change, wanted, set_name="bench240"):
        records = series_copy("on")
        change(records)
        code, failing, text = readings_that_fail(records)
        check(code == 1, "the gate must fail:\n%s" % text[-600:])
        check(
            failing == sorted(wanted),
            "failing readings %s, expected %s" % (failing, sorted(wanted)),
        )
        check(
            "verdict of clause 4 as written: FAILS" in text,
            "the verdict as written",
        )
        check("  FAILS %-9s" % set_name in text, "the failing cell is printed")
        others = ",".join(
            r for r in every.split(",") if tuple(r.split(":")) not in wanted
        )
        if others:
            expect(
                gate("default", records, "--readings", others),
                0,
                "(no condition: --readings)",
            )
        one = ":".join(wanted[0])
        expect(
            gate("default", records, "--readings", one),
            1,
            "verdict of clause 4 as written: FAILS, 1 cells",
        )

    def base_engine_faster(records):
        for r in runs_of(records, "bench240", small, "A"):
            scale(r, whole=0.94)

    case(base_engine_faster, [("whole", "A", "1-3"), ("whole", "A", "1-4")])

    def host_path_faster_state(records):
        for r in runs_of(records, "bench240", mid, "B"):
            scale(r, state=0.9)

    case(
        host_path_faster_state, [("state", "B", "1-3"), ("state", "B", "1-4")]
    )

    def slow_on_three_passes(records):
        for r in runs_of(records, "bench240", small, "C", passes=(1, 2, 3)):
            scale(r, whole=1.08)

    case(slow_on_three_passes, [("whole", "A", "1-3"), ("whole", "B", "1-3")])

    def host_fast_on_the_fourth(records):
        for r in runs_of(records, "bench240", small, "A", passes=(4,)):
            scale(r, whole=0.92)

    case(host_fast_on_the_fourth, [("whole", "A", "1-4")])

    def state_on_the_31(records):
        name = nearest("dev31", 900_000, high=MIN_NNZ)["name"]
        for r in runs_of(records, "dev31", name, "C"):
            scale(r, state=1.2)

    case(
        state_on_the_31,
        [("state", h, p) for h in "AB" for p in ("1-3", "1-4")],
        "dev31",
    )

    def whole_on_the_nine(records):
        name = LISTS["large9"][0]["name"]
        for r in runs_of(records, "large9", name, "C"):
            host = rest(nnz_of(r)) + host_state(nnz_of(r))
            r["report"]["seconds"] = 1.06 * host

    case(
        whole_on_the_nine,
        [("whole", h, p) for h in "AB" for p in ("1-3", "1-4")],
        "large9",
    )

    tiny = min(LISTS["bench240"], key=lambda e: e["nnz"])["name"]
    for add, code in ((0.0019, 0), (0.0021, 1)):
        records = series_copy("on")
        for r in runs_of(records, "bench240", tiny, "C"):
            scale(r, add=add)
        got, failing, text = readings_that_fail(records)
        check(
            got == code,
            "%.1f ms slower on a tiny instance: exit code %d"
            % (1000 * add, got),
        )
        check(bool(failing) == bool(code), "the 2 ms of the clause")
    records = series_copy("on")
    for r in runs_of(records, "bench240", small, "C"):
        scale(r, whole=1.049)
    expect(
        gate("default", records), 0, "verdict of clause 4 as written: holds"
    )
    records = series_copy("on")
    for r in runs_of(records, "bench240", small, "C", passes=(1, 2, 4)):
        scale(r, whole=2.0)
    expect(
        gate("default", records), 0, "verdict of clause 4 as written: holds"
    )


def confirmation_runs(cells, records, seconds_of, runs=8, host="host-1"):
    """Return {set: [runs]} of the confirmation of the failing cells, as m2_time.py writes it."""
    out = {}
    pairs = sorted(
        {(c["set"], c["instance"], c["side"], c["host"]) for c in cells}
    )
    for set_name, instance, side, other in pairs:
        entry = next(e for e in LISTS[set_name] if e["name"] == instance)
        plan = m2_time.confirm_plan([(instance, side, other)], runs)
        for pair, _, who, rep in plan:
            run = make_record("confirm", set_name, None, entry, who)
            del run["pass"]
            run.update({"pair": pair, "rep": rep, "host": host})
            seconds_of(run)
            out.setdefault(set_name, []).append(run)
    return out


def cells_of(records):
    return m2_gate.failing_cells(
        m2_gate.series_t(
            {
                s: [m2_common.typed(m2_common.flat_row(r)) for r in rows]
                for s, rows in records.items()
            }
        )
    )


@test
def confirmation_fixed_in_advance():
    plan = m2_time.confirm_plan([("x", "C", "A")], 8)
    check(
        [p[2] for p in plan] == list("CAACCAACCAACCAAC"),
        "side, host, host, side, repeated",
    )
    check(
        sorted(p[3] for p in plan if p[2] == "C") == list(range(1, 9)),
        "eight runs of the side",
    )
    check(
        sorted(p[3] for p in plan if p[2] == "A") == list(range(1, 9)),
        "eight runs of the host",
    )
    small = nearest("bench240", 500_000)["name"]

    def series(factor, passes):
        records = series_copy("on")
        for r in runs_of(records, "bench240", small, "C", passes=passes):
            scale(r, whole=factor)
        return records

    # Noise: slow on three passes, as fast as the hosts in every confirmation run.
    records = series(1.08, (1, 2, 3))
    cells = cells_of(records)
    check(
        len(cells) == 2 and {c["host"] for c in cells} == {"A", "B"},
        "two failing cells: %s" % cells,
    )
    directory = write_series(fresh("confirm_series"), records)
    clean = write_series(
        fresh("confirm_clean"),
        confirmation_runs(cells, records, lambda r: None),
        "confirm",
    )
    expect(
        script("m2_gate.py", "default", directory), 1, "no confirmation given"
    )
    expect(
        script("m2_gate.py", "default", directory, "--confirm", clean),
        1,
        "CLEARED bench240",
        "verdict of clause 4 as written: FAILS, 2 cells",
        "verdict of clause 4 with the confirmation: holds",
        "the gate of the time clauses (written): DOES NOT HOLD",
    )
    expect(
        script(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            clean,
            "--verdict",
            "confirmed",
        ),
        0,
        "the gate of the time clauses (confirmed): holds",
    )
    expect(
        script("m2_gate.py", "default", directory, "--verdict", "confirmed"),
        1,
        "no confirmation was given",
    )

    # A real loss of 8% on every run: the confirmation does not clear it.
    records = series(1.08, (1, 2, 3, 4))
    cells = cells_of(records)
    check(len(cells) == 4, "four failing cells: %d" % len(cells))
    directory = write_series(fresh("confirm_series"), records)

    def slow_side(run):
        if run["side"] == "C":
            scale(run, whole=1.08)

    slow = write_series(
        fresh("confirm_slow"),
        confirmation_runs(cells, records, slow_side),
        "confirm",
    )
    expect(
        script(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            slow,
            "--verdict",
            "confirmed",
        ),
        1,
        "STILL FAILS bench240",
        "verdict of clause 4 with the confirmation: FAILS, 4 cells",
    )
    # 6% on purpose (the attack plan): fails as written and after the confirmation.
    records = series(1.06, (1, 2, 3, 4))
    cells = cells_of(records)
    directory = write_series(fresh("confirm_series"), records)

    def six_percent(run):
        if run["side"] == "C":
            scale(run, whole=1.06)

    six = write_series(
        fresh("confirm_six"),
        confirmation_runs(cells, records, six_percent),
        "confirm",
    )
    expect(
        script(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            six,
            "--verdict",
            "confirmed",
        ),
        1,
        "verdict of clause 4 with the confirmation: FAILS, 4 cells",
    )

    # One fast confirmation run of the side is enough for the smallest of all runs.
    def one_fast(run):
        if run["side"] == "C" and run["rep"] != 5:
            scale(run, whole=1.08)

    lucky = write_series(
        fresh("confirm_lucky"),
        confirmation_runs(cells, records, one_fast),
        "confirm",
    )
    expect(
        script(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            lucky,
            "--verdict",
            "confirmed",
        ),
        0,
        "CLEARED",
    )
    # Too few confirmation runs, a confirmation of another machine, a confirmation with a failed run.
    records = series(1.08, (1, 2, 3))
    cells = cells_of(records)
    directory = write_series(fresh("confirm_series"), records)
    short = write_series(
        fresh("confirm_short"),
        confirmation_runs(cells, records, lambda r: None, runs=5),
        "confirm",
    )
    expect(
        script(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            short,
            "--verdict",
            "confirmed",
        ),
        1,
        "5 of 8 confirmation runs of side C",
    )
    other = confirmation_runs(cells, records, lambda r: None, host="host-2")
    other = write_series(fresh("confirm_other"), other, "confirm")
    expect(
        script(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            other,
            "--verdict",
            "confirmed",
        ),
        1,
        "REFUSED: the confirmation ran on another host or GPU",
    )
    failed = confirmation_runs(cells, records, lambda r: None)
    del failed["bench240"][3]["report"]
    failed["bench240"][3]["error"] = "exit code 1"
    failed = write_series(fresh("confirm_failed"), failed, "confirm")
    expect(
        script(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            failed,
            "--verdict",
            "confirmed",
        ),
        1,
        "REFUSED: the confirmation has 1 runs without a result",
    )
    empty = fresh("confirm_empty")
    expect(
        script(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            empty,
            "--verdict",
            "confirmed",
        ),
        1,
        "0 of 8 confirmation runs",
    )


@test
def one_engine_as_two_sides_shows_the_noise_floor():
    """The attack plan: the same binary as two sides must not fail after the confirmation."""
    noise = random.Random(7)

    def jitter(run):
        report = run["report"]
        state = report["seconds_outside_rules"]["state"]
        other = report["seconds"] - state
        scale(run, state=1.0 + noise.expovariate(1 / 0.03))
        new_state = report["seconds_outside_rules"]["state"]
        report["seconds"] = (
            other * (1.0 + noise.expovariate(1 / 0.03)) + new_state
        )

    records = series_copy("on")
    for set_name in SETS:
        for r in records[set_name]:
            if r["side"] == "C" and nnz_of(r) < MIN_NNZ:
                r["report"] = copy.deepcopy(
                    next(
                        x
                        for x in records[set_name]
                        if x["instance"] == r["instance"]
                        and x["side"] == "B"
                        and x["pass"] == r["pass"]
                    )["report"]
                )
                r["report"]["state_build"]["state_build"] = "auto"
    for r in runs_of(records):
        jitter(r)
    cells = cells_of(records)
    below = [c for c in cells if c["host"] == "B" and c["nnz"] < MIN_NNZ]
    check(
        cells and below,
        "the noise makes cells fail: %d, %d below the threshold"
        % (len(cells), len(below)),
    )
    directory = write_series(fresh("noise_series"), records)
    confirm = write_series(
        fresh("noise_confirm"),
        confirmation_runs(cells, records, jitter),
        "confirm",
    )
    expect(
        script("m2_gate.py", "default", directory),
        1,
        "the noise floor of this series: %d cells fail against B below the threshold"
        % len(below),
        "verdict of clause 4 as written: FAILS, %d cells" % len(cells),
        "side B against itself: passes (1, 3) against (2, 4)",
    )
    expect(
        script(
            "m2_gate.py",
            "default",
            directory,
            "--confirm",
            confirm,
            "--verdict",
            "confirmed",
        ),
        0,
        "verdict of clause 4 with the confirmation: holds",
        "the gate of the time clauses (confirmed): holds",
    )


@test
def sum_clause_from_the_threshold_up():
    def above(records, sets, side, **change):
        for set_name in sets:
            for r in runs_of(records, set_name, side=side):
                if nnz_of(r) >= MIN_NNZ:
                    scale(r, **change)
        return records

    def device_as_slow_as(records, sets, factor):
        """Side C from the threshold up: its state build costs `factor` times the host's."""
        for set_name in sets:
            for r in runs_of(records, set_name, side="C"):
                if nnz_of(r) >= MIN_NNZ:
                    scale(
                        r,
                        state=factor
                        * host_state(nnz_of(r))
                        / device_state(nnz_of(r)),
                    )
                    r["report"]["seconds"] = rest(
                        nnz_of(r)
                    ) + factor * host_state(nnz_of(r))
        return records

    code, text = gate(
        "default", device_as_slow_as(series_copy("on"), ("bench240",), 1.03)
    )
    check(
        code == 1 and "verdict of clause 4 as written: holds" in text,
        "3% slower passes clause 4",
    )
    check(
        "the 240, 25 instances" in text and "A %s: FAILS" % "" not in text,
        "the line of the 240",
    )
    lines = [
        line
        for line in text.splitlines()
        if line.startswith("  the 240") or line.startswith("  the 40")
    ]
    check(
        lines[0].endswith("FAILS") and lines[1].endswith("holds"),
        "the 240 fails, the 40 holds: %s" % lines,
    )
    check("verdict of clause 5: FAILS" in text, "the verdict of clause 5")

    code, text = gate(
        "default",
        device_as_slow_as(series_copy("on"), ("dev31", "large9"), 1.03),
    )
    lines = [
        line
        for line in text.splitlines()
        if line.startswith("  the 240") or line.startswith("  the 40")
    ]
    check(
        code == 1
        and lines[0].endswith("holds")
        and lines[1].endswith("FAILS"),
        "the 40 fails: %s" % lines,
    )

    code, text = gate(
        "default", device_as_slow_as(series_copy("on"), SETS, 1.0)
    )
    check(
        code == 1 and "verdict of clause 5: FAILS" in text,
        "equal sums are not smaller",
    )
    # The same state seconds as the hosts and a faster whole call: the state sums decide.
    records = device_as_slow_as(series_copy("on"), SETS, 1.0)
    for r in runs_of(records, side="C"):
        if nnz_of(r) >= MIN_NNZ:
            r["report"]["seconds"] *= 0.9
    code, text = gate("default", records)
    lines = [line for line in text.splitlines() if "state seconds C" in line]
    check(
        code == 1 and [line.endswith("FAILS") for line in lines] == [True] * 2,
        "equal state sums fail whatever the whole call does: %s" % lines,
    )
    check("NOT FASTER" not in text, "the whole call is faster")
    code, text = gate(
        "default", device_as_slow_as(series_copy("on"), SETS, 0.999)
    )
    check(
        code == 0 and "verdict of clause 5: holds" in text,
        "0.1%% faster in the sum holds:\n%s" % text[-900:],
    )

    # Faster than the host path of the tool, slower than the base engine.
    records = device_as_slow_as(series_copy("on"), ("bench240",), 0.99)
    above(records, ("bench240",), "A", state=0.985)
    code, text = gate("default", records)
    check(
        code == 1 and "verdict of clause 4 as written: holds" in text,
        "inside the bound per instance",
    )
    check(
        "verdict of clause 5: FAILS" in text, "the sum against the base engine"
    )

    # The state build is faster, the release of the state takes it back.
    records = series_copy("on")
    for r in runs_of(records, "bench240", side="C"):
        if nnz_of(r) >= MIN_NNZ:
            r["report"]["seconds_outside_rules"]["state_release"] = (
                2.0 * host_state(nnz_of(r))
            )
    code, text = gate("default", records)
    check(
        code == 1
        and "against B" in text
        and "NOT FASTER: not shipped" in text,
        "the whole call with the release",
    )
    lines = [line for line in text.splitlines() if "whole call" in line]
    check(
        [("NOT FASTER" in line) for line in lines]
        == [True, False, False, False],
        "slower against B on the 240 alone: %s" % lines,
    )
    check(
        "state seconds C" in text and ": holds" in text,
        "the state sums hold beside it",
    )

    # Only instances below the threshold are slower in the sum: no part of clause 5.
    records = series_copy("on")
    for r in runs_of(records, side="C"):
        if nnz_of(r) < MIN_NNZ:
            scale(r, state=1.04)
    code, text = gate("default", records)
    check(
        code == 0 and "verdict of clause 5: holds" in text,
        "below the threshold the sum clause does not look",
    )


@test
def compact_tables_give_the_same_verdict():
    records = series_copy("on")
    small = nearest("bench240", 500_000)["name"]
    for r in runs_of(records, "bench240", small, "A"):
        scale(r, whole=0.94)
    directory = write_series(fresh("compact"), records)
    code, text = script("m2_gate.py", "default", directory)
    expect(
        script("m2_time.py", "compact", directory),
        0,
        "bench240.runs.csv.gz: 3840 runs",
    )
    for path in directory.glob("*.jsonl"):
        path.unlink()
    code2, text2 = script("m2_gate.py", "default", directory)
    check(code == code2 == 1, "the same exit code from the compact tables")

    def keep(t):
        return [
            line
            for line in t.splitlines()
            if "verdict" in line or "FAILS" in line
        ]

    check(
        keep(text) == keep(text2),
        "the same verdicts and cells:\n%s\n%s" % (keep(text), keep(text2)),
    )
    rows = m2_common.read_runs(directory / "bench240.runs.csv.gz")
    check(
        len(rows) == 3840
        and rows[0]["host"] == "host-1"
        and rows[0]["gpu"] == "H200 GPU-1",
        "rows",
    )


@test
def extra_pass_is_printed():
    sides = [s[0] for s in m2_time.SERIES["extra"]]
    records = {
        set_name: [
            make_record("extra", set_name, 1, entry, side)
            for entry in LISTS[set_name]
            for side in sides
        ]
        for set_name in SETS
    }
    expect(gate("extra", records), 0, "bench240, state seconds", "side D0")


# ---- m2_time.py with a stand-in tool ----

FAKE_PRESOLVE = r'''#!/usr/bin/env python3
"""A stand-in for gprs_presolve: FAKE_PLAN names a JSON file
{"seconds": {"<instance>|<arguments>": [per call...] or a number, "<instance>": ...},
 "hash": {"<instance>|<arguments>": "..."}, "exit": {"<instance>|<arguments>": code},
 "nnz": {"<instance>": n}, "min_nnz": n, "hashes": false}; calls are counted in <plan>.calls."""
import json, os, sys, zlib

args = sys.argv[1:]
name = os.path.basename(args[0])[: -len(".csr")]
out = args[args.index("--json") + 1] if "--json" in args else None
rest = [a for k, a in enumerate(args[1:], start=1) if a != "--json" and args[k - 1] != "--json"]
tag = name + "|" + " ".join(rest)
plan = json.load(open(os.environ["FAKE_PLAN"])) if os.environ.get("FAKE_PLAN") else {}
count = 0
while os.environ.get("FAKE_PLAN"):
    marker = "%s.calls.%08x.%d" % (os.environ["FAKE_PLAN"], zlib.crc32(tag.encode()), count)
    try:
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL))
        break
    except FileExistsError:
        count += 1
if count == 0 and tag in plan.get("gpu_busy", []):
    open(os.environ["FAKE_SMI_APPS"], "w").write("GPU-fake, 4242, other_tool, 1000\n")
code = plan.get("exit", {}).get(tag, 0)
if code:
    sys.stderr.write("stand-in: asked to fail\n")
    sys.exit(code)
seconds = plan.get("seconds", {}).get(tag, plan.get("seconds", {}).get(name, 0.05))
if isinstance(seconds, list):
    seconds = seconds[min(count, len(seconds) - 1)]
nnz = plan.get("nnz", {}).get(name, 1000)
state = 0.2 * seconds
report = {
    "instance": args[0],
    "status": "reduced",
    "original": {"rows": 10, "cols": 10, "nnz": nnz},
    "reduced": {"rows": 5, "cols": 5, "nnz": nnz // 2},
    "seconds": seconds,
    "seconds_outside_rules": {"state": state, "start": 0.0, "storage": 0.0, "finish": 0.0, "hash": 0.0},
    "hash": plan.get("hash", {}).get(tag, "%016x" % zlib.crc32(name.encode())),
    "rounds": 2,
    "rebuilds": 0,
    "options": {},
    "rules": {"row_rules": {"calls": 1, "work": 10, "seconds": 0.5 * seconds}},
}
if "--base" not in rest:
    forced = rest[rest.index("--state-build") + 1] if "--state-build" in rest else "auto"
    device = forced == "device" or (forced == "auto" and nnz >= plan.get("min_nnz", 1300000))
    builder = plan.get("built_by", {}).get(tag, "device" if device else "host")
    parts = dict.fromkeys(
        ["state_upload", "state_device_alloc", "state_device", "state_device_free",
         "state_download", "state_landing", "state_host", "state_failed_attempt"], 0.0)
    parts["state_host" if builder != "device" else "state_device"] = state
    parts["state_release"] = 0.001
    report["seconds_outside_rules"].update(parts)
    report["state_build"] = {
        "built_by": builder, "fallback": plan.get("fallback", {}).get(tag, "none"),
        "memory_path": plan.get("memory_path", {}).get(
            tag, rest[rest.index("--memory-path") + 1] if "--memory-path" in rest else "auto"),
        "state_build": forced,
        "state_build_min_nnz": plan.get("min_nnz", 1300000), "minor_faults": 7,
        "context_seconds": 0.5, "warm_up_seconds": 0.04,
    }
if "--phase-hashes" in rest and plan.get("hashes", True):
    report["build_hash"] = plan.get("build_hash", {}).get(tag, "b" + report["hash"][1:])
    report["phase_hashes"] = plan.get("phase_hashes", {}).get(tag, ["p0" + name, "p1" + name])
text = json.dumps(report)
print(text)
if out:
    open(out, "w").write(text)
'''


def stand_in(directory, name, text):
    """Write a stand-in tool and return its path."""
    path = Path(directory) / name
    path.write_text(
        text.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1)
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def time_setup(name, names, plan=None):
    """Return directory, the arguments of a made-up series on the stand-in, and the environment."""
    root = fresh(name)
    tool = stand_in(root, "fake_presolve", FAKE_PRESOLVE)
    dumps = root / "dumps"
    dumps.mkdir()
    for n in names:
        (dumps / (n + ".csr")).write_bytes(b"")
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan or {}))
    args = [
        "--series",
        "on",
        "--set",
        "dev31",
        "--only",
        ",".join(names),
        "--out",
        root / "out",
    ]
    args += [
        "--tool",
        "base=%s" % tool,
        "--tool",
        "device=%s" % tool,
        "--args",
        "A=--base",
    ]
    args += ["--dumps", dumps, "--no-gpu-check", "--no-lock", "--pause", "0"]
    return root, args, {"FAKE_PLAN": str(plan_path)}, tool, plan_path


def records_of(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


@test
def driver_runs_the_plan_and_restarts_at_every_run():
    names = [e["name"] for e in LISTS["dev31"][:3]]
    root, args, env, _, _ = time_setup("time_plan", names)
    expect(
        script("m2_time.py", "plan", *args, env=env),
        0,
        "48 runs in the plan, 0 done",
    )
    runs = 0
    while True:
        code, text = script(
            "m2_time.py", "chunk", *args, "--budget", "0", env=env
        )
        runs += 1
        check(
            code in (0, 3), "a chunk ends with 0 or 3: %d\n%s" % (code, text)
        )
        if code == 0 or runs > 60:
            break
    check(
        runs == 48, "one run per chunk with a budget of 0 s: %d chunks" % runs
    )
    records = records_of(root / "out" / "dev31.runs.jsonl")
    keys = [(r["pass"], r["instance"], r["side"]) for r in records]
    check(
        keys == m2_time.build_plan(names, ["A", "B", "C", "D"], 4),
        "the runs in the order of the plan",
    )
    check(len(set(keys)) == 48, "no run twice")
    for r in records:
        check(
            r["host"]
            and r["cpus"]
            and "load" in r
            and len(r["tool_checksum"]) == 16,
            "the record names the machine",
        )
        check(
            "options" not in r["report"] and "instance" not in r["report"],
            "options and path are left out",
        )
    description = json.loads((root / "out" / "dev31.series.json").read_text())
    check(
        description["balanced"]
        and description["orders"][0] == ["A", "B", "D", "C"],
        "the series file",
    )
    check(
        [s["args"] for s in description["sides"]]
        == [
            ["--base"],
            ["--state-build", "host"],
            [],
            ["--state-build", "device"],
        ],
        "the arguments of the sides",
    )
    expect(
        script("m2_time.py", "chunk", *args, env=env), 0, "0 runs", "0 left"
    )
    expect(
        script("m2_time.py", "plan", *args, env=env),
        0,
        "48 done (0 with an error, 0 voided runs), 0 left",
    )
    expect(
        script("m2_time.py", "drive", *args, env=env),
        0,
        "done: 0 runs with an error, 0 with another result",
    )
    expect(
        script("m2_time.py", "summary", root / "out"),
        0,
        "dev31_C/summary.json: 3 instances",
    )
    summary = json.loads(
        (root / "out" / "summary" / "dev31_C" / "summary.json").read_text()
    )
    row = summary["instances"][0]
    check(
        row["seconds"] == 0.05
        and len(row["all_seconds"]) == 4
        and row["same_hash"],
        "the fastest pass",
    )
    check(
        "state_build" in row
        and "state_release" in row["seconds_outside_rules"],
        "the keys of M2",
    )
    check(
        summary["tool"]["side"] == "C" and summary["machine"]["host"],
        "the side and the machine",
    )


@test
def driver_checks_the_hash_of_every_run():
    names = [e["name"] for e in LISTS["dev31"][:2]]
    plan = {"hash": {names[1] + "|--state-build device": "0000000000000bad"}}
    root, args, env, _, _ = time_setup("time_hash", names, plan)
    expect(
        script("m2_time.py", "drive", *args, env=env),
        1,
        "%s side D: status, sizes or hash differ from the first run"
        % names[1],
        "4 with another result",
    )
    records = records_of(root / "out" / "dev31.runs.jsonl")
    wrong = [
        (r["instance"], r["side"]) for r in records if r.get("hash_differs")
    ]
    check(
        wrong == [(names[1], "D")] * 4,
        "the four runs of side D are marked: %s" % wrong,
    )
    series = m2_gate.load_series(root / "out")
    check(len(series.differ) == 4, "the gate sees them")
    check(
        any(
            "another status, size or hash" in line
            for line in m2_gate.problems(series, lists=False, required=())
        ),
        "and refuses the series",
    )


@test
def driver_keeps_one_build_per_side():
    names = [e["name"] for e in LISTS["dev31"][:2]]
    root, args, env, tool, plan_path = time_setup("time_build", names)
    expect(script("m2_time.py", "chunk", *args, "--budget", "0", env=env), 3)
    with open(tool, "a") as f:
        f.write("\n# another build\n")
    expect(
        script("m2_time.py", "chunk", *args, env=env),
        1,
        "a series has one build per side",
    )
    expect(
        script("m2_time.py", "drive", *args, env=env),
        1,
        "the chunk ended with exit code 1",
    )
    check(
        len(records_of(root / "out" / "dev31.runs.jsonl")) == 1,
        "nothing ran with the other build",
    )
    other = [a if a != "--state-build host" else a for a in args] + [
        "--args",
        "B=--state-build host --huge-pages",
    ]
    expect(
        script("m2_time.py", "chunk", *other, env=env),
        1,
        "a series has one build per side",
    )
    missing = args + ["--tool", "A=%s" % (root / "no_such_tool")]
    expect(
        script("m2_time.py", "chunk", *missing, env=env),
        1,
        "cannot read the tool of side A",
    )

    # A failed run is kept as an error, fails the drive, and is run again on request.
    key = names[0] + "|--state-build host"
    root, args, env, tool, plan_path = time_setup(
        "time_error", names, {"exit": {key: 3}}
    )
    expect(
        script("m2_time.py", "drive", *args, env=env),
        1,
        "done: 4 runs with an error",
    )
    plan_path.write_text("{}")
    expect(
        script("m2_time.py", "drive", *args, env=env),
        1,
        "done: 4 runs with an error",
    )
    expect(
        script("m2_time.py", "drive", *args, "--retry-errors", env=env),
        0,
        "done: 0 runs with an error",
    )
    series = m2_gate.load_series(root / "out")
    check(
        not series.bad,
        "the repeated runs replace the failed ones: %s" % series.bad,
    )
    expect(
        script(
            "m2_time.py",
            "drive",
            *args,
            "--until",
            "00:00",
            "--retry-errors",
            env=env,
        ),
        0,
    )
    root, args, env, _, _ = time_setup("time_until", names)
    expect(
        script("m2_time.py", "drive", *args, "--until", "00:00", env=env),
        4,
        "stopped at the deadline",
    )


FAKE_SMI = r'''#!/usr/bin/env python3
"""A stand-in for nvidia-smi: one GPU; the compute processes are the lines of FAKE_SMI_APPS."""
import os, sys

query = sys.argv[1]
if query == "--query-gpu=index,name,uuid":
    print("0, Fake H200, GPU-fake")
elif query.startswith("--query-gpu="):
    print("0, GPU-fake, 12, 0")
elif query.startswith("--query-compute-apps=") and os.path.exists(os.environ["FAKE_SMI_APPS"]):
    sys.stdout.write(open(os.environ["FAKE_SMI_APPS"]).read())
'''


def gpu_setup(name, names, plan):
    """As time_setup, with the stand-in for nvidia-smi and the GPU check on."""
    root, args, env, _, _ = time_setup(name, names, plan)
    stand_in(root, "nvidia-smi", FAKE_SMI)
    apps = root / "apps"
    env["PATH"] = "%s:%s" % (root, os.environ["PATH"])
    env["FAKE_SMI_APPS"] = str(apps)
    return root, [a for a in args if a != "--no-gpu-check"], env, apps


@test
def driver_voids_a_run_beside_another_process_on_the_gpu():
    names = [e["name"] for e in LISTS["dev31"][:2]]
    busy = names[0] + "|--state-build device"
    root, args, env, apps = gpu_setup("time_gpu", names, {"gpu_busy": [busy]})
    path = root / "out" / "dev31.runs.jsonl"
    apps.write_text("GPU-fake, 1, other_tool, 500\n")
    expect(
        script("m2_time.py", "chunk", *args, env=env),
        5,
        "another process is on the GPU",
    )
    check(not path.read_text(), "nothing runs beside it")
    apps.unlink()
    expect(
        script("m2_time.py", "chunk", *args, env=env),
        5,
        "another process is on the GPU: ['4242 other_tool 1000']",
        "%s side D: void" % names[0],
    )
    records = records_of(path)
    check(len(records) == 4, "three runs and the line that voids the third")
    check(
        records[-1].get("void") and "report" not in records[-1],
        "the run before is taken back",
    )
    check(
        [r["side"] for r in records] == ["A", "B", "D", "D"],
        "the third run of the plan",
    )
    check(
        records[0]["gpu"] == "Fake H200 GPU-fake"
        and records[0]["gpu_before"]["apps"] == [],
        "the GPU in the record",
    )
    expect(
        script("m2_time.py", "plan", *args, env=env),
        0,
        "2 done (0 with an error, 1 voided runs), 30 left",
    )
    expect(
        script(
            "m2_time.py",
            "drive",
            *args,
            "--busy-pause",
            "0",
            "--busy-limit",
            "2",
            env=env,
        ),
        5,
        "another process stayed on the GPU",
    )
    apps.unlink()
    expect(
        script("m2_time.py", "drive", *args, env=env),
        0,
        "done: 0 runs with an error",
    )
    records = records_of(path)
    check(
        len(records) == 34 and sum(1 for r in records if r.get("void")) == 1,
        "32 runs, the run that was taken back and the line that voids it: %d"
        % len(records),
    )
    keys = [m2_time.key_of(r) for r in records if "report" in r]
    check(len(set(keys)) == 32 and len(keys) == 33, "one run ran twice")
    series = m2_gate.load_series(root / "out")
    found = m2_gate.problems(series, lists=False, required=())
    check(
        not found and series.gpus == {"Fake H200 GPU-fake"},
        "the series is whole: %s" % found,
    )
    # A run that is voided three times stays, as a run without a result.
    root, args, env, apps = gpu_setup("time_gpu_stuck", names, {})
    path = root / "out" / "dev31.runs.jsonl"
    expect(script("m2_time.py", "chunk", *args, "--budget", "0", env=env), 3)
    first = records_of(path)[0]
    keys = ("series", "set", "pass", "instance", "side", "host", "gpu")
    marker = {k: first[k] for k in keys}
    marker["void"] = "another process on the GPU after the run"
    with open(path, "a") as f:
        for _ in range(3):
            f.write(json.dumps(marker) + "\n")
    expect(
        script("m2_time.py", "drive", *args, env=env),
        1,
        "done: 1 runs with an error",
    )
    check(
        m2_gate.load_series(root / "out").bad,
        "the gate sees a run without a result",
    )


@test
def driver_confirms_every_failing_cell_once():
    names = [e["name"] for e in LISTS["dev31"][:3]]
    slow, fine = names[1], names[2]
    # Side C: slow on the first three calls (the passes 1 to 3), then as fast as the hosts.
    plan = {
        "seconds": {slow + "|": [0.2, 0.2, 0.2, 0.1], slow: 0.1, fine: 0.1}
    }
    root, args, env, _, plan_path = time_setup("time_confirm", names, plan)
    expect(script("m2_time.py", "drive", *args, env=env), 0)
    series = m2_gate.load_series(root / "out")
    cells = m2_gate.failing_cells(series)
    wanted = {(slow, m, h, "1-3") for m in ("whole", "state") for h in "AB"}
    check(
        {(c["instance"], c["metric"], c["host"], c["passes"]) for c in cells}
        == wanted,
        "the failing cells: %s" % cells,
    )
    confirm = args[args.index("--tool") :] + ["--out", root / "confirm"]
    expect(
        script("m2_time.py", "confirm", root / "out", *confirm, env=env),
        0,
        "4 failing cells: the confirmation is fixed",
    )
    stored = json.loads((root / "confirm" / "confirm_plan.json").read_text())
    check(
        len(stored["cells"]) == 4 and stored["runs"] == 8,
        "the plan of the confirmation",
    )
    records = records_of(root / "confirm" / "dev31.confirm.jsonl")
    check(
        len(records) == 32,
        "16 runs for each of the two pairs: %d" % len(records),
    )
    check(
        [r["side"] for r in records[:16]] == list("CAACCAACCAACCAAC"),
        "side, host, host, side",
    )
    check(
        [r["side"] for r in records[16:]] == list("CBBCCBBCCBBCCBBC"),
        "the second pair",
    )
    check(
        {r["pair"] for r in records} == {"C:A", "C:B"}
        and {r["instance"] for r in records} == {slow},
        "the pairs",
    )
    check(
        all(r["series"] == "confirm" and "pass" not in r for r in records),
        "confirmation records",
    )
    confirmation = m2_gate.load_series(root / "confirm", "confirm")
    for c in cells:
        cleared, a, b, note = m2_gate.confirm_cell(c, series, confirmation)
        check(
            cleared and a == b,
            "the cell is cleared on the smallest of all runs: %s %s %s"
            % (a, b, note),
        )
    # A second call confirms nothing twice, also when the series has grown a failing cell.
    plan["seconds"][fine + "|"] = 0.5
    plan_path.write_text(json.dumps(plan))
    with open(root / "out" / "dev31.runs.jsonl", "a") as f:
        for r in records_of(root / "out" / "dev31.runs.jsonl"):
            if r["instance"] == fine and r["side"] == "C":
                r["report"]["seconds"] = 0.5
                f.write(json.dumps(r) + "\n")
    check(
        len(m2_gate.failing_cells(m2_gate.load_series(root / "out"))) > 4,
        "the series now has more cells",
    )
    expect(script("m2_time.py", "confirm", root / "out", *confirm, env=env), 0)
    check(
        len(records_of(root / "confirm" / "dev31.confirm.jsonl")) == 32,
        "no run was added",
    )
    again = json.loads((root / "confirm" / "confirm_plan.json").read_text())
    check(again == stored, "the plan is the plan of the first call")
    elsewhere = args[args.index("--tool") :] + ["--out", root / "confirm"]
    expect(
        script(
            "m2_time.py", "confirm", root / "plan.json", *elsewhere, env=env
        ),
        1,
        "the plan of another series",
    )


# ---- m2_arrays.py with a stand-in tool ----

FAKE_COMPARE = r'''#!/usr/bin/env python3
"""A stand-in for gprs_state_compare; --fault and --lie choose what it reports."""
import json, os, sys

args = sys.argv[1:]
out = args[args.index("--json") + 1]
fault = args[args.index("--fault") + 1] if "--fault" in args else "none"
lie = args[args.index("--lie") + 1] if "--lie" in args else "none"
arrays = {
    "none": [],
    "reverse_column": ["csc.index", "csc.twin", "csr.twin"],
    "drop_lock": ["up_locks"],
    "singleton_plus_one": ["row_singletons"],
    "fold_merge_order": ["min_act.hi", "min_act.lo", "max_act.hi", "max_act.lo"],
    "fill_wrong_constant": ["implied_lower"],
}[fault]
result = {
    "instance": os.path.basename(args[0]),
    "memory_path": args[args.index("--memory-path") + 1],
    "arrays_compared": 62,
    "differ": [{"array": a, "different": 1, "first": 0} for a in arrays],
    "nan": 0,
    "guard_changed": False,
    "built_by": "device",
    "equal": not arrays,
}
code = 3 if arrays else 0
if lie == "fallback":
    result["built_by"] = "host_after_device"
    code = 3
elif lie == "silent_fallback":
    result["built_by"] = "host"
elif lie == "nothing_compared":
    result["arrays_compared"] = 0
elif lie == "nan":
    result["nan"] = 2
elif lie == "guard":
    result["guard_changed"] = True
elif lie == "exit":
    code = 3
elif lie == "equal_with_differences":
    result["differ"] = ["csc.index"]
elif lie == "names":
    result["differ"] = ["csc.index"]
    result["equal"] = False
    code = 3
elif lie == "no_report":
    sys.exit(0)
elif lie == "not_json":
    open(out, "w").write("equal")
    sys.exit(0)
elif lie == "managed_only" and result["memory_path"] == "managed":
    result["differ"], result["equal"], code = ["csc.value"], False, 3
elif lie == "second_run" and ".run1." in out:
    result["differ"], result["equal"], code = ["csc.value"], False, 3
open(out, "w").write(json.dumps(result))
sys.exit(code)
'''


@test
def arrays_clause_fails_on_every_planted_fault():
    root = fresh("arrays")
    tool = stand_in(root, "fake_compare", FAKE_COMPARE)
    names = [e["name"] for e in LISTS["dev31"][:3]]
    (root / "dumps").mkdir()
    for n in names:
        (root / "dumps" / (n + ".csr")).write_bytes(b"")

    def run(*more, only=names):
        args = [
            "--tool",
            tool,
            "--dumps",
            root / "dumps",
            "--set",
            "dev",
            "--only",
            ",".join(only),
        ]
        return script(
            "m2_arrays.py",
            *args,
            "--paths",
            "pinned,managed",
            "--runs",
            "3",
            "--jobs",
            "2",
            "--out",
            root / "out",
            *more,
        )

    expect(
        run(),
        0,
        "dev pinned: 3 instances, 9 runs, 558 arrays compared, 0 arrays that differ, 0 NaN, "
        "0 guard words changed, 0 states not built by the device, 0 instances not run",
        "dev managed: 3 instances, 9 runs",
        "clause 1 on this set: holds",
    )
    summary = json.loads((root / "out" / "summary.json").read_text())
    check(
        len(summary["rows"]) == 18 and summary["identity"]["tool_checksum"],
        "the summary",
    )
    check(
        "host" in summary["identity"]
        and "gpu" in summary["identity"]
        and "commit" in summary["identity"],
        "the identity",
    )
    differing = {
        "reverse_column": 3,
        "drop_lock": 1,
        "singleton_plus_one": 1,
        "fold_merge_order": 4,
        "fill_wrong_constant": 1,
    }
    for fault, count in differing.items():
        expect(
            run("--tool-arg=--fault", "--tool-arg=%s" % fault),
            1,
            "dev pinned: 3 instances, 9 runs, 558 arrays compared, %d arrays that differ"
            % (9 * count),
            "clause 1 on this set: DOES NOT HOLD",
        )
    lies = {
        "fallback": "9 states not built by the device",
        "silent_fallback": "built by host",
        "nothing_compared": "0 arrays compared",
        "nan": "18 NaN",
        "guard": "9 guard words changed",
        "exit": "exit code 3",
        "equal_with_differences": "differ: csc.index",
        "names": "differ: csc.index",
        "no_report": "3 instances not run",
        "not_json": "the report is not JSON",
        "managed_only": "dev managed: 3 instances, 9 runs, 558 arrays compared, 9 arrays that differ",
    }
    for lie, needle in lies.items():
        expect(
            run("--tool-arg=--lie", "--tool-arg=%s" % lie),
            1,
            needle,
            "DOES NOT HOLD",
        )
    expect(
        run(
            "--tool-arg=--lie", "--tool-arg=managed_only", "--paths", "pinned"
        ),
        0,
        "holds",
    )
    expect(run("--min-arrays", "63"), 1, "62 arrays compared")
    (root / "dumps" / (names[2] + ".csr")).unlink()
    expect(run(), 1, "1 instances not run", "no dump")
    expect(run(only=names[:2]), 0, "dev pinned: 2 instances, 6 runs")
    shutil.rmtree(root / "out")
    expect(
        run("--tool-arg=--lie", "--tool-arg=second_run", only=names[:2]),
        1,
        "run 1: exit code 3",
    )


# ---- m2_hashes.py on runs of run_engine.py with the stand-in ----


def engine_run(root, tool, out, plan, names, reps, *tool_args):
    plan_path = root / ("%s.plan.json" % out)
    plan_path.write_text(json.dumps(plan))
    args = [
        "--tool",
        tool,
        "--dumps",
        root / "dumps",
        "--set",
        "dev",
        "--only",
        ",".join(names),
    ]
    args += ["--reps", reps, "--jobs", "2", "--out", root / out]
    args += ["--tool-arg=%s" % a for a in tool_args]
    return script("run_engine.py", *args, env={"FAKE_PLAN": str(plan_path)})


@test
def hash_clause_fails_on_every_hash_and_on_a_fallback():
    root = fresh("hashes")
    tool = stand_in(root, "fake_presolve", FAKE_PRESOLVE)
    names = [e["name"] for e in LISTS["dev31"][:3]]
    (root / "dumps").mkdir()
    for n in names:
        (root / "dumps" / (n + ".csr")).write_bytes(b"")
    forced = (
        "--state-build",
        "device",
        "--memory-path",
        "pinned",
        "--phase-hashes",
    )
    tag = names[1] + "|" + " ".join(forced)
    expect(
        engine_run(
            root, tool, "base", {}, names, 1, "--base", "--phase-hashes"
        ),
        0,
    )
    expect(engine_run(root, tool, "host", {}, names, 1, "--phase-hashes"), 0)
    expect(engine_run(root, tool, "pinned", {}, names, 3, *forced), 0)
    expect(
        script("m2_hashes.py", root / "base", root / "host", root / "pinned"),
        0,
        "reference %s: 3 instances, 1 repetitions; 0 without a report"
        % (root / "base"),
        'pinned: 3 instances, 9 repetitions, 0 reports whose "hash" differs, 0 reports whose '
        '"phase_hashes" differs, 0 reports whose "build_hash" differs, 0 reports not built by the device',
        "host: 3 instances, 3 repetitions",
        "clause 2 on these runs: holds",
    )
    for kind, value in (
        ("phase_hashes", ["p0", "other"]),
        ("build_hash", "b00000000000000d"),
    ):
        expect(
            engine_run(
                root, tool, "wrong", {kind: {tag: value}}, names, 3, *forced
            ),
            0,
        )
        expect(
            script(
                "m2_hashes.py", root / "base", root / "host", root / "wrong"
            ),
            1,
            '3 reports whose "%s" differs' % kind,
            "%s: %s rep 0" % (kind, names[1]),
            "DOES NOT HOLD",
        )
    engine_run(
        root,
        tool,
        "wrong",
        {"hash": {tag: "000000000000dead"}},
        names,
        1,
        *forced,
    )
    # --reps 1: a run with the device forced needs three repetitions, and the exit code 1 is
    # to be that of the hash.
    expect(
        script("m2_hashes.py", root / "base", root / "wrong", "--reps", 1),
        1,
        '1 reports whose "hash" differs',
        absent=("the clause asks",),
    )
    expect(
        script("m2_hashes.py", root / "base", root / "wrong"),
        1,
        "1 repetitions, the clause asks 3 of a run with the device forced",
    )
    expect(
        engine_run(
            root,
            tool,
            "fell",
            {"built_by": {tag: "host_after_device"}},
            names,
            3,
            *forced,
        ),
        0,
    )
    expect(
        script("m2_hashes.py", root / "base", root / "fell"),
        1,
        "3 reports not built by the device",
        "builder: %s rep 0 (host_after_device" % names[1],
    )
    # --expect any takes the builder out of the check; such runs do not show the clause.
    expect(
        script(
            "m2_hashes.py", root / "base", root / "fell", "--expect", "any"
        ),
        0,
        "the hashes of these runs are those of the reference; no run of these forces the device",
        absent=("clause 2 on these runs: holds",),
    )
    # A report that names a fallback is no build of the device, whoever it names as builder.
    expect(
        engine_run(
            root,
            tool,
            "reason",
            {"fallback": {tag: "size_plan"}},
            names,
            1,
            *forced,
        ),
        0,
    )
    expect(
        script("m2_hashes.py", root / "base", root / "reason", "--reps", 1),
        1,
        "1 reports not built by the device",
        "builder: %s rep 0 (device, fallback size_plan)" % names[1],
    )
    # A run on the other memory path than it was asked for does not count for that path.
    expect(
        engine_run(
            root,
            tool,
            "other_path",
            {"memory_path": {tag: "managed"}},
            names,
            3,
            *forced,
        ),
        0,
    )
    expect(
        script("m2_hashes.py", root / "base", root / "other_path"),
        1,
        "3 on another memory path than pinned",
        "memory path: %s rep 0 (managed)" % names[1],
    )
    # A device tool with the default switch is no run of the clause: a run that forces
    # nothing must be a host build.
    expect(
        engine_run(
            root,
            tool,
            "unforced",
            {"built_by": {names[1] + "|--phase-hashes": "device"}},
            names,
            1,
            "--phase-hashes",
        ),
        0,
    )
    expect(
        script("m2_hashes.py", root / "base", root / "unforced"),
        1,
        "1 reports not built by the host (the run forces nothing)",
    )
    # A build hash of 0 is the hash of a tool that did not compute it: 0 equals 0 shows nothing.
    zero = {"build_hash": {names[1] + "|--base --phase-hashes": "0" * 16}}
    expect(
        engine_run(
            root, tool, "base0", zero, names, 1, "--base", "--phase-hashes"
        ),
        0,
    )
    expect(
        engine_run(
            root,
            tool,
            "pinned0",
            {"build_hash": {tag: "0" * 16}},
            names,
            3,
            *forced,
        ),
        0,
    )
    expect(
        script("m2_hashes.py", root / "base0", root / "pinned0"),
        1,
        "1 without hash or phase_hashes or build_hash",
        '3 reports whose "build_hash" differs',
    )
    expect(
        script(
            "m2_hashes.py", root / "base", root / "host", "--expect", "device"
        ),
        1,
        "3 reports not built by the device",
    )
    expect(
        script(
            "m2_hashes.py", root / "base", root / "pinned", "--expect", "host"
        ),
        1,
        "9 reports not built by the host",
    )
    hosted = ("--state-build", "host", "--huge-pages", "--phase-hashes")
    expect(engine_run(root, tool, "hosted", {}, names, 1, *hosted), 0)
    expect(
        script("m2_hashes.py", root / "base", root / "hosted"),
        0,
        "0 reports not built by the host",
    )
    # A repetition without a report, an instance less, a record of another binary.
    engine_run(root, tool, "broken", {"exit": {tag: 3}}, names, 3, *forced)
    expect(
        script("m2_hashes.py", root / "base", root / "broken"),
        1,
        "3 repetitions without a report",
    )
    expect(engine_run(root, tool, "fewer", {}, names[:2], 3, *forced), 0)
    expect(
        script("m2_hashes.py", root / "base", root / "fewer"),
        1,
        "%s (in one run only)" % names[2],
    )
    record = root / "pinned" / ("%s.rep1.run.json" % names[0])
    text = json.loads(record.read_text())
    text["identity"]["tool_checksum"] = "0" * 64
    record.write_text(json.dumps(text))
    expect(
        script("m2_hashes.py", root / "base", root / "pinned"),
        1,
        "1 repetitions without a report",
        "%s rep 1" % names[0],
    )
    # A reference without the flag, and one whose repetitions differ.
    expect(engine_run(root, tool, "plain", {}, names, 1, "--base"), 0)
    expect(
        script("m2_hashes.py", root / "plain", root / "host"),
        1,
        "the reference holds no phase hashes",
    )
    # Host builds alone: equal hashes, exit code 0, and no word that clause 2 holds.
    expect(
        script("m2_hashes.py", root / "plain", root / "host", "--hash-only"),
        0,
        "no run of these forces the device, so they do not show clause 2",
        absent=("clause 2 on these runs: holds",),
    )
    (root / "plain" / "summary.json").unlink()
    expect(
        script("m2_hashes.py", root / "plain", root / "host"),
        1,
        "no summary.json",
    )


# ---- m2_seeds.py with stand-in identity tools ----

FAKE_IDENT = r'''#!/usr/bin/env python3
"""A stand-in for gprs_ident and its device variant: random <first> <count> <mode> [profile]."""
import json, os, sys

args = sys.argv[1:]
first, count = int(args[1]), int(args[2])
behave = os.environ.get("FAKE_IDENT", "")
forced = os.environ.get("GPRS_STATE_BUILD") == "device"
for seed in range(first, first + count):
    line = "%s seed %d hash %08x" % (" ".join(args[3:]), seed, seed * 2654435761 % 2**32)
    if forced and behave == "wrong_line" and seed == first + 1:
        line += " X"
    print(line)
if forced and behave == "one_line_less":
    pass
elif forced and behave == "one_line_more":
    print("more")
summary = os.environ.get("GPRS_DEVICE_SUMMARY")
if summary and forced and behave != "no_summary":
    calls = 8 * count
    fields = {"calls": calls, "device_builds": calls, "fallbacks": {}, "context_seconds": 0.5}
    if behave == "fallback":
        fields["device_builds"], fields["fallbacks"] = calls - 1, {"device_memory": 1}
    if behave == "not_all":
        fields["device_builds"] = calls - 2
    if behave == "a_fallback_counted_alone":
        fields["fallbacks"] = {"size_plan": 2}
    if behave == "no_calls":
        fields["calls"] = fields["device_builds"] = 0
    if behave == "words":
        open(summary, "w").write("calls=%d device=%d fallbacks=0 context_seconds=0.5\n" % (calls, calls))
    elif behave == "garbage":
        open(summary, "w").write("the device built some states\n")
    else:
        open(summary, "w").write("an earlier line\n" + json.dumps(fields) + "\n")
if behave == "crash" and forced:
    sys.exit(4)
'''


@test
def seed_list_fails_on_a_line_and_on_a_state_of_the_host():
    root = fresh("seeds")
    tool = stand_in(root, "fake_ident", FAKE_IDENT)

    def run(behave, *more):
        args = [
            "--base",
            tool,
            "--device",
            tool,
            "--seeds",
            "1:5",
            "--paths",
            "pinned,managed",
        ]
        return script(
            "m2_seeds.py",
            *args,
            "--runs",
            "3",
            "--out",
            root / "out",
            *more,
            env={"FAKE_IDENT": behave},
        )

    expect(
        run(""),
        0,
        "default_plain_1_5 pinned run 0: 5 lines, 0 differ, 40 calls, 40 device builds, 0 fallbacks",
        "primal_probing_1_5 managed run 2",
        "48 comparisons, 0 fail: the seed list holds",
    )
    expect(
        run("words"),
        0,
        "40 calls, 40 device builds, 0 fallbacks",
        "the seed list holds",
    )
    expect(
        run(
            "",
            "--every-line",
            "--profiles",
            "plain",
            "--modes",
            "default",
            "--seeds",
            "1:5,100:3",
        ),
        0,
        "default_plain_100_3",
        "12 comparisons",
    )
    wrong = {
        "wrong_line": "1 lines differ",
        "one_line_more": "1 lines differ",
        "fallback": "the device built 39 of 40 states, 1 fallbacks",
        "not_all": "the device built 38 of 40 states, 0 fallbacks",
        "a_fallback_counted_alone": "the device built 40 of 40 states, 2 fallbacks",
        "no_calls": "the device built 0 of 0 states",
        "no_summary": "no summary of the device tool",
        "garbage": "no summary of the device tool",
        "crash": "the device tool ended with exit code 4",
    }
    for behave, needle in wrong.items():
        expect(run(behave), 1, needle, "48 fail: the seed list DOES NOT HOLD")
    summary = json.loads((root / "out" / "summary.json").read_text())
    check(
        summary["identity"]["base_checksum"] and summary["rows"][0]["reasons"],
        "the summary of the last failing run",
    )
    expect(run("", "--seeds", "1"), 1, "--seeds takes")


# ---- m2_handmade.py ----


@test
def handmade_models_become_dumps():
    root = fresh("handmade")
    text = "# id: x\nM x 3 2 0x1p-1\nO own only row_rules\nC -inf 1e0 1 -0x1.8p1\nC 0 inf 0 0\nC 2 2 1 1e-300\nR -inf 4 2 0 1.5 2 -1\nR 1 1 1 1 0x1p+2\nP 1 2 3\n"
    (root / "x.txt").write_text(text)
    m = m2_handmade.read_text_model(root / "x.txt")
    check(
        (m["nrows"], m["ncols"], m["row_start"], m["col_index"])
        == (2, 3, [0, 2, 3], [0, 2, 1]),
        "the reader",
    )
    check(
        m["value"] == [1.5, -1.0, 4.0]
        and m["cost"] == [-3.0, 0.0, 1e-300]
        and m["objective_offset"] == 0.5,
        "the numbers",
    )
    check(
        m["col_lower"][0] == -m2_handmade.INF and m["col_type"] == [1, 0, 1],
        "infinite bounds and types",
    )
    check(m2_handmade.not_well_formed(m) is None, "well-formed")
    m2_handmade.write_dump(root / "x.csr", m)
    check(
        (root / "x.csr").stat().st_size
        == 8 + 24 + 8 * 3 + 4 * 3 + 8 * 3 + 16 * 2 + 16 * 3 + 8 * 3 + 3 + 8,
        "the size of the dump",
    )
    check(m2_handmade.read_dump(root / "x.csr") == m, "the dump reads back")

    def broken(change):
        other = copy.deepcopy(m)
        change(other)
        return m2_handmade.not_well_formed(other)

    check(
        "not increasing" in broken(lambda o: o["col_index"].__setitem__(1, 0)),
        "a duplicate entry",
    )
    check(
        "not increasing" in broken(lambda o: o["col_index"].__setitem__(0, 2)),
        "an unsorted row",
    )
    check(
        "coefficient" in broken(lambda o: o["value"].__setitem__(0, 0.0)),
        "an explicit zero",
    )
    check(
        "coefficient"
        in broken(lambda o: o["value"].__setitem__(0, float("inf"))),
        "an infinite coefficient",
    )
    check(
        "out of range" in broken(lambda o: o["col_index"].__setitem__(2, 3)),
        "a column out of range",
    )
    check(
        "bounds"
        in broken(lambda o: o["col_lower"].__setitem__(1, float("nan"))),
        "a NaN bound",
    )
    check(
        "bounds"
        in broken(lambda o: o["col_upper"].__setitem__(1, -m2_handmade.INF)),
        "an upper bound of -inf",
    )
    check(
        "sides"
        in broken(lambda o: o["row_lower"].__setitem__(0, m2_handmade.INF)),
        "a lower side of +inf",
    )
    check(
        "type" in broken(lambda o: o["col_type"].__setitem__(0, 2)),
        "a column type",
    )
    check("sizes" in broken(lambda o: o["cost"].pop()), "a missing cost")
    check(
        "offset"
        in broken(lambda o: o.__setitem__("objective_offset", float("nan"))),
        "the offset",
    )
    check(
        broken(lambda o: o["col_lower"].__setitem__(2, 3.0)) is None,
        "lower above upper is well-formed",
    )
    (root / "bad.csr").write_bytes((root / "x.csr").read_bytes()[:-1])
    for name in ("bad.csr", "x.txt"):
        try:
            m2_handmade.read_dump(root / name)
            check(False, "%s is not a dump" % name)
        except ValueError:
            pass

    empty = next(m2_handmade.unit_models())
    check(
        empty[0] == "empty_0x0"
        and m2_handmade.not_well_formed(empty[2]) is None,
        "the first unit model",
    )
    random_t = m2_handmade.random_t(1)
    values = [random_t.next() for _ in range(3)]
    check(
        values == [908834774, 1093944153, 1392341196],
        "the generator of the unit test: %s" % values,
    )
    with open(m2_common.PROJECT_DIR / "testbed" / "handmade_m2.json") as f:
        listing = json.load(f)
    groups = [e["group"] for e in listing["status"]]
    check(
        (groups.count("numeric"), groups.count("unit")) == (131, 20),
        "the list: %d models" % len(groups),
    )
    check(
        [e["name"] for e in listing["left_out"]]
        == [
            "unit_rows_shuffled",
            "unit_rows_reversed",
            "unit_duplicates",
            "unit_duplicates_shuffled",
        ],
        "the models left out",
    )
    check(
        len({e["name"] for e in listing["status"]}) == 151
        and listing["main"] == [],
        "names are unique",
    )
    entries = m2_common.entries_of("handmade")
    check(
        len(entries) == 151 and all(e["role"] == "status" for e in entries),
        "the set of the runner",
    )
    numeric = sorted(
        n
        for n, _, model, error in m2_handmade.numeric_models()
        if error is None and m2_handmade.not_well_formed(model) is None
    )
    check(
        numeric
        == sorted(
            e["name"] for e in listing["status"] if e["group"] == "numeric"
        ),
        "the list is the list of today's text models",
    )


# ---- the analysis scripts ----


def analysis(name):
    path = m2_common.PROJECT_DIR / "analysis" / name
    spec = importlib.util.spec_from_file_location(
        "m2_selftest_" + name[:-3], path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def printed(function, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = function(*args)
    return result, out.getvalue()


@test
def overhead_columns_of_the_analysis_scripts():
    root = fresh("analysis")
    records = series_copy("on")
    directory = root / "series"
    directory.mkdir()
    write_series(directory, {"bench240": records["bench240"]})
    expect(
        script("m2_time.py", "summary", directory),
        0,
        "bench240_C/summary.json: 240 instances",
    )
    overheads = analysis("overheads.py")
    overheads.TRACK = root / "overheads.csv"
    rows = overheads.engine_rows([directory / "summary" / "bench240_C"])
    line, text = printed(overheads.report, rows, {}, "m2 made-up C", "none")
    state = sum(r["parts"]["state"] for r in rows.values())
    parts = sum(sum(r["state_parts"].values()) for r in rows.values())
    check(abs(state - parts) < 1e-9, "the parts add up to the state seconds")
    check(
        abs(line["overhead_seconds"] - round(state, 3)) < 2e-3,
        "the parts of state are in the overheads once: %s" % line,
    )
    for part in overheads.STATE_PARTS:
        check(part + "_seconds" in line, "the column %s_seconds" % part)
    check(
        line["state_host_seconds"] >= 0
        and line["state_failed_attempt_seconds"] == 0,
        "the host part",
    )
    check(
        "state_release_seconds" in line
        and "context_seconds" in line
        and "warm_up_seconds" in line,
        "release, context, warm-up",
    )
    total = sum(r["total"] for r in rows.values())
    check(
        abs(line["total_seconds"] - round(total, 3)) < 2e-3,
        "the release is outside the total",
    )
    check(
        abs(line["context_seconds"] - 0.6 * 240) < 1e-6,
        "the context seconds stand apart",
    )
    check(
        "release of the state, beside the total and no part of it" in text,
        "the release is printed",
    )
    check(
        "once per process and in no sum" in text
        and "no HiGHS reference seconds" in text,
        "what stands apart",
    )
    printed(overheads.track, line)
    header = (root / "overheads.csv").read_text().splitlines()[0].split(",")
    check(
        "state_upload_seconds" in header
        and "state_release_seconds" in header
        and "warm_up_seconds" in header,
        "the columns of the tracking file",
    )
    base_rows = overheads.engine_rows([directory / "summary" / "bench240_A"])
    base_line, base_text = printed(
        overheads.report, base_rows, {}, "m2 made-up A", "none"
    )
    check(
        not any(
            k.startswith("state_") and k != "state_seconds" for k in base_line
        ),
        "no new column for the base engine: %s" % sorted(base_line),
    )
    check(
        "release" not in base_text,
        "nothing printed for an engine without the keys",
    )

    timing = analysis("stage1c_time.py")
    for side, source in (("base", "A"), ("new", "C")):
        for k in (1, 2, 3):
            target = root / "timing" / ("%s_all_%d" % (side, k))
            target.mkdir(parents=True)
            shutil.copy(
                directory
                / "summary"
                / ("bench240_%s" % source)
                / "summary.json",
                target / "summary.json",
            )
    found, text = printed(
        timing.report, root / "timing", "all", "made-up", 3.0
    )
    check(
        found
        and "state on 240 instances: upload" in text
        and "release" in text,
        "the parts of the state:\n%s" % text,
    )
    check(
        text.count("state on 240 instances") == 1,
        "only the side that reports them",
    )
    check("in no sum: context seconds" in text, "context and warm-up apart")


def main():
    """Run the tests; return the exit code."""
    global ROOT
    args = sys.argv[1:]
    keep = None
    if "--keep" in args:
        k = args.index("--keep")
        keep = Path(args[k + 1])
        del args[k : k + 2]
    wanted = args[0] if args else ""
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        ROOT = keep or Path(tmp)
        ROOT.mkdir(parents=True, exist_ok=True)
        for function in TESTS:
            if wanted not in function.__name__:
                continue
            try:
                function()
                print("ok    %s" % function.__name__, flush=True)
            except AssertionError as error:
                failures += 1
                print("FAIL  %s: %s" % (function.__name__, error), flush=True)
    print(
        "%d tests, %d failed"
        % (sum(1 for f in TESTS if wanted in f.__name__), failures)
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
