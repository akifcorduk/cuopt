# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The time clauses of the gate of milestone M2 of the GPU plan, from the runs of m2_time.py.

    m2_gate.py off <series directory>
    m2_gate.py crossover <series directory>
    m2_gate.py default <series directory> [--confirm <directory>] [--verdict written|confirmed]
                       [--min-nnz <n>] [--readings <metric>:<host>:<passes>,...]
    m2_gate.py extra <series directory>
    m2_gate.py self <run file>... --side <side> [--per-side 3[,4]] [--more 2] [--join <suffix>]

A series directory holds <set>.runs.jsonl (or the compact <set>.runs.csv[.gz]) of the sets
bench240, dev31 and large9 (M2 spec, sections 6.4 and 6.5). The seconds of an instance on a
side are the smallest over the passes; a ratio is the ratio of the sums, with its range over
the passes beside it (PLAN.md, AM-70 (c)).

Every mode refuses a series (exit code 1) whose runs name more than one host or more than one
GPU or no host, in which a side ran with more than one tool binary (over all its sets), that
lacks a run, has a run with an error, has two results of one run (a run that was not taken
back and was run again), or in which a run gave another status, size or
hash than the first run of the instance (compared here, not only by the driver's mark). A run
whose seconds are no measurement counts as a run without a result: whole-call seconds that are
not a positive finite number, no state seconds, a negative or non-finite part (the host part
of the state seconds included), state seconds above the whole call, or parts of the state
seconds that do not add up to the state seconds (M2 spec, sections 3.7 and 12).

off        Series 1, the off position against the base engine: sides A (base), P (M2 before
           T15), H (M2 host build), G (M2 device tool, host forced). Exit code 1 unless, on the
           240, H and G are each at most 1.02 times A in the whole-call seconds of every one of
           the six size classes.
crossover  Clause 3, from sides B (host forced) and D (device forced) of series 2a: the table
           by size class, the crossover by the rule of AS-307, the break-even, the crossover
           without download and landing, the instances around the threshold, and the default
           with the margin of open decision 9.28 (b). Exit code 1 unless the table has all six
           classes from one series on one machine.
default    Clauses 4 and 5 on series 2b. Clause 4, per instance of the 240, the 31 and the
           nine: t(C) is at most the larger of 1.05 t(host) and t(host) + 2 ms, for whole-call
           and state seconds, against A (the base engine) and B (the host path of the tool), on
           passes 1 to 3 and on passes 1 to 4: eight readings, all of them the condition unless
           --readings names fewer. Clause 5, on the 240 and on the 40: from the threshold up
           the summed state seconds of C are below those of B and of A, and so are the
           summed whole-call seconds (with the release of the state against B, which reports
           one). With --confirm every failing cell is evaluated once
           more on the smallest of all its runs, the confirmation runs of m2_time.py confirm
           included: exactly --runs runs of each side of the cell (8, the rule of the spec;
           with another number the verdict with the confirmation is a trial and the gate does
           not hold by it). A confirmation is refused when it holds a run beyond these, two
           results of one run, runs of a cell that does not fail in the series, another
           result than the series, or a plan (confirm_plan.json) with another number of runs:
           no cell is confirmed twice. Both verdicts are printed, "as written" and "with the
           confirmation"; the exit code follows --verdict (default: as written).
extra      The extra pass of m2_time.py (managed path, huge pages, first call), by size class.
           No condition.
self       One engine against itself: the runs of one side of stored run files are dealt
           alternately to two sides, and the per-instance clause is evaluated on --per-side
           runs each, once per rotation of the runs; then the cells that fail are evaluated
           again with --more further runs per side. Says how often noise alone fails the
           clause. No condition.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import m2_common

RELATIVE, ABSOLUTE = 0.05, 0.002
OFF_LIMIT = 1.02
MARGIN = 0.10
# The confirmation of a failing cell: this many further runs of each of its two sides (M2 spec,
# section 6.5). Fixed here, before any series: another number is a trial, not the gate.
CONFIRM_RUNS = 8
# A tool prints its seconds with six decimals: the eight parts of the state seconds and their
# sum are each rounded by at most half a microsecond.
PARTS_TOLERANCE = 5e-6
METRICS = ("whole", "state")
PASS_SETS = ((1, 2, 3), (1, 2, 3, 4))
GROUPS = (("the 240", ("bench240",)), ("the 40", ("dev31", "large9")))
EXPECTED_BUILDER = {
    "A": "host",
    "P": "host",
    "H": "host",
    "G": "host",
    "B": "host",
    "D": "device",
}


def metric_of(row, metric):
    """Return the seconds of a run in one of the readings."""

    def part(name):
        return row.get("s_" + name) or 0.0

    if metric == "whole":
        return row["seconds"]
    if metric == "state":
        return part("state")
    if metric == "whole_release":
        return row["seconds"] + part("state_release")
    if metric == "device":
        return part("state_upload") + part("state_device")
    if metric == "device_all":
        return (
            part("state_upload")
            + part("state_device")
            + part("state_device_alloc")
            + part("state_device_free")
        )
    return part(metric)


def slower(side_seconds, host_seconds):
    """The bound of the per-instance clause: more than the larger of 5% and 2 ms slower."""
    return side_seconds > max(
        (1.0 + RELATIVE) * host_seconds, host_seconds + ABSOLUTE
    )


def unfit_seconds(row):
    """Return why the seconds of a run are no measurement, or None.

    A NaN compares false with everything, so a cell with it would hold; a side without state
    seconds or with seconds of 0 would win every sum; a negative host part, or parts that do
    not add up to the state seconds, are a report that cannot be read as overheads (M2 spec,
    sections 3.7 and 12).
    """
    whole = row.get("seconds")
    if (
        not isinstance(whole, (int, float))
        or not math.isfinite(whole)
        or whole <= 0
    ):
        return "whole-call seconds %r" % (whole,)
    state = row.get("s_state")
    if state is None:
        return "no state seconds"
    names = ("state",) + m2_common.STATE_PARTS + (m2_common.STATE_RELEASE,)
    for name in names:
        value = row.get("s_" + name)
        if value is not None and (not math.isfinite(value) or value < 0):
            return "%s seconds %r" % (name, value)
    if state > whole + PARTS_TOLERANCE:
        return "state seconds %.6f above the whole call %.6f" % (state, whole)
    if row.get("parts_reported"):
        total = sum(row.get("s_" + p) or 0.0 for p in m2_common.STATE_PARTS)
        if abs(total - state) > PARTS_TOLERANCE:
            return (
                "the parts of the state seconds sum to %.6f s, the state seconds are %.6f s"
                % (total, state)
            )
    return None


def result_of(row):
    """Return what every run of an instance must give: status, sizes and hash."""
    keys = ("status", "rows0", "cols0", "nnz0", "rows", "cols", "nnz", "hash")
    return tuple(row.get(k) for k in keys)


class series_t:
    """The runs of a series: per set, side and instance the run of every pass.

    Of several lines of one run the last one counts: a run that was repeated replaces a
    failed one, and a line with "void" takes a run back (m2_time.py). A result that replaces
    a result is kept in `twice`: the driver never runs a run again that it did not take back.
    """

    def __init__(self, rows_by_set):
        self.runs = {}
        self.confirm = {}
        self.bad = {}
        self.differ = {}
        self.twice = {}
        self.results = {}
        self.nnz = {}
        self.hosts = set()
        self.gpus = set()
        self.tools = {}
        for set_name, rows in rows_by_set.items():
            for row in rows:
                if "host" in row:
                    self.hosts.add(row.get("host") or "")
                    self.gpus.add(row.get("gpu") or "")
                if row.get("tool"):
                    self.tools.setdefault(row["side"], set()).add(row["tool"])
                if row.get("pair"):
                    key = (set_name, row["pair"], row["instance"], row["side"])
                    where, slot = (
                        self.confirm.setdefault(key, {}),
                        row.get("rep"),
                    )
                else:
                    key = (set_name, row["side"], row["instance"])
                    where, slot = (
                        self.runs.setdefault(key, {}),
                        row.get("pass"),
                    )
                good = (
                    not row.get("error")
                    and not row.get("void")
                    and row.get("seconds") is not None
                )
                unfit = unfit_seconds(row) if good else None
                label = "%s %s side %s" % (
                    set_name,
                    row["instance"],
                    row["side"],
                )
                self.bad.pop(key + (slot,), None)
                self.differ.pop(key + (slot,), None)
                if good and unfit is None:
                    if slot in where:
                        self.twice[key + (slot,)] = label
                    where[slot] = row
                    self.nnz[(set_name, row["instance"])] = row["nnz0"]
                    first = self.results.setdefault(
                        (set_name, row["instance"]), result_of(row)
                    )
                    if row.get("hash_differs") or first != result_of(row):
                        self.differ[key + (slot,)] = label
                else:
                    where.pop(slot, None)
                    self.bad[key + (slot,)] = (
                        unfit
                        or row.get("error")
                        or row.get("void")
                        or "no report"
                    )

    def sets(self):
        return sorted({k[0] for k in self.runs})

    def sides(self, set_name):
        return sorted({k[1] for k in self.runs if k[0] == set_name})

    def instances(self, set_name):
        """Return the instances of a set with a run, by size."""
        names = {
            k[2]
            for k in self.runs
            if k[0] == set_name and (set_name, k[2]) in self.nnz
        }
        return sorted(names, key=lambda n: (self.nnz[(set_name, n)], n))

    def passes(self, set_name):
        return sorted(
            {p for k, v in self.runs.items() if k[0] == set_name for p in v}
        )

    def rows(self, set_name, side, instance, passes=None):
        by_pass = self.runs.get((set_name, side, instance), {})
        return [
            by_pass[p]
            for p in sorted(by_pass)
            if passes is None or p in passes
        ]

    def values(self, set_name, side, instance, metric, passes=None):
        return [
            metric_of(r, metric)
            for r in self.rows(set_name, side, instance, passes)
        ]

    def best(self, set_name, side, instance, metric, passes=None):
        values = self.values(set_name, side, instance, metric, passes)
        return min(values) if values else None


def load_series(directory, kind="runs"):
    """Return the series of a directory of run files (kind "confirm": the confirmation runs)."""
    files = m2_common.run_files(directory, kind)
    return series_t(
        {name: m2_common.read_runs(path) for name, path in files.items()}
    )


def problems(
    series,
    passes=4,
    required=("bench240", "dev31", "large9"),
    lists=True,
    sides=(),
):
    """Return what makes a series unfit to be judged, as lines.

    Every set of the series is checked: every instance of its list by every side in the
    passes 1 to `passes` and in no other. A required set that the series lacks is a line too,
    and so is a set without one of the `sides` that the mode judges.
    """
    found = []
    sets = sorted(set(required) | set(series.sets()))
    if len(series.hosts) > 1:
        found.append(
            "the runs name more than one host: %s"
            % ", ".join(sorted(series.hosts))
        )
    if len(series.gpus) > 1:
        found.append(
            "the runs name more than one GPU: %s"
            % " | ".join(sorted(series.gpus))
        )
    if "" in series.hosts:
        found.append("runs that name no host: one machine cannot be shown")
    several = sorted(s for s, tools in series.tools.items() if len(tools) > 1)
    if several:
        found.append(
            "side %s ran with more than one tool binary: a series has one build per side, "
            "over all its sets" % ", ".join(several)
        )
    if series.twice:
        found.append(
            "%d runs with two results: a run that was not taken back was run again (%s)"
            % (len(series.twice), "; ".join(sorted(series.twice.values())[:3]))
        )
    if series.bad:
        some = [
            "%s: %s" % (" ".join(str(x) for x in k), v)
            for k, v in sorted(series.bad.items(), key=str)
        ]
        found.append(
            "%d runs without a result (%s)"
            % (len(series.bad), "; ".join(some[:3]))
        )
    if series.differ:
        found.append(
            "%d runs with another status, size or hash than the first run of the instance (%s)"
            % (
                len(series.differ),
                "; ".join(sorted(series.differ.values())[:3]),
            )
        )
    for set_name in sets:
        if set_name not in series.sets():
            found.append("no runs of the set %s" % set_name)
            continue
        present = series.sides(set_name)
        lacking = [s for s in sides if s not in present]
        if lacking:
            found.append(
                "%s: no runs of side %s" % (set_name, ", ".join(lacking))
            )
        other = [p for p in series.passes(set_name) if not 1 <= p <= passes]
        if other:
            found.append(
                "%s: runs of passes %s, the series has passes 1 to %d"
                % (set_name, ", ".join(str(p) for p in other), passes)
            )
        names = series.instances(set_name)
        if lists and set_name in m2_common.SETS:
            wanted = {e["name"] for e in m2_common.entries_of(set_name)}
            lacking = sorted(wanted - set(names))
            if lacking:
                found.append(
                    "%s: %d instances of the list were not run (%s)"
                    % (set_name, len(lacking), ", ".join(lacking[:5]))
                )
        missing = [
            (n, s, p)
            for n in names
            for s in present
            for p in range(1, passes + 1)
            if p not in series.runs.get((set_name, s, n), {})
        ]
        if missing:
            found.append(
                "%s: %d runs of passes 1 to %d are missing (first: %s side %s pass %d)"
                % ((set_name, len(missing), passes) + missing[0])
            )
    return found


def builder_problems(series, min_nnz):
    """Return the runs whose state build is not what the gate takes it for, and the fallbacks.

    A state that was not built by whom the side says; a build whose measured peak of device
    bytes is above its plan (state_build_bytes must not undercount, M2 spec, section 3.8).
    Seconds of a failed attempt are a fallback, whatever the report names as its builder.
    """
    wrong, fallbacks = [], 0
    for (set_name, side, instance), by_pass in series.runs.items():
        for p, row in by_pass.items():
            builder = row.get("built_by") or "host"
            fallbacks += (
                builder == "host_after_device"
                or (row.get("fallback") or "none") != "none"
                or (row.get("s_state_failed_attempt") or 0.0) > 0
            )
            where = "%s %s side %s pass %s" % (set_name, instance, side, p)
            wanted = EXPECTED_BUILDER.get(side)
            if side == "C" and min_nnz is not None:
                wanted = "device" if row["nnz0"] >= min_nnz else "host"
            if wanted is not None and builder != wanted:
                wrong.append("%s: built by %s" % (where, builder))
            peak, planned = (
                row.get("device_bytes_peak") or 0,
                row.get("device_bytes_planned") or 0,
            )
            if peak > planned:
                wrong.append(
                    "%s: device peak of %d bytes above the plan of %d"
                    % (where, peak, planned)
                )
    return wrong, fallbacks


# ---- sums by size class ----


def pass_ratios(series, set_name, names, side, base, metric):
    """Return the ratio of the sums of every pass in which both sides ran every instance."""
    ratios = []
    for p in series.passes(set_name):
        a = [series.values(set_name, side, n, metric, (p,)) for n in names]
        b = [series.values(set_name, base, n, metric, (p,)) for n in names]
        if all(a) and all(b) and sum(v[0] for v in b) > 0:
            ratios.append(sum(v[0] for v in a) / sum(v[0] for v in b))
    return ratios


def class_sums(series, set_name, sides, metric, passes=None):
    """Return per size class: the instances and per side the sum of the smallest seconds."""
    table = []
    names = series.instances(set_name)
    for k, label in enumerate(m2_common.CLASS_NAMES):
        chosen = [
            n
            for n in names
            if m2_common.size_class(series.nnz[(set_name, n)]) == k
            and all(
                series.best(set_name, s, n, metric, passes) is not None
                for s in sides
            )
        ]
        sums = {
            s: sum(series.best(set_name, s, n, metric, passes) for n in chosen)
            for s in sides
        }
        table.append((label, chosen, sums))
    return table


def off_position(
    series, set_name="bench240", base="A", sides=("H", "G"), limit=OFF_LIMIT
):
    """The rule of the off position (AM-70 (b)): each side within `limit` of the base engine.

    In the whole-call seconds of every one of the six size classes. Returns the rows
    (class, instances, side, side sum, base sum, ratio, per-pass ratios, holds) and whether
    every one holds. A class without instances does not hold: the rule names every class.
    """
    rows, holds = [], True
    for label, chosen, sums in class_sums(
        series, set_name, (base,) + tuple(sides), "whole"
    ):
        for side in sides:
            ok = (
                bool(chosen)
                and sums[base] > 0
                and sums[side] <= limit * sums[base]
            )
            ratio = (
                sums[side] / sums[base] if chosen and sums[base] > 0 else None
            )
            ratios = (
                pass_ratios(series, set_name, chosen, side, base, "whole")
                if chosen
                else []
            )
            rows.append(
                (
                    label,
                    len(chosen),
                    side,
                    sums[side],
                    sums[base],
                    ratio,
                    ratios,
                    ok,
                )
            )
            holds = holds and ok
    return rows, holds


# ---- the crossover ----


def pooled(
    series, host, device, host_metric="state", device_metric="state", sets=None
):
    """Return (name, nnz, host seconds, device seconds) per instance; one in two sets once.

    Each side at its smallest seconds over every pass of every set that holds the instance.
    """
    best = {}
    for set_name in sets or series.sets():
        for name in series.instances(set_name):
            a = series.best(set_name, host, name, host_metric)
            b = series.best(set_name, device, name, device_metric)
            if a is None or b is None:
                continue
            nnz = series.nnz[(set_name, name)]
            old = best.get(name)
            best[name] = (
                (nnz, a, b)
                if old is None
                else (nnz, min(a, old[1]), min(b, old[2]))
            )
    return sorted(
        ((n,) + v for n, v in best.items()), key=lambda r: (r[1], r[0])
    )


def crossover(instances, per_instance=True):
    """The crossover by the rule of AS-307 (PLAN:119).

    instances: (name, nnz, host seconds, device seconds). A candidate threshold is an instance
    size: the device builds every instance of at least that size, the host the others. A
    candidate is allowed when no instance at or above it is slower on the device than on the
    host by more than the larger of 5% and 2 ms. Among the allowed candidates the one with the
    smallest summed time is the crossover; ties go to the host, that is to the larger
    threshold, and to no threshold at all when no candidate beats the host on every instance.
    per_instance False drops the condition per instance: the break-even.

    Returns (threshold or None, summed seconds at it, summed seconds of the host alone, the
    candidates as (size, summed seconds, allowed, the instance that forbids it)).
    """
    host_sum = sum(r[2] for r in instances)
    best, best_sum = None, host_sum
    candidates, total, allowed, blocker = [], host_sum, True, None
    for size in sorted({r[1] for r in instances}, reverse=True):
        for name, _, host, device in (r for r in instances if r[1] == size):
            total += device - host
            if per_instance and allowed and slower(device, host):
                allowed, blocker = False, name
        candidates.append((size, total, allowed, blocker))
        if allowed and total < best_sum:
            best, best_sum = size, total
    return best, best_sum, host_sum, candidates


def first_gain(instances):
    """Return the smallest size from which the device is faster in the sum of all above it."""
    best, gain = None, 0.0
    for size in sorted({r[1] for r in instances}, reverse=True):
        gain += sum(r[3] - r[2] for r in instances if r[1] == size)
        if gain < 0:
            best = size
    return best


def threshold_with_margin(instances, start, margin=MARGIN):
    """The default threshold by open decision 9.28 (b) of the M2 spec.

    The smallest instance size S at or above the crossover `start` at which the device is at
    least `margin` faster in the summed seconds of the instances from S to 2 S. None when
    there is no crossover or no such size.
    """
    if start is None:
        return None
    for size in sorted({r[1] for r in instances if r[1] >= start}):
        window = [r for r in instances if size <= r[1] <= 2 * size]
        host, device = sum(r[2] for r in window), sum(r[3] for r in window)
        if device <= (1.0 - margin) * host:
            return size
    return None


# ---- the per-instance clause ----


def pass_label(passes):
    return "%d-%d" % (min(passes), max(passes))


def failing_cells(
    series,
    side="C",
    hosts=("A", "B"),
    metrics=METRICS,
    pass_sets=PASS_SETS,
    sets=None,
):
    """Clause 4 in its strictest reading: every cell in which the side is slower than a host.

    A cell is (set, instance, seconds, host, passes): the side's smallest seconds over the
    passes against the host's. Returns the failing cells with their figures, as dicts.
    """
    cells = []
    for set_name in sets or series.sets():
        for name in series.instances(set_name):
            for metric in metrics:
                for host in hosts:
                    for passes in pass_sets:
                        a = series.best(set_name, side, name, metric, passes)
                        b = series.best(set_name, host, name, metric, passes)
                        if a is None or b is None or not slower(a, b):
                            continue
                        cells.append(
                            {
                                "set": set_name,
                                "instance": name,
                                "nnz": series.nnz[(set_name, name)],
                                "metric": metric,
                                "side": side,
                                "host": host,
                                "passes": pass_label(passes),
                                "side_seconds": a,
                                "host_seconds": b,
                                "ratio": a / b if b > 0 else float("inf"),
                            }
                        )
    return cells


def confirm_cell(cell, series, confirmation, runs=8):
    """The confirmation of one failing cell (M2 spec, section 6.5; open decision 9.11).

    The clause once more on the smallest of all runs of each side: the passes of the cell and
    the confirmation runs 1 to `runs` of its instance and its pair of sides, no others.
    Returns (cleared, side seconds, host seconds, note). A cell that lacks one of these runs
    on a side is not cleared.
    """
    low, high = (int(x) for x in cell["passes"].split("-"))
    passes = tuple(range(low, high + 1))
    pair = "%s:%s" % (cell["side"], cell["host"])
    both = []
    for who in (cell["side"], cell["host"]):
        more = confirmation.confirm.get(
            (cell["set"], pair, cell["instance"], who), {}
        )
        taken = [more[k] for k in range(1, runs + 1) if k in more]
        if len(taken) < runs:
            return (
                False,
                None,
                None,
                "%d of %d confirmation runs of side %s"
                % (len(taken), runs, who),
            )
        values = series.values(
            cell["set"], who, cell["instance"], cell["metric"], passes
        )
        both.append(
            min(values + [metric_of(r, cell["metric"]) for r in taken])
        )
    return not slower(both[0], both[1]), both[0], both[1], ""


def confirmation_problems(series, confirmation, cells, runs, plan=None):
    """Return what makes a confirmation unfit to clear a cell, as lines.

    The confirmation is fixed before the series (M2 spec, section 6.5; open decision 9.11):
    `runs` further runs of each side of every failing cell, once. So: the machine of the
    series; no run without a result, with two results or with another result than the
    series; no run beyond the `runs` of a side and no run of a cell that does not fail in
    the series (a cell is not confirmed twice, and nothing else is confirmed); a plan, where
    m2_time.py confirm left one, with this number of runs.
    """
    found = []
    if (
        len(confirmation.hosts | series.hosts) > 1
        or len(confirmation.gpus | series.gpus) > 1
    ):
        found.append(
            "the confirmation ran on another host or GPU than the series"
        )
    rebuilt = sorted(
        side
        for side, tools in confirmation.tools.items()
        if len(tools | series.tools.get(side, tools)) > 1
    )
    if rebuilt:
        found.append(
            "the confirmation ran side %s with another tool binary than the series"
            % ", ".join(rebuilt)
        )
    if confirmation.bad or confirmation.differ or confirmation.twice:
        found.append(
            "the confirmation has %d runs without a result, %d with another result than its "
            "first run of the instance and %d with two results"
            % (
                len(confirmation.bad),
                len(confirmation.differ),
                len(confirmation.twice),
            )
        )
    other = sorted(
        "%s %s" % key
        for key, result in confirmation.results.items()
        if series.results.get(key) != result
    )
    if other:
        found.append(
            "the confirmation gave another status, size or hash than the series on %d "
            "instances (%s)" % (len(other), ", ".join(other[:3]))
        )
    wanted = {
        (c["set"], "%s:%s" % (c["side"], c["host"]), c["instance"])
        for c in cells
    }
    beyond, stray = 0, set()
    for (set_name, pair, instance, _), by_rep in confirmation.confirm.items():
        if (set_name, pair, instance) not in wanted:
            stray.add("%s %s %s" % (set_name, instance, pair))
        beyond += sum(
            1 for k in by_rep if not isinstance(k, int) or not 1 <= k <= runs
        )
    if beyond:
        found.append(
            "the confirmation has %d runs beyond the %d of a side: a cell is confirmed once"
            % (beyond, runs)
        )
    if stray:
        found.append(
            "the confirmation has runs of %d cells that do not fail in the series (%s): it "
            "is not the confirmation of this series"
            % (len(stray), ", ".join(sorted(stray)[:3]))
        )
    if plan is not None and plan.get("runs") != runs:
        found.append(
            "the confirmation was planned with %s runs per side (confirm_plan.json), the rule "
            "has %d" % (plan.get("runs"), runs)
        )
    return found


def release_problems(series, sides=("B", "C")):
    """Return the lines of a release of the state that only one of the sides reports.

    The whole call of clause 5 is compared with the release on both sides; a side without
    the figure would be compared without the seconds the other pays (M2 spec, section 3.7:
    the release is measured on every side).
    """
    counts = {}
    for (_, side, _), by_pass in series.runs.items():
        if side in sides:
            for row in by_pass.values():
                have = counts.setdefault(side, [0, 0])
                have[row.get("s_state_release") is None] += 1
    if not any(c[0] for c in counts.values()):
        return []
    return [
        "side %s reports no release of the state on %d of %d runs, and a side of the "
        "comparison does" % (side, c[1], c[0] + c[1])
        for side, c in sorted(counts.items())
        if c[1]
    ]


def self_cells(series, side, first, second, metrics=METRICS, sets=None):
    """The noise floor: a side against itself, the passes `first` as the side, `second` as host."""
    cells = []
    for set_name in sets or series.sets():
        for name in series.instances(set_name):
            for metric in metrics:
                a = series.best(set_name, side, name, metric, first)
                b = series.best(set_name, side, name, metric, second)
                if a is not None and b is not None and slower(a, b):
                    cells.append((set_name, name, metric, a, b))
    return cells


# ---- the sum clause ----


def sum_clause(
    series, min_nnz, side="C", hosts=("B", "A"), groups=GROUPS, passes=None
):
    """Clause 5: the state build is faster in the sum from its threshold up.

    Per group of sets (the 240; the 40), over the instances with at least min_nnz input
    nonzeros: the summed state seconds of the side are below those of every host. Beside it,
    the M2 spec's own addition: the summed whole-call seconds are below those of every host
    too, with the release of the state on both sides where the host reports one (side B; the
    base engine reports none, so against it the whole call stands without the release).
    Returns the rows (group, instances, {side: state sum}, [(host, side's whole sum, host's
    whole sum, with the release)], holds, whole holds) and whether all hold.
    """
    rows, all_hold = [], True
    for label, sets in groups:
        chosen = [
            (s, n)
            for s in sets
            if s in series.sets()
            for n in series.instances(s)
            if series.nnz[(s, n)] >= min_nnz
            and all(
                series.best(s, x, n, "state", passes) is not None
                for x in (side,) + tuple(hosts)
            )
        ]
        state = {
            x: sum(series.best(s, x, n, "state", passes) for s, n in chosen)
            for x in (side,) + tuple(hosts)
        }
        whole = []
        for host in hosts:
            released = any(
                r.get("s_state_release") is not None
                for s, n in chosen
                for r in series.rows(s, host, n, passes)
            )
            metric = "whole_release" if released else "whole"
            sums = [
                sum(series.best(s, x, n, metric, passes) for s, n in chosen)
                for x in (side, host)
            ]
            whole.append((host, sums[0], sums[1], released))
        holds = bool(chosen) and all(state[side] < state[h] for h in hosts)
        whole_holds = bool(chosen) and all(w[1] < w[2] for w in whole)
        rows.append((label, len(chosen), state, whole, holds, whole_holds))
        all_hold = all_hold and holds and whole_holds
    return rows, all_hold


# ---- printing ----


def spread(values):
    return "%.3f to %.3f" % (min(values), max(values)) if values else "-"


def print_problems(found):
    for line in found:
        print("REFUSED: %s" % line)


def print_class_table(series, set_name, sides, base, metric, title):
    """Print the sums of a set by size class, and the ratios to the base side.

    Per class one line with each instance at its smallest seconds over the passes, the ratio
    of the sums and its range over the passes; then a line with the sums of the medians and
    of the largest seconds of the instances.
    """
    print(
        "%s, %s seconds (each instance at its smallest over the passes; below it the sums "
        "of the medians / of the largest):" % (set_name, title)
    )
    head = "  %-11s %4s" % ("class", "n") + "".join(" %10s" % s for s in sides)
    print(
        head
        + "".join(
            "  %s/%s (per pass)        " % (s, base)
            for s in sides
            if s != base
        )
    )
    for label, chosen, sums in class_sums(series, set_name, sides, metric):
        if not chosen:
            continue
        line = "  %-11s %4d" % (label, len(chosen)) + "".join(
            " %10.4f" % sums[s] for s in sides
        )
        for s in sides:
            if s == base:
                continue
            ratio = "%.3f" % (sums[s] / sums[base]) if sums[base] > 0 else "-"
            ratios = pass_ratios(series, set_name, chosen, s, base, metric)
            line += "  %s (%s)" % (ratio, spread(ratios))
        print(line)
        spreads = []
        for s in sides:
            values = [series.values(set_name, s, n, metric) for n in chosen]
            spreads.append(
                "%s %.4f / %.4f"
                % (
                    s,
                    sum(statistics.median(v) for v in values),
                    sum(max(v) for v in values),
                )
            )
        print("  %-11s      %s" % ("", ", ".join(spreads)))


def mode_off(args):
    """Series 1: the off position against the base engine."""
    series = load_series(args.directory)
    found = problems(series, required=("bench240",), sides=("A", "H", "G"))
    print_problems(found)
    code = 1 if found else 0
    wrong, fallbacks = builder_problems(series, None)
    if wrong or fallbacks:
        code = 1
        print(
            "REFUSED: %d runs with a state build that is not the side's (every side of the off "
            "position builds on the host), %d fallbacks"
            % (len(wrong), fallbacks)
        )
        for line in wrong[:5]:
            print("  %s" % line)
    for set_name in series.sets():
        sides = [
            s for s in ("A", "P", "H", "G") if s in series.sides(set_name)
        ]
        if "A" not in sides:
            continue
        for metric, title in (("whole", "whole-call"), ("state", "state")):
            print_class_table(series, set_name, sides, "A", metric, title)
        if "P" in sides and "H" in sides:
            whole = class_sums(series, set_name, ("P", "H"), "whole")
            state = class_sums(series, set_name, ("P", "H"), "state")
            for (label, chosen, w), (_, _, s) in zip(whole, state):
                if chosen and w["P"] > 0 and s["P"] > 0:
                    print(
                        "  the effect of T15, %-11s: H over P %.3f whole call, %.3f state"
                        % (label, w["H"] / w["P"], s["H"] / s["P"])
                    )
        for side in sides[1:]:
            above = []
            for name in series.instances(set_name):
                a = series.best(set_name, "A", name, "whole")
                b = series.best(set_name, side, name, "whole")
                if (
                    a is not None
                    and b is not None
                    and a >= 0.01
                    and b > 1.03 * a
                ):
                    above.append("%s %.3f" % (name, b / a))
            print(
                "  side %s above 1.03 among the instances of at least 10 ms: %d%s"
                % (
                    side,
                    len(above),
                    (" (" + ", ".join(above[:8]) + ")") if above else "",
                )
            )
    if "bench240" in series.sets():
        wanted = [s for s in ("H", "G") if s in series.sides("bench240")]
        rows, holds = off_position(series, sides=wanted)
        missed = sorted({r[2] for r in rows if not r[7]})
        for label, n, side, a, b, ratio, ratios, ok in rows:
            if not ok:
                print(
                    "MISS: the 240, class %s: side %s is %s times A (%d instances, per pass %s)"
                    % (
                        label,
                        side,
                        "%.3f" % ratio if ratio else "-",
                        n,
                        spread(ratios),
                    )
                )
        lacking = [s for s in ("H", "G") if s not in wanted]
        if lacking:
            print("MISS: the series has no side %s" % ", ".join(lacking))
        if holds and not lacking:
            print(
                "the off position holds: H and G within %.2f of A in every size class of the 240"
                % OFF_LIMIT
            )
        else:
            code = 1
            if missed == ["G"]:
                print(
                    "a miss of G alone: the cost of a device context in the process; it goes to "
                    "the orchestrator before series 2 starts (M2 spec, open decision 9.12)"
                )
            elif missed:
                print(
                    "a miss of H is repaired, and series 1 is run again, before series 2 starts"
                )
    else:
        code = 1
    self_noise = [
        s
        for s in ("A", "P")
        if "bench240" in series.sets() and s in series.sides("bench240")
    ]
    if len(self_noise) == 2:
        cells = failing_cells(series, side="P", hosts=("A",))
        print(
            "P against A by the per-instance clause (the noise floor when P is the base build "
            "a second time): %d failing cells" % len(cells)
        )
    return code


def print_overheads(series, set_name, side):
    """The columns of section 3.7 of a device side by size class: smallest, median, largest."""
    parts = ("state",) + m2_common.STATE_PARTS + (m2_common.STATE_RELEASE,)
    print(
        "%s, side %s, the parts of the state seconds by size class: the sums of the smallest / "
        "the median / the largest over the passes; stalls: runs whose state seconds are above "
        "1.5 times the smallest of the instance" % (set_name, side)
    )
    names = series.instances(set_name)
    for k, label in enumerate(m2_common.CLASS_NAMES):
        chosen = [
            n
            for n in names
            if m2_common.size_class(series.nnz[(set_name, n)]) == k
        ]
        chosen = [n for n in chosen if series.rows(set_name, side, n)]
        if not chosen:
            continue
        stalls = 0
        for n in chosen:
            values = series.values(set_name, side, n, "state")
            stalls += sum(1 for v in values if v > 1.5 * min(values))
        print(
            "  %-11s %4d instances, %d stalls" % (label, len(chosen), stalls)
        )
        for part in parts:
            columns = [series.values(set_name, side, n, part) for n in chosen]
            low = sum(min(c) for c in columns)
            mid = sum(statistics.median(c) for c in columns)
            high = sum(max(c) for c in columns)
            if high > 0:
                print(
                    "      %-22s %10.4f %10.4f %10.4f" % (part, low, mid, high)
                )


def print_device_extras(series, set_name, sides):
    """Context and warm-up seconds, the warm check, minor faults, device bytes."""
    names = series.instances(set_name)
    for side in sides:
        rows = [r for n in names for r in series.rows(set_name, side, n)]
        if not rows:
            continue
        context, warm, faults = (
            [r[key] for r in rows if r.get(key) is not None]
            for key in ("context_seconds", "warm_up_seconds", "minor_faults")
        )
        line = "  side %s: minor page faults of the state build %s" % (
            side,
            "%d summed" % sum(faults) if faults else "not reported",
        )
        if context:
            line += (
                "; context %.3f s median, apart from every sum"
                % statistics.median(context)
            )
        if warm:
            line += "; warm-up %.3f s median, apart" % statistics.median(warm)
        print(line)
        for k, label in enumerate(m2_common.CLASS_NAMES):
            first = [
                r["warm_first_seconds"] - r["warm_later_seconds"]
                for r in rows
                if r.get("warm_first_seconds") is not None
                and r.get("warm_later_seconds") is not None
                and m2_common.size_class(r["nnz0"]) == k
            ]
            if first:
                print(
                    "      %-11s first build after the warm-up less a later build: median "
                    "%+.6f s, largest %+.6f s"
                    % (label, statistics.median(first), max(first))
                )
        planned = [r for r in rows if r.get("device_bytes_planned")]
        if planned:
            largest = max(planned, key=lambda r: r["nnz0"])
            under = sum(
                1
                for r in planned
                if (r.get("device_bytes_peak") or 0)
                > r["device_bytes_planned"]
            )
            print(
                "      device bytes of the largest instance (%s): planned %d, measured peak %s; "
                "runs with a peak above the plan: %d"
                % (
                    largest["instance"],
                    largest["device_bytes_planned"],
                    largest.get("device_bytes_peak"),
                    under,
                )
            )


def mode_crossover(args):
    """Clause 3: the warm crossover by size class."""
    series = load_series(args.directory)
    found = problems(series, sides=("B", "D"))
    print_problems(found)
    code = 1 if found else 0
    wrong, fallbacks = builder_problems(series, None)
    if wrong or fallbacks:
        code = 1
        print(
            "REFUSED: %d runs with a state build that is not the side's, %d fallbacks"
            % (len(wrong), fallbacks)
        )
        for line in wrong[:5]:
            print("  %s" % line)
    covered = set()
    for set_name in series.sets():
        if not {"B", "D"} <= set(series.sides(set_name)):
            continue
        for metric, title in (
            ("state", "state"),
            ("whole_release", "whole-call with the release"),
        ):
            print_class_table(series, set_name, ("B", "D"), "B", metric, title)
        for label, chosen, _ in class_sums(
            series, set_name, ("B", "D"), "state"
        ):
            if chosen:
                covered.add(label)
                faster = sum(
                    1
                    for n in chosen
                    if series.best(set_name, "D", n, "state")
                    < series.best(set_name, "B", n, "state")
                )
                print(
                    "  %-11s the device is faster on %d of %d instances"
                    % (label, faster, len(chosen))
                )
        print_overheads(series, set_name, "D")
        print_device_extras(series, set_name, ("B", "D"))

    instances = pooled(series, "B", "D")
    if not instances:
        print("no instance with sides B and D")
        return 1
    threshold, at, host_sum, candidates = crossover(instances)
    even, even_at, _, _ = crossover(instances, per_instance=False)
    print(
        "\nthe crossover, with the state landed in host memory (AS-307; %d instances, one in two "
        "sets counted once; state seconds):" % len(instances)
    )
    print("  the host alone: %.4f s" % host_sum)
    print(
        "  crossover: %s"
        % (
            "none: no allowed threshold beats the host"
            if threshold is None
            else "%d nonzeros, %.4f s" % (threshold, at)
        )
    )
    print(
        "  break-even (smallest summed time without the condition per instance): %s"
        % ("none" if even is None else "%d nonzeros, %.4f s" % (even, even_at))
    )
    gain = first_gain(instances)
    print(
        "  the smallest size from which the device is faster in the sum of everything at or "
        "above it: %s" % ("none" if gain is None else "%d nonzeros" % gain)
    )
    low = even if even is not None else 0
    high = threshold if threshold is not None else float("inf")
    keepers = [
        r for r in instances if low <= r[1] < high and slower(r[3], r[2])
    ]
    if keepers:
        print("  instances that keep the threshold above the break-even:")
        for name, nnz, host, device in keepers:
            print(
                "    %-28s %10d nnz: host %.4f s, device %.4f s (%.3f)"
                % (name, nnz, host, device, device / host)
            )
    if args.candidates is not None:
        shown = [c for c in candidates if c[0] >= args.candidates]
    else:
        at = [k for k, c in enumerate(candidates) if c[0] in (threshold, even)]
        middle = max(at) if at else 0
        shown = candidates[max(0, middle - 12) : middle + 8]
    print(
        "  candidates around the crossover and the break-even, by size (--candidates 0: all): "
        "size, summed seconds, allowed or the instance that forbids it"
    )
    for size, total, allowed, blocker in shown:
        print(
            "    %10d %10.4f %s"
            % (size, total, "allowed" if allowed else "no: %s" % blocker)
        )

    for metric, text in (
        ("device", "upload plus device seconds"),
        ("device_all", "upload, device, allocation and freeing seconds"),
    ):
        without = pooled(series, "B", "D", device_metric=metric)
        t, at, _, _ = crossover(without)
        print(
            "the crossover without download and landing (%s against the host's state seconds; "
            "the figure that carries over to M6): %s"
            % (text, "none" if t is None else "%d nonzeros, %.4f s" % (t, at))
        )
    default = threshold_with_margin(instances, threshold)
    print(
        "the default of state_build_min_nnz by the rule with the margin (open decision 9.28 (b): "
        "the smallest size S at or above the crossover with the device at least %d%% faster in "
        "the sum from S to 2 S): %s"
        % (round(100 * MARGIN), "none" if default is None else default)
    )
    if threshold is not None:
        print(
            "instances between half and twice the crossover (rows and columns per nonzero):"
        )
        near = {}
        for set_name in series.sets():
            for name in series.instances(set_name):
                nnz = series.nnz[(set_name, name)]
                rows = series.rows(set_name, "D", name)
                host = series.best(set_name, "B", name, "state")
                if (
                    name in near
                    or not rows
                    or host is None
                    or not threshold / 2 <= nnz <= 2 * threshold
                ):
                    continue
                row = min(rows, key=lambda r: metric_of(r, "state"))
                near[name] = (nnz, host, row)
        for name, (nnz, host, row) in sorted(
            near.items(), key=lambda item: (item[1][0], item[0])
        ):
            parts = " ".join(
                "%s %.4f" % (p[len("state_") :], metric_of(row, p))
                for p in m2_common.STATE_PARTS
            )
            print(
                "  %-28s %9d nnz, %.3f rows, %.3f cols per nnz: host %.4f, device %.4f (%s)%s"
                % (
                    name,
                    nnz,
                    row["rows0"] / max(nnz, 1),
                    row["cols0"] / max(nnz, 1),
                    host,
                    metric_of(row, "state"),
                    parts,
                    "; device by group: %s" % row["groups"]
                    if row.get("groups")
                    else "",
                )
            )
        print(
            "  (the device seconds by group are printed where the report holds keys "
            "state_device_<group>; the host's seconds by group are in no report)"
        )
    lacking = [c for c in m2_common.CLASS_NAMES if c not in covered]
    if lacking:
        code = 1
        print("the table lacks the size classes: %s" % ", ".join(lacking))
    elif code == 0:
        print(
            "clause 3 holds: the table exists for all six size classes from one series on one machine"
        )
    return code


def parse_readings(text):
    """Return the readings of clause 4 that are the condition, as (metric, host, passes)."""
    every = [
        (m, h, pass_label(p))
        for m in METRICS
        for h in ("A", "B")
        for p in PASS_SETS
    ]
    if not text:
        return every
    chosen = []
    for word in text.split(","):
        reading = tuple(word.split(":"))
        if reading not in every:
            sys.exit(
                "no reading %s (one of %s)"
                % (word, ", ".join(":".join(r) for r in every))
            )
        chosen.append(reading)
    return chosen


def min_nnz_of(series, given):
    """Return the threshold of the default switch: what the runs of side C report."""
    reported = {
        r["state_build_min_nnz"]
        for (_, side, _), by_pass in series.runs.items()
        if side == "C"
        for r in by_pass.values()
        if r.get("state_build_min_nnz") is not None
    }
    if given is not None:
        if reported and reported != {given}:
            sys.exit(
                "--min-nnz %d, but the runs of side C report %s"
                % (given, sorted(reported))
            )
        return given
    if len(reported) != 1:
        sys.exit(
            "the runs of side C report %s as state_build_min_nnz: give --min-nnz"
            % (sorted(reported) or "nothing")
        )
    return reported.pop()


def mode_default(args):
    """Clauses 4 and 5 on series 2b."""
    series = load_series(args.directory)
    readings = parse_readings(args.readings)
    found = problems(series, sides=("A", "B", "C"))
    print_problems(found)
    refused = bool(found)
    min_nnz = min_nnz_of(series, args.min_nnz)
    print("the default switch: the device from %d input nonzeros" % min_nnz)
    wrong, fallbacks = builder_problems(series, min_nnz)
    print("calls that fell back to the host: %d (has to be 0)" % fallbacks)
    if wrong:
        print(
            "REFUSED: runs with a state build that is not the side's: %d"
            % len(wrong)
        )
        for line in wrong[:5]:
            print("  %s" % line)
    refused = refused or bool(wrong) or fallbacks > 0
    unreleased = release_problems(series)
    print_problems(unreleased)
    refused = refused or bool(unreleased)

    for set_name in series.sets():
        sides = [
            s for s in ("A", "B", "C", "D") if s in series.sides(set_name)
        ]
        for metric, title in (("whole", "whole-call"), ("state", "state")):
            print_class_table(series, set_name, sides, "A", metric, title)
        if "C" in sides:
            print_overheads(series, set_name, "C")
        print_device_extras(series, set_name, [s for s in sides if s != "A"])

    cells = failing_cells(series)

    def is_condition(c):
        return (c["metric"], c["host"], c["passes"]) in readings

    print(
        "\nclause 4, per instance: t(C) at most the larger of 1.05 t(host) and t(host) + 2 ms"
    )
    for metric in METRICS:
        for host in ("A", "B"):
            for passes in PASS_SETS:
                reading = (metric, host, pass_label(passes))
                count = sum(
                    1
                    for c in cells
                    if (c["metric"], c["host"], c["passes"]) == reading
                )
                print(
                    "  %-5s seconds against %s on passes %s: %s%s"
                    % (
                        metric,
                        host,
                        reading[2],
                        "holds" if count == 0 else "%d failing cells" % count,
                        ""
                        if reading in readings
                        else " (no condition: --readings)",
                    )
                )
    for c in cells:
        print(
            "  FAILS %-9s %-28s %9d nnz %-5s against %s passes %s: %.6f s against %.6f s (%.3f)"
            % (
                c["set"],
                c["instance"],
                c["nnz"],
                c["metric"],
                c["host"],
                c["passes"],
                c["side_seconds"],
                c["host_seconds"],
                c["ratio"],
            )
        )

    below = [c for c in cells if c["host"] == "B" and c["nnz"] < min_nnz]
    print(
        "the noise floor of this series: %d cells fail against B below the threshold, where C "
        "and B run the same code (they are cells of the clause like any other)"
        % len(below)
    )
    for side in ("A", "B", "C", "D"):
        counts = []
        for first, second in (
            ((1, 3), (2, 4)),
            ((2, 4), (1, 3)),
            ((1, 2), (3, 4)),
            ((3, 4), (1, 2)),
        ):
            counts.append(len(self_cells(series, side, first, second)))
        print(
            "  side %s against itself: passes (1, 3) against (2, 4) %d cells, the reverse %d; "
            "(1, 2) against (3, 4) %d, the reverse %d"
            % ((side,) + tuple(counts))
        )

    written = [c for c in cells if is_condition(c)]
    remaining = None
    trial = False
    if args.confirm:
        confirmation = load_series(args.confirm, "confirm")
        plan, plan_path = None, Path(args.confirm) / "confirm_plan.json"
        if plan_path.is_file():
            with open(plan_path) as f:
                plan = json.load(f)
        unfit = confirmation_problems(
            series, confirmation, cells, args.runs, plan
        )
        print_problems(unfit)
        refused = refused or bool(unfit)
        if args.runs != CONFIRM_RUNS:
            print(
                "TRIAL: --runs %d: the confirmation of the gate has %d runs per side, fixed "
                "before the series (M2 spec, section 6.5); the verdict with the confirmation "
                "below is no verdict of the gate" % (args.runs, CONFIRM_RUNS)
            )
            trial = True
        remaining = []
        print(
            "the confirmation: every failing cell once more, on the smallest of all runs of each "
            "side (the passes of the cell and %d further runs)" % args.runs
        )
        for c in cells:
            cleared, a, b, note = confirm_cell(
                c, series, confirmation, args.runs
            )
            where = "%-9s %-28s %-5s against %s passes %s" % (
                c["set"],
                c["instance"],
                c["metric"],
                c["host"],
                c["passes"],
            )
            if cleared:
                print(
                    "  CLEARED %s: %.6f s against %.6f s (%.3f)"
                    % (where, a, b, a / b)
                )
            else:
                figures = note or "%.6f s against %.6f s (%.3f)" % (
                    a,
                    b,
                    a / b,
                )
                print("  STILL FAILS %s: %s" % (where, figures))
                if is_condition(c):
                    remaining.append(c)

    rows, sums_hold = sum_clause(series, min_nnz)
    print(
        "\nclause 5, the state build in the sum from %d nonzeros up (passes 1 to 4):"
        % min_nnz
    )
    for label, n, state, whole, holds, whole_holds in rows:
        print(
            "  %s, %d instances: state seconds C %.4f, B %.4f, A %.4f: %s"
            % (
                label,
                n,
                state["C"],
                state["B"],
                state["A"],
                "holds" if holds else "FAILS",
            )
        )
        for host, mine, theirs, released in whole:
            print(
                "      whole call %s: C %.4f against %s %.4f: %s"
                % (
                    "with the release of the state"
                    if released
                    else "(side %s reports no release)" % host,
                    mine,
                    host,
                    theirs,
                    "faster" if mine < theirs else "NOT FASTER: not shipped",
                )
            )

    print(
        "\nverdict of clause 4 as written: %s"
        % ("holds" if not written else "FAILS, %d cells" % len(written))
    )
    if remaining is None:
        print(
            "verdict of clause 4 with the confirmation: no confirmation given (--confirm)"
        )
    else:
        print(
            "verdict of clause 4 with the confirmation: %s"
            % (
                "holds"
                if not remaining
                else "FAILS, %d cells" % len(remaining)
            )
        )
    print("verdict of clause 5: %s" % ("holds" if sums_hold else "FAILS"))
    chosen = written if args.verdict == "written" else remaining
    if args.verdict == "confirmed" and remaining is None:
        print(
            "the verdict with the confirmation was asked and no confirmation was given"
        )
        chosen = written
    if args.verdict == "confirmed" and trial:
        refused = True
    ok = not refused and not chosen and sums_hold
    print(
        "the gate of the time clauses (%s): %s"
        % (args.verdict, "holds" if ok else "DOES NOT HOLD")
    )
    return 0 if ok else 1


def mode_extra(args):
    """The extra pass: no condition."""
    series = load_series(args.directory)
    print_problems(problems(series, passes=1, required=()))
    for set_name in series.sets():
        sides = [
            s
            for s in ("B", "D", "DM", "BH", "DH", "D0")
            if s in series.sides(set_name)
        ]
        if "B" not in sides:
            continue
        for metric, title in (
            ("state", "state"),
            ("whole_release", "whole-call with the release"),
        ):
            print_class_table(series, set_name, sides, "B", metric, title)
        for side in sides[1:]:
            print_overheads(series, set_name, side)
        print_device_extras(series, set_name, sides)
    return 0


def self_runs(files, side, sets=None, join=""):
    """Return {(set, instance): [(whole seconds, state seconds)] in the order of the files}.

    join: a suffix of set names that is dropped, so that the runs of a second series of the
    same instances on the same builds are further runs of the set (bench240m of the run m0b).
    """
    runs = {}
    for path in files:
        rows = m2_common.read_runs(path)
        for row in sorted(rows, key=lambda r: r.get("pass") or 0):
            if (
                row.get("side") != side
                or row.get("seconds") is None
                or row.get("error")
            ):
                continue
            name = row.get("set") or Path(path).name
            if join and name.endswith(join):
                name = name[: -len(join)]
            if sets and name not in sets:
                continue
            runs.setdefault((name, row["instance"]), []).append(
                (row["seconds"], row.get("s_state") or 0.0)
            )
    return runs


def self_evaluation(runs, per_side, more, turn):
    """One evaluation of the per-instance clause of an engine against itself.

    The runs of every instance, turned by `turn`, are dealt alternately to the side and to the
    host. per_side: the numbers of runs of each on which the clause is evaluated (3 and 4:
    passes 1 to 3 and all four passes of the gate), the first so many of each; then the
    confirmation: every failing cell once more on the first max(per_side) + more runs of each.
    Returns the cells that fail the clause and those that still fail, as
    (set, instance, seconds, runs per side, side seconds, host seconds).
    """
    failing, staying = [], []
    most = max(per_side) + more
    for (set_name, name), values in sorted(runs.items()):
        if len(values) < 2 * most:
            continue
        turned = values[turn % len(values) :] + values[: turn % len(values)]
        side, host = turned[0::2], turned[1::2]
        for k, metric in enumerate(METRICS):
            for count in per_side:
                a = min(v[k] for v in side[:count])
                b = min(v[k] for v in host[:count])
                if not slower(a, b):
                    continue
                failing.append((set_name, name, metric, count, a, b))
                a = min(v[k] for v in side[:most])
                b = min(v[k] for v in host[:most])
                if more and slower(a, b):
                    staying.append((set_name, name, metric, count, a, b))
    return failing, staying


def mode_self(args):
    """One engine against itself on stored runs: how often noise alone fails clause 4."""
    sets = set(args.sets.split(",")) if args.sets else None
    per_side = [int(x) for x in args.per_side.split(",")]
    most = max(per_side) + args.more
    form = " and ".join("the smallest of %d" % c for c in per_side)
    total_failed = total_stayed = total_turns = 0
    for side in args.side.split(","):
        runs = self_runs(args.files, side, sets, args.join)
        counts = sorted({len(v) for v in runs.values()})
        usable = sum(1 for v in runs.values() if len(v) >= 2 * most)
        print(
            "side %s: %d instances with %s runs each; %d have the %d runs of an evaluation "
            "(%s per side for the clause, %d more per side for the confirmation)"
            % (
                side,
                len(runs),
                "/".join(str(c) for c in counts),
                usable,
                2 * most,
                form,
                args.more,
            )
        )
        if not usable:
            continue
        turns = max(counts)
        failed = stayed = cells = left = state = 0
        ratios, names = [], set()
        for turn in range(turns):
            failing, staying = self_evaluation(runs, per_side, args.more, turn)
            failed += bool(failing)
            stayed += bool(staying)
            cells += len(failing)
            left += len(staying)
            state += sum(1 for c in failing if c[2] == "state")
            ratios += [c[4] / c[5] for c in failing]
            names |= {c[1] for c in failing}
            if args.verbose:
                for s, n, metric, count, a, b in failing:
                    print(
                        "    turn %d: %-9s %-28s %-5s smallest of %d: %.6f s against %.6f s (%.3f)"
                        % (turn, s, n, metric, count, a, b, a / b)
                    )
        total = turns * usable * len(METRICS) * len(per_side)
        print(
            "  the clause as written (%s of each side): %d of %d evaluations fail on at least "
            "one instance; %d of %d cells; ratios %s; %d of the cells are state seconds"
            % (form, failed, turns, cells, total, spread(ratios), state)
        )
        if args.more:
            print(
                "  after the confirmation (%d more runs per side, every failing cell once on all "
                "%d runs of each side): %d of %d evaluations still fail; %d cells"
                % (args.more, most, stayed, turns, left)
            )
        print(
            "  instances with a failing cell: %s"
            % (", ".join(sorted(names)) or "-")
        )
        total_failed += failed
        total_stayed += stayed
        total_turns += turns
    print(
        "all sides: %d of %d evaluations fail as written%s (the evaluations of a side share "
        "runs: they are not independent trials)"
        % (
            total_failed,
            total_turns,
            ", %d after the confirmation" % total_stayed if args.more else "",
        )
    )
    return 0


def main():
    """Parse the command line and run the mode."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("off", "crossover", "default", "extra"):
        p = sub.add_parser(name)
        p.add_argument("directory")
        if name == "crossover":
            p.add_argument(
                "--candidates",
                type=int,
                help="print every candidate from this size up",
            )
        if name == "default":
            p.add_argument(
                "--confirm", help="the directory of m2_time.py confirm"
            )
            p.add_argument(
                "--runs",
                type=int,
                default=CONFIRM_RUNS,
                help="confirmation runs per side (another number is a trial)",
            )
            p.add_argument(
                "--verdict",
                choices=["written", "confirmed"],
                default="written",
            )
            p.add_argument(
                "--min-nnz",
                type=int,
                help="the threshold of the default switch",
            )
            p.add_argument(
                "--readings",
                help="the readings of clause 4 that are the condition",
            )
    p = sub.add_parser("self")
    p.add_argument("files", nargs="+")
    p.add_argument(
        "--side", required=True, help="one side, or several with commas"
    )
    p.add_argument("--sets", help="only these sets")
    p.add_argument(
        "--join", default="", help="a suffix of set names that is dropped"
    )
    p.add_argument(
        "--per-side",
        default="3",
        help="runs per side for the clause, or several: 3,4",
    )
    p.add_argument("--more", type=int, default=2)
    p.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    modes = {
        "off": mode_off,
        "crossover": mode_crossover,
        "default": mode_default,
        "extra": mode_extra,
        "self": mode_self,
    }
    return modes[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
