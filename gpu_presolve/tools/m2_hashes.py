# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clause 2 of the gate of M2 of the GPU plan: every hash of the base engine, device forced.

    m2_hashes.py <reference run> <run> [<run> ...] [--expect auto|device|host|any]
                 [--hash-only] [--reps 3]

A run is a directory that tools/run_engine.py wrote with --tool-arg=--phase-hashes: its
summary.json and one record <instance>.rep<k>.run.json per repetition. The reference is the
run of the base engine with the flag (build m2_baseh: tools/m2_base_flags.patch); the other
runs are the M2 host build and the device tool with the device forced, on a memory path (M2
spec, section 6.3).

Per run and instance, every repetition is compared with the reference in three hashes: "hash"
(the reduced model), "phase_hashes" (the state with the record stack after every phase; empty
for an instance that is infeasible at the start step) and "build_hash" (the state as built,
before the start step). A build hash of 0 is the value of a tool that did not compute it (M2
spec, section 3.7) and counts as no build hash, in the reference and in a run.

Who built the state is read from "state_build"."built_by": a run whose tool arguments force
the device (--state-build device) must report "device" with no fallback in every repetition,
because a forced run that fell back to the host would pass the hash comparison without
testing anything. A run that forces the host, and a run that forces nothing (the M2 host
build), must report "host" or no builder, and no fallback: a device tool with the default
switch is no run of this clause. --expect overrides what the tool arguments say. A run that
forces the device and names a memory path (--memory-path pinned|managed) must report that
path in "state_build"."memory_path" in every repetition, so that a run on the other path
does not count for "both memory paths". And a run that forces the device needs --reps
repetitions (default 3: "three runs"; the runs that section 6.3 asks once take --reps 1).

Prints per run: instances, repetitions, reports whose "hash" differs, whose "phase_hashes"
differ, whose "build_hash" differs, reports not built by whom the run forces or on another
memory path, and repetitions without a report. Exit code 1 on any of them, when a forced
device run has fewer repetitions than --reps, when the repetitions of the reference differ
among themselves, or when the reference holds no phase hashes (unless --hash-only).
A record of another tool binary than the summary names (left by an earlier run in the same
directory) counts as no report. The last line says that clause 2 holds only when one of the
runs forces the device; runs of host builds alone show equal hashes and not the clause.
"""

import argparse
import json
import sys
from pathlib import Path

KINDS = ("hash", "phase_hashes", "build_hash")


def load(directory):
    """Return the summary of a run and {instance: [report or None per repetition]}."""
    directory = Path(directory)
    path = directory / "summary.json"
    if not path.is_file():
        sys.exit("%s: no summary.json (the run did not end)" % directory)
    with open(path) as f:
        summary = json.load(f)
    checksum = (summary.get("identity") or {}).get("tool_checksum")
    reports = {}
    for row in summary["instances"]:
        name = row["name"]
        reports[name] = []
        for rep in range(summary["reps"]):
            record_path = directory / ("%s.rep%d.run.json" % (name, rep))
            report = None
            if record_path.is_file():
                with open(record_path) as f:
                    record = json.load(f)
                if (record.get("identity") or {}).get(
                    "tool_checksum"
                ) == checksum:
                    report = record.get("report")
            if report is not None and no_hash(report.get("build_hash")):
                report = dict(report)
                report.pop("build_hash", None)
            reports[name].append(report)
    return summary, reports


def no_hash(value):
    """True for the build hash of a tool that did not compute it: 0, in any spelling."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip("0") in ("", "x")
    return value == 0


def option_of(tool_args, name):
    """Return the value of an option of the tool arguments (the last one), or None."""
    value = None
    for k, word in enumerate(tool_args):
        if word == name and k + 1 < len(tool_args):
            value = tool_args[k + 1]
        elif word.startswith(name + "="):
            value = word.split("=", 1)[1]
    return value


def forced(tool_args):
    """Return who the tool arguments force to build the state: "device", "host" or None."""
    who = option_of(tool_args, "--state-build")
    return who if who in ("device", "host") else None


def main():
    """Compare the runs with the reference; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reference")
    parser.add_argument("runs", nargs="+")
    parser.add_argument(
        "--expect", choices=["auto", "device", "host", "any"], default="auto"
    )
    parser.add_argument(
        "--hash-only", action="store_true", help="the reduced-model hash only"
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=3,
        help="repetitions that a run with the device forced must have",
    )
    args = parser.parse_args()
    kinds = KINDS[:1] if args.hash_only else KINDS
    code = 0

    base_summary, base = load(args.reference)
    reference, unequal, missing = {}, [], []
    for name, reports in base.items():
        good = [r for r in reports if r is not None]
        if not good:
            missing.append(name)
            continue
        if any(
            r.get(kind) != good[0].get(kind) for r in good for kind in kinds
        ):
            unequal.append(name)
        reference[name] = good[0]
    without = [
        n for n, r in reference.items() if any(kind not in r for kind in kinds)
    ]
    print(
        "reference %s: %d instances, %d repetitions; %d without a report, %d whose repetitions "
        "differ, %d without %s; %d with an empty sequence of phase hashes"
        % (
            args.reference,
            len(base),
            base_summary["reps"],
            len(missing),
            len(unequal),
            len(without),
            " or ".join(kinds),
            sum(1 for r in reference.values() if r.get("phase_hashes") == []),
        )
    )
    for label, names in (
        ("no report", missing),
        ("repetitions differ", unequal),
        ("no hashes", without),
    ):
        if names:
            code = 1
            print("  %s: %s" % (label, ", ".join(sorted(names)[:8])))
    if without and not args.hash_only:
        print(
            "  the reference holds no phase hashes: run the base engine with the flag "
            "(build m2_baseh, --tool-arg=--phase-hashes)"
        )

    device_runs = 0
    for run in args.runs:
        summary, reports = load(run)
        tool_args = summary.get("tool_args") or []
        expect = forced(tool_args) if args.expect == "auto" else args.expect
        # A run that forces nothing is the run of a host build: a device tool with the
        # default switch, or one that fell back, is no run of this clause.
        hosts = (None, "host") if expect is None else (expect,)
        path = option_of(tool_args, "--memory-path")
        if expect != "device" or path not in ("pinned", "managed"):
            path = None
        device_runs += expect == "device"
        differ = {kind: [] for kind in kinds}
        builder, paths, absent, reps = [], [], [], 0
        for name in sorted(set(reference) | set(reports)):
            if name not in reports or name not in reference:
                absent.append("%s (in one run only)" % name)
                continue
            for rep, report in enumerate(reports[name]):
                if report is None:
                    absent.append("%s rep %d" % (name, rep))
                    continue
                reps += 1
                for kind in kinds:
                    if kind not in report or report[kind] != reference[
                        name
                    ].get(kind):
                        differ[kind].append("%s rep %d" % (name, rep))
                build = report.get("state_build") or {}
                if expect != "any" and (
                    build.get("built_by") not in hosts
                    or build.get("fallback", "none") != "none"
                ):
                    builder.append(
                        "%s rep %d (%s, fallback %s)"
                        % (
                            name,
                            rep,
                            build.get("built_by"),
                            build.get("fallback"),
                        )
                    )
                if path is not None and build.get("memory_path") != path:
                    paths.append(
                        "%s rep %d (%s)"
                        % (name, rep, build.get("memory_path"))
                    )
        print(
            "%s: %d instances, %d repetitions, %s, %d reports not built by %s, %d on another "
            "memory path than %s, %d repetitions without a report"
            % (
                run,
                len(reports),
                reps,
                ", ".join(
                    '%d reports whose "%s" differs' % (len(differ[k]), k)
                    for k in kinds
                ),
                len(builder),
                {
                    None: "the host (the run forces nothing)",
                    "any": "anyone (--expect any)",
                }.get(expect, "the %s" % expect),
                len(paths),
                path or "asked (none is asked)",
                len(absent),
            )
        )
        for label, names in [(k, differ[k]) for k in kinds] + [
            ("builder", builder),
            ("memory path", paths),
            ("absent", absent),
        ]:
            if names:
                code = 1
                print(
                    "  %s: %s%s"
                    % (
                        label,
                        ", ".join(names[:8]),
                        " ..." if len(names) > 8 else "",
                    )
                )
        if reps == 0:
            code = 1
        if expect == "device" and summary["reps"] < args.reps:
            code = 1
            print(
                "  %d repetitions, the clause asks %d of a run with the device forced (--reps)"
                % (summary["reps"], args.reps)
            )
    if code:
        print("clause 2 on these runs: DOES NOT HOLD")
    elif device_runs:
        print(
            "clause 2 on these runs: holds (%d runs with the device forced)"
            % device_runs
        )
    else:
        print(
            "the hashes of these runs are those of the reference; no run of these forces the "
            "device, so they do not show clause 2"
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
