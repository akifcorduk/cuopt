# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clause 2 of the gate of M2 of the GPU plan: every hash of the base engine, device forced.

    m2_hashes.py <reference run> <run> [<run> ...] [--expect auto|device|host|any]
                 [--hash-only]

A run is a directory that tools/run_engine.py wrote with --tool-arg=--phase-hashes: its
summary.json and one record <instance>.rep<k>.run.json per repetition. The reference is the
run of the base engine with the flag (build m2_baseh: tools/m2_base_flags.patch); the other
runs are the M2 host build and the device tool with the device forced, on a memory path (M2
spec, section 6.3).

Per run and instance, every repetition is compared with the reference in three hashes: "hash"
(the reduced model), "phase_hashes" (the state with the record stack after every phase; empty
for an instance that is infeasible at the start step) and "build_hash" (the state as built,
before the start step). And who built the state is read from "state_build"."built_by": a run
whose tool arguments force the device (--state-build device) must report "device" with no
fallback in every repetition, because a forced run that fell back to the host would pass the
hash comparison without testing anything; a run that forces the host must report "host".
--expect overrides what the tool arguments say.

Prints per run: instances, repetitions, reports whose "hash" differs, whose "phase_hashes"
differ, whose "build_hash" differs, reports not built by whom the run forces, and repetitions
without a report. Exit code 1 on any of them, when the repetitions of the reference differ
among themselves, or when the reference holds no phase hashes (unless --hash-only).
A record of another tool binary than the summary names (left by an earlier run in the same
directory) counts as no report.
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
            reports[name].append(report)
    return summary, reports


def forced(tool_args):
    """Return who the tool arguments force to build the state: "device", "host" or None."""
    who = None
    for k, word in enumerate(tool_args):
        if word == "--state-build" and k + 1 < len(tool_args):
            who = tool_args[k + 1]
        elif word.startswith("--state-build="):
            who = word.split("=", 1)[1]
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

    for run in args.runs:
        summary, reports = load(run)
        expect = (
            forced(summary.get("tool_args") or [])
            if args.expect == "auto"
            else args.expect
        )
        expect = None if expect == "any" else expect
        differ = {kind: [] for kind in kinds}
        builder, absent, reps = [], [], 0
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
                if expect is not None and (
                    build.get("built_by") != expect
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
        print(
            "%s: %d instances, %d repetitions, %s, %d reports not built by %s, %d repetitions "
            "without a report"
            % (
                run,
                len(reports),
                reps,
                ", ".join(
                    '%d reports whose "%s" differs' % (len(differ[k]), k)
                    for k in kinds
                ),
                len(builder),
                "the %s" % expect
                if expect
                else "a forced builder (none is forced)",
                len(absent),
            )
        )
        for label, names in [(k, differ[k]) for k in kinds] + [
            ("builder", builder),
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
    print(
        "clause 2 on these runs: %s"
        % ("holds" if code == 0 else "DOES NOT HOLD")
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
