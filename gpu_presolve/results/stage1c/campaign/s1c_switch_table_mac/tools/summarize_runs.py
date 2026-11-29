# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Totals of gprs_fuzz outputs, one line per run, and every failure line.

Usage: summarize_runs.py <dir> [--failures FILE] [--depth N] [--values]

Every *.txt below <dir> is the output of one gprs_fuzz process, optionally
followed by a line "exit <code>". A file is a run of its own, named by its path;
the files part.<k>.txt of one directory (tools/run_campaign.sh) are one run, the
sum of its processes, named by the directory. With --depth N the files below one
directory of that depth under <dir> are one run. A file jobs.txt (the jobs of
pool.sh) is left out.

Printed per run: the processes and those that ended without the line "structure"
or with an exit code other than 0 or 1; models; oracle failures; structure
failures; second presolves and those that changed the reduced model; side results
and those with a failed point; accepted presolves, those reported infeasible and
exact points rejected; and from the line "switches" the models whose result the
drawn values changed and, with --pin, the pinned value with the models it ran on
and the results it changed.
--failures writes every line FAIL, LIST, STRUCTURE-ONLY, MISSED, MISSED-RELAXED,
SECOND, SIDES and ACCEPTED with its run in front (the model that follows a line is
left in the output of the process).
--values adds, per value of the line "switches" and over all runs, the models
that ran with it alone, those of them whose result it changed, and the models
that ran with it among several drawn values.
"""

import argparse
import re
from pathlib import Path

FAILURE = re.compile(
    r"^(FAIL|LIST|STRUCTURE-ONLY|MISSED|MISSED-RELAXED|SECOND|SIDES|ACCEPTED) "
)


def fields(line):
    """Return the name-value pairs of a totals line as a dict of floats."""
    words = line.split()
    values = {}
    for name, value in zip(words, words[1:]):
        try:
            values.setdefault(name, float(value))
        except ValueError:
            pass
    return values


def read_run(files):
    """Sum the totals of the processes of one run."""
    run = {
        "processes": 0,
        "unfinished": 0,
        "models": 0,
        "oracle": 0,
        "structure": 0,
        "second": 0,
        "second_changed": 0,
        "sides": 0,
        "sides_failed": 0,
        "sides_worst": 0.0,
        "accepted": 0,
        "infeasible": 0,
        "rejected": 0,
        "switch_models": 0,
        "differ": 0,
        "values": {},
        "probing_aliases": 0,
        "failures": [],
    }
    for path in files:
        run["processes"] += 1
        finished, code = False, None
        for line in path.read_text(errors="replace").splitlines():
            if FAILURE.match(line):
                run["failures"].append(line)
            elif line.startswith("models "):
                f = fields(line)
                run["models"] += int(f["models"])
                run["oracle"] += int(f["failures"])
            elif line.startswith("structure "):
                finished = True
                run["structure"] += int(fields(line)["failed"])
            elif line.startswith("crush "):
                f = fields(line)
                run["second"] += int(f["second"])
                run["second_changed"] += int(f["changed"])
            elif line.startswith("probing "):
                run["probing_aliases"] += int(fields(line)["aliases"])
            elif line.startswith("sides "):
                f = fields(line)
                run["sides"] += int(f["results"])
                run["sides_failed"] += int(f["failed"])
                run["sides_worst"] = max(run["sides_worst"], f["worst"])
            elif line.startswith("accepted "):
                f = fields(line)
                run["accepted"] += int(f["models"])
                run["infeasible"] += int(f["infeasible"])
                run["rejected"] += int(f["rejected"])
            elif line.startswith("switches "):
                words = line.split()
                run["switch_models"] += int(words[2])
                run["differ"] += int(words[4])
                for k in range(6, len(words) - 3, 4):
                    counts = run["values"].setdefault(words[k], [0, 0, 0])
                    for n in range(3):
                        counts[n] += int(words[k + 1 + n])
            elif line.startswith("exit "):
                code = int(line.split()[1])
        if not finished or code not in (None, 0, 1):
            run["unfinished"] += 1
    return run


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("dir")
    parser.add_argument("--failures")
    parser.add_argument("--depth", type=int, default=0)
    parser.add_argument("--values", action="store_true")
    args = parser.parse_args()
    root = Path(args.dir)
    runs = {}
    for path in sorted(root.rglob("*.txt")):
        if path.name == "jobs.txt":
            continue
        parts = path.relative_to(root).parts
        if args.depth > 0 and len(parts) > args.depth:
            name = "/".join(parts[: args.depth])
        elif path.name.startswith("part."):
            name = str(path.parent.relative_to(root))
        else:
            name = str(path.relative_to(root).with_suffix(""))
        runs.setdefault(name, []).append(path)
    total = {
        "models": 0,
        "oracle": 0,
        "structure": 0,
        "second_changed": 0,
        "sides_failed": 0,
        "infeasible": 0,
        "rejected": 0,
        "unfinished": 0,
    }
    lines = []
    values = {}
    print(
        "run | processes (unfinished) | models | oracle failures | structure failures | "
        "second presolves (changed) | side results (failed, worst) | accepted presolves "
        "(infeasible, rejected) | results changed by the drawn values | pinned value: "
        "models, results changed"
    )
    for name, files in runs.items():
        run = read_run(files)
        for key in total:
            total[key] += run[key]
        for value, counts in run["values"].items():
            sums = values.setdefault(value, [0, 0, 0])
            for n in range(3):
                sums[n] += counts[n]
        pinned = ""
        alone = [
            (v, c)
            for v, c in run["values"].items()
            if c[0] == run["switch_models"] > 0
        ]
        if len(alone) == 1:
            pinned = f"{alone[0][0]}: {alone[0][1][0]}, {alone[0][1][1]}"
        print(
            f"{name} | {run['processes']} ({run['unfinished']}) | {run['models']} | "
            f"{run['oracle']} | {run['structure']} | {run['second']} ({run['second_changed']}) | "
            f"{run['sides']} ({run['sides_failed']}, {run['sides_worst']:g}) | "
            f"{run['accepted']} ({run['infeasible']}, {run['rejected']}) | {run['differ']} | "
            f"{pinned}"
        )
        lines += [f"{name}: {line}" for line in run["failures"]]
    print(
        f"total | runs {len(runs)} | models {total['models']} | oracle failures "
        f"{total['oracle']} | structure failures {total['structure']} | second presolves "
        f"changed {total['second_changed']} | side results failed {total['sides_failed']} | "
        f"accepted reported infeasible {total['infeasible']}, rejected {total['rejected']} | "
        f"processes unfinished {total['unfinished']} | failure lines {len(lines)}"
    )
    if args.values:
        print(
            "value | models with it alone | of them with a changed result | models with it "
            "among several drawn values"
        )
        for value, sums in values.items():
            print(f"{value} | {sums[0]} | {sums[1]} | {sums[2]}")
    if args.failures:
        Path(args.failures).write_text("".join(line + "\n" for line in lines))


main()
