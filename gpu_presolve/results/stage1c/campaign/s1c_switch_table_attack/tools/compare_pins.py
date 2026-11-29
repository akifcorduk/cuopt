# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A pinned value against the defaults on the same seeds: the failures that the value adds.

  python3 compare_pins.py <runs dir> [--lines <file>] [--added <file>] [--defaults <file>]
                          [--removed <file>]

<runs dir> holds one directory per option set, each with default.txt and <value>.txt (the
outputs of gprs_fuzz with GPRS_FUZZ_LIST=1, make_skew_jobs.py). Prints one line per set and
value: models, the results that the value changed, the oracle failures of the run at the
defaults and of the pinned run, those of the pinned run that the defaults do not have on the
same profile and seed ("added"), those that only the defaults have ("removed"), those that both
have with another message ("other"), and the counts of the other verdicts (structure, second,
sides, accepted) of both runs.
--lines <file>: every failure line of every run (FAIL is left out where LIST has it).
--added <file>: one line "<set> <value> <profile> <seed> <message>" per added failure.
--defaults <file>: the same for every oracle failure of the runs at the defaults, with the
value "default".
--removed <file>: the failures of the defaults that a pinned run does not have, and those that
it has with another message.
"""

import os
import re
import sys

top = sys.argv[1]
lines_file = added_file = base_file = removed_file = None
for k, arg in enumerate(sys.argv):
    if arg == "--removed":
        removed_file = open(sys.argv[k + 1], "w")
    if arg == "--lines":
        lines_file = open(sys.argv[k + 1], "w")
    if arg == "--added":
        added_file = open(sys.argv[k + 1], "w")
    if arg == "--defaults":
        base_file = open(sys.argv[k + 1], "w")

LIST = re.compile(r"^LIST (\S+) (\d+) (\d+)(?: switches \S+)?: (.*)$")


def read(path):
    run = {"list": {}, "lines": [], "done": False}
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        m = LIST.match(line)
        if m:
            run["list"][(m.group(1), int(m.group(2)))] = m.group(4)
            run["lines"].append(line)
        elif re.match(
            r"^(MISSED|MISSED-RELAXED|STRUCTURE-ONLY|SECOND|SIDES|ACCEPTED) ",
            line,
        ):
            run["lines"].append(line)
        elif line.startswith("models "):
            f = line.split()
            run["models"], run["failures"] = int(f[1]), int(f[7])
        elif line.startswith("structure "):
            f = line.split()
            run["structure"] = int(f[4])
        elif line.startswith("crush "):
            f = line.split()
            run["second"] = (int(f[12]), int(f[14]))
        elif line.startswith("switches "):
            f = line.split()
            run["differ"] = int(f[4])
        elif line.startswith("sides "):
            f = line.split()
            run["sides"] = (int(f[2]), int(f[6]), f[8])
        elif line.startswith("accepted "):
            f = line.split()
            run["accepted"] = (int(f[2]), int(f[4]), int(f[8]))
        elif line.startswith("exit "):
            run["done"] = True
    return run


def other(run):
    return (
        "structure %d second %d/%d sides %d/%d worst %s accepted %d+%d/%d"
        % (
            run.get("structure", -1),
            run["second"][1],
            run["second"][0],
            run["sides"][1],
            run["sides"][0],
            run["sides"][2],
            run["accepted"][1],
            run["accepted"][2],
            run["accepted"][0],
        )
    )


total_added = 0
for name in sorted(os.listdir(top)):
    folder = os.path.join(top, name)
    if not os.path.isfile(os.path.join(folder, "default.txt")):
        continue
    base = read(os.path.join(folder, "default.txt"))
    if not base["done"]:
        print("%s: the run at the defaults is not finished" % name)
        continue
    print(
        "%s default: models %d oracle failures %d | %s"
        % (name, base["models"], base["failures"], other(base))
    )
    if lines_file:
        for line in base["lines"]:
            lines_file.write("%s default | %s\n" % (name, line))
    if base_file:
        for (profile, seed), message in sorted(base["list"].items()):
            base_file.write(
                "%s default %s %d %s\n" % (name, profile, seed, message)
            )
    for value in sorted(
        f[:-4] for f in os.listdir(folder) if f.endswith(".txt")
    ):
        if value == "default":
            continue
        run = read(os.path.join(folder, value + ".txt"))
        if not run["done"]:
            print("%s %s: not finished" % (name, value))
            continue
        added = sorted(k for k in run["list"] if k not in base["list"])
        removed = sorted(k for k in base["list"] if k not in run["list"])
        changed = sorted(
            k
            for k in run["list"]
            if k in base["list"] and run["list"][k] != base["list"][k]
        )
        total_added += len(added)
        print(
            "%s %s: models %d changed %d oracle failures %d added %d removed %d other %d | %s"
            % (
                name,
                value,
                run["models"],
                run.get("differ", -1),
                run["failures"],
                len(added),
                len(removed),
                len(changed),
                other(run),
            )
        )
        if lines_file:
            for line in run["lines"]:
                lines_file.write("%s %s | %s\n" % (name, value, line))
        if added_file:
            for profile, seed in added:
                added_file.write(
                    "%s %s %s %d %s\n"
                    % (
                        name,
                        value,
                        profile,
                        seed,
                        run["list"][(profile, seed)],
                    )
                )
        if removed_file:
            for profile, seed in removed:
                removed_file.write(
                    "%s %s %s %d removed: %s\n"
                    % (
                        name,
                        value,
                        profile,
                        seed,
                        base["list"][(profile, seed)],
                    )
                )
            for profile, seed in changed:
                removed_file.write(
                    "%s %s %s %d other: %s | at the defaults: %s\n"
                    % (
                        name,
                        value,
                        profile,
                        seed,
                        run["list"][(profile, seed)],
                        base["list"][(profile, seed)],
                    )
                )
print("added failures in all: %d" % total_added)
