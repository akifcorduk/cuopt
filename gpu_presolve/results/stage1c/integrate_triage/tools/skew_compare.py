# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Set the failures of the skew runs on the integrated engine against the attack's.

Usage: skew_compare.py <campaign dir of the integration> <scratch dir of the attack>

Both ran 15 profiles x 700,000 seeds from 20000000000 in the release build
(10,500,000 models per run) and listed every oracle failure (GPRS_FUZZ_LIST).
The attack's runs: its engine 6cfddea0e (the skew limit of the merge and of the
subtraction) at 64 units and without a limit, and its wrong engine
ps_subtracts_skewed at 64 units, which has the limit of the merge only, as the
integrated engine does. The integrated engine also has the switches of the
singleton-column rules and simple probing, and three seeds in eight change a
setting of simple probing, so the two sides are not one engine.
Prints, per option and pair of runs, the failures of each side, those in both,
and those of one side only.
"""

import glob
import sys


def listed(pattern):
    """Return the set of (profile, seed) of the LIST lines of the files."""
    out = set()
    for path in glob.glob(pattern):
        for line in open(path, errors="replace"):
            if line.startswith("LIST "):
                words = line.split()
                out.add((words[1], words[2]))
    return out


def models(pattern):
    """Return the sum of the models of the files."""
    total = 0
    for path in glob.glob(pattern):
        for line in open(path, errors="replace"):
            if line.startswith("models "):
                total += int(line.split()[1])
    return total


def main():
    """Print the comparison."""
    mine, theirs = sys.argv[1], sys.argv[2]
    pairs = [
        (
            "limit at 64: integrated engine | attack's ps_subtracts_skewed",
            "%s/{knob}.64/part.*.txt" % mine,
            "%s/part5/mutants/ps_subtracts_skewed/{knob}.txt" % theirs,
        ),
        (
            "limit at 64: integrated engine | attack's engine 6cfddea0e",
            "%s/{knob}.64/part.*.txt" % mine,
            "%s/part5/camp/release.{knob}.64/part.*.txt" % theirs,
        ),
        (
            "no limit:    integrated engine | attack's engine 6cfddea0e",
            "%s/{knob}.inf/part.*.txt" % mine,
            "%s/part5/camp/release.{knob}.inf/part.*.txt" % theirs,
        ),
    ]
    for knob in ("skew", "skew-singletons", "skew-kept"):
        for title, a, b in pairs:
            pa, pb = a.format(knob=knob), b.format(knob=knob)
            sa, sb = listed(pa), listed(pb)
            if not glob.glob(pa) or not glob.glob(pb):
                print("--%s, %s: a run is missing" % (knob, title))
                continue
            print(
                "--%s, %s: models %d | %d, failures %d | %d, in both %d, "
                "only the integrated engine %d, only the attack's %d"
                % (
                    knob,
                    title,
                    models(pa),
                    models(pb),
                    len(sa),
                    len(sb),
                    len(sa & sb),
                    len(sa - sb),
                    len(sb - sa),
                )
            )


main()
