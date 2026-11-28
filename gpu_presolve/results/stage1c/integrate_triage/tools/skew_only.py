# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""List the skew failures that only the integrated engine has.

Usage: skew_only.py <campaign dir of the integration> <scratch dir of the attack>

Prints, per option, the LIST lines of the runs at 64 units whose seed does not
fail with the attack's wrong engine ps_subtracts_skewed (the limit of the merge
only, before the merge with the switches and simple probing), and says whether
the seed fails on the integrated engine without a limit as well.
"""

import glob
import sys


def listed(pattern):
    """Return {(profile, seed): line} of the LIST lines of the files."""
    out = {}
    for path in glob.glob(pattern):
        for line in open(path, errors="replace"):
            if line.startswith("LIST "):
                words = line.split()
                out[(words[1], words[2])] = line.strip()
    return out


def main():
    """Print the lines."""
    mine, theirs = sys.argv[1], sys.argv[2]
    for knob in ("skew", "skew-singletons", "skew-kept"):
        a = listed("%s/%s.64/part.*.txt" % (mine, knob))
        inf = listed("%s/%s.inf/part.*.txt" % (mine, knob))
        b = listed(
            "%s/part5/mutants/ps_subtracts_skewed/%s.txt" % (theirs, knob)
        )
        for key in sorted(set(a) - set(b)):
            print(
                "--%s | %s | without a limit: %s"
                % (knob, a[key][:230], "fails" if key in inf else "passes")
            )
        only_inf = sorted(set(inf) - set(a))
        only_64 = sorted(set(a) - set(inf))
        print(
            "--%s: integrated engine, fail only without a limit %d, only with "
            "the limit %d" % (knob, len(only_inf), len(only_64))
        )


main()
