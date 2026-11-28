# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Do the node seeds fail on the engine of the project branch as they failed on the node?

Usage: node_lines.py <seeds.txt of seeds.sh> <campaign dir>...

A FAIL line of the engine of the project branch (its own oracle, the one before
the allowances) that equals the stored FAIL line of the node campaign shows
that the merged fuzz tool draws the model and the options that the node's run
had. Prints one line per stored FAIL line and build.
"""

import glob
import sys


def main():
    """Compare the FAIL lines of the base engine with the stored ones."""
    mine = {}
    for line in open(sys.argv[1]):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4 or not parts[1].startswith("base"):
            continue
        fields = parts[0].split()
        key = (fields[2], fields[3], parts[1].split()[1])
        mine.setdefault(key, set()).add(parts[3])
    same = other = passed = 0
    for directory in sys.argv[2:]:
        for path in sorted(glob.glob(directory + "/*.failures.txt")):
            for stored in open(path):
                if not stored.startswith("FAIL"):
                    continue
                words = stored.split()
                profile, seed = words[2], words[4]
                for build in ("release", "assert"):
                    got = mine.get((profile, seed, build), set())
                    cut = stored.strip()[:260]
                    if cut in got:
                        same += 1
                        verdict = "the node's line"
                    elif got == {""}:
                        passed += 1
                        verdict = "PASSES (the node's line: %s)" % cut[:110]
                    else:
                        other += 1
                        verdict = "ANOTHER LINE: %s" % sorted(got)
                    print(profile, seed, build + ":", verdict)
    print(
        "base engine: %d runs print the node's FAIL line, %d pass, %d print another line"
        % (same, passed, other)
    )


main()
