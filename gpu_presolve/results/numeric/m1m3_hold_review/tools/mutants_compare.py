#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""mutants_compare.py <table of vmutants.sh> <stored m1m3_hold/gates/wrong_engines.txt>

The tests that fail on each wrong engine in the run of this check against the tests that the
stored table of the hold lists for the same engine, by name.
"""

import re
import sys

mine = {}
for line in open(sys.argv[1]):
    m = re.match(r"(\w+): exit \d+ \| .* fail: (.*)", line)
    if m:
        mine[m.group(1)] = set(m.group(2).split())
stored, name = {}, None
for line in open(sys.argv[2]):
    m = re.match(r"(\w+): exit \d+ \| \d+ tests", line)
    if m:
        name = m.group(1)
        stored[name] = set()
    elif name and re.match(r"    \w+$", line.rstrip("\n")):
        stored[name].add(line.strip())
    elif not line.startswith("    "):
        name = None
same = 0
for name in mine:
    if name not in stored:
        print(
            "%s: not in the stored table (%d tests fail here)"
            % (name, len(mine[name]))
        )
        continue
    here, there = (
        sorted(mine[name] - stored[name]),
        sorted(stored[name] - mine[name]),
    )
    same += not here and not there
    print(
        "%s: %d tests fail here, %d in the stored table; only here: %s; only there: %s"
        % (
            name,
            len(mine[name]),
            len(stored[name]),
            here or "none",
            there or "none",
        )
    )
print("%d engines of both tables fail the same tests by name" % same)
