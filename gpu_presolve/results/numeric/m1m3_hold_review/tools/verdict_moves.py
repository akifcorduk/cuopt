#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""verdict_moves.py <output of judge.py compare>...: the moves of the verdict, counted."""

import re
import sys
from collections import Counter

for path in sys.argv[1:]:
    moves, models = Counter(), Counter()
    head = ""
    for line in open(path):
        if not line.startswith(" "):
            head = line.split(" | ")[0].strip()
        m = re.match(r"\s+verdict\s+(\S+)\s+->\s+(\S+)", line)
        if m:
            moves[m.group(1) + " -> " + m.group(2)] += 1
            if m.group(2) == "WRONG":
                models[head] += 1
    last = open(path).read().strip().splitlines()[-1]
    print(
        "%s: %s | %s | to WRONG by model: %s"
        % (
            path.split("/")[-1],
            last,
            ", ".join("%s %d" % kv for kv in sorted(moves.items())),
            ", ".join("%s %d" % kv for kv in sorted(models.items())) or "none",
        )
    )
