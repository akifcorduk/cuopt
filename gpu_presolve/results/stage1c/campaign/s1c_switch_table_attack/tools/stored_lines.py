# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The seeds of the stored failure lines of a campaign, for draw_check stored.

  python3 stored_lines.py <switches|plain> <campaign directory>...

Reads every .txt file below the directories and prints one line "<seed> <names>" per distinct
line that reports a seed (FAIL, LIST, MISSED, MISSED-RELAXED, STRUCTURE-ONLY, SECOND, SIDES,
ACCEPTED), with the profile and the file behind a "#". With "switches" the campaign ran with
--switches: <names> are the drawn values that the line names, "-" for a line without any. With
"plain" it ran without: <names> is "?", and draw_check then only asks that the old and the new
code draw the same for the seed. A line that a summary cut off inside its names is passed over
(the names must end with the colon of the line).
"""

import os
import re
import sys

mode = sys.argv[1]
pattern = re.compile(
    r"^(FAIL|LIST|MISSED|MISSED-RELAXED|STRUCTURE-ONLY|SECOND|SIDES|ACCEPTED) "
    r"(?:profile )?(\S+) (?:seed )?(\d+) (?:variant )?(\d+)(?: switches ([A-Za-z0-9_.,]+))?"
    r"(?::| status )"
)
seen = {}
for top in sys.argv[2:]:
    # A file stands for itself; a directory for every .txt file below it.
    walk = (
        [(os.path.dirname(top), [], [os.path.basename(top)])]
        if os.path.isfile(top)
        else sorted(os.walk(top))
    )
    for folder, _, files in walk:
        for name in sorted(files):
            if not name.endswith(".txt"):
                continue
            path = os.path.join(folder, name)
            for line in open(path, errors="replace"):
                m = pattern.match(line)
                if not m:
                    continue
                names = "?" if mode == "plain" else (m.group(5) or "-")
                key = (int(m.group(3)), names)
                seen.setdefault(key, set()).add(
                    "%s %s %s"
                    % (m.group(1), m.group(2), os.path.relpath(path, top))
                )
for (seed, names), where in sorted(seen.items()):
    print("%d %s # %s" % (seed, names, "; ".join(sorted(where))))
