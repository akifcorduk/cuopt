#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""fuzz_m1_hold.py <fuzz dir>: the part files of the hold tip as it is against those of M1 alone
on the same seeds, with the one line that M1's tool does not print ("guards ...") taken out of
the hold tip's files.
"""

import os
import sys

root = sys.argv[1]
for name in ("skew_columns", "skew_singletons"):
    equal, guards = 0, []
    for k in range(3):
        a = (
            open(
                os.path.join(root, "m1_" + name, "part.%d.txt" % k),
                errors="replace",
            )
            .read()
            .splitlines()
        )
        b = (
            open(
                os.path.join(root, "hold_" + name, "part.%d.txt" % k),
                errors="replace",
            )
            .read()
            .splitlines()
        )
        guards += [ln for ln in b if ln.startswith("guards ")]
        b = [ln for ln in b if not ln.startswith("guards ")]
        equal += a == b
        if a != b:
            for x, y in zip(a, b):
                if x != y:
                    print("  differs: %s | %s" % (x[:150], y[:150]))
                    break
    print(
        "%s: part files equal without the line 'guards' of the hold tip: %d of 3; the lines taken out: %s"
        % (name, equal, guards)
    )
