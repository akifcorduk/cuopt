# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare status, sizes, reduced-model hash, fixed-point flag and rounds of two runs."""

import re
import sys


def parse(path):
    out, name = {}, None
    for line in open(path):
        if line.startswith("== "):
            name = line[3:].strip()
            out[name] = []
        elif re.match(r'  "(status|reduced|hash|fixed_point|rounds)":', line):
            out[name].append(line.strip())
    return out


a, b = parse(sys.argv[1]), parse(sys.argv[2])
diff = [n for n in a if a[n] != b.get(n)]
print(
    "%d dumps, %d fields each, %d differ"
    % (len(a), len(next(iter(a.values()))), len(diff))
)
for n in diff[:5]:
    print(n, a[n], b.get(n))
