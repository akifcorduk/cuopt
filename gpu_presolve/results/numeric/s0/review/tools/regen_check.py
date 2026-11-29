# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The committed test files against what tools/numeric/unit_tests.py writes today.

regen_check.py <tools/numeric dir> <gprs_numeric> <tests dir> <scratch dir>
The script writes its three files into the scratch directory; each is compared with the
committed file as code: comments and white space left out (the committed files went through
clang-format, and the reviewer added comment lines by hand).
"""

import os
import re
import sys

tools, driver, tests, scratch = sys.argv[1:5]
sys.path.insert(0, tools)
import unit_tests as U  # noqa: E402

os.makedirs(scratch, exist_ok=True)
U.TESTS = scratch
sys.argv = ["unit_tests.py", driver, "--write"]
U.main()


def code(path):
    text = open(path).read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"\s+", "", text)


bad = 0
for name in sorted(os.listdir(scratch)):
    if not name.endswith(".cpp"):
        continue
    a, b = code(os.path.join(scratch, name)), code(os.path.join(tests, name))
    if a == b:
        print(name, "as code equal to the committed file")
    else:
        bad += 1
        k = (
            next(i for i in range(min(len(a), len(b))) if a[i] != b[i])
            if a[: min(len(a), len(b))] != b[: min(len(a), len(b))]
            else min(len(a), len(b))
        )
        print(
            name,
            "DIFFERS at",
            k,
            "| written:",
            a[max(0, k - 80) : k + 80],
            "| committed:",
            b[max(0, k - 80) : k + 80],
        )
sys.exit(1 if bad else 0)
