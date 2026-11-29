# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact optimum of model files, as fractions: exact, relaxed by 1e-6, tightened by 1e-6.

Usage: exact_values.py <tools/numeric directory> <model file> ...
"""

import sys
from fractions import Fraction as F

sys.path.insert(0, sys.argv[1])
import exact as X  # noqa: E402

TOL = F(1, 10**6)


def show(r):
    """Return a solve outcome as text with the exact fraction."""
    if r[0] == "optimal":
        return "optimal %s (%.17g)" % (r[1], float(r[1]))
    return r[0]


for path in sys.argv[2:]:
    with open(path) as f:
        text = f.read()
    m = X.load_tagged(text)
    if isinstance(m, tuple):
        m = m[0]
    base = X.solve(m)
    print(path.split("/")[-1])
    print("   exact    ", show(base))
    print("   relaxed  ", show(X.solve(X.relaxed(m, TOL))))
    print("   tightened", show(X.solve(X.tightened(m, TOL))))
    if base[0] == "optimal":
        print("   point    ", [str(v) for v in base[2]])
