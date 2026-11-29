# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Older wrong engines: the failing tests in the base tree against those in the S0 tree.

cmp_mut.py <mut_base dir> <mut_s0 dir> <name>...
A test of the base tree that fails there must fail in the S0 tree (not be pending, not pass).
"""

import os
import sys

base, s0 = sys.argv[1], sys.argv[2]
renamed = {
    "oracle_offset_of_the_reduced_model_is_one_double": "oracle_offset_of_the_reduced_model_is_a_pair"
}
removed = {"oracle_offset_rounding"}


def read(path):
    out = {}
    lines = open(path).read().splitlines()
    for ln in lines:
        w = ln.split()
        if not w:
            continue
        if w[0] in ("pass", "FAIL"):
            out[w[1]] = w[0]
        elif w[0] == "pending":
            out[w[1]] = "pending"
    return out, lines[-1] if lines else ""


for name in sys.argv[3:]:
    b, bt = read(os.path.join(base, "build", name, "tests.txt"))
    s, st = read(os.path.join(s0, "build", name, "tests.txt"))
    err = open(os.path.join(s0, "build", name, "tests.err")).read()
    lost = []
    for t, v in b.items():
        if v != "FAIL" or t in removed:
            continue
        t2 = renamed.get(t, t)
        if s.get(t2) != "FAIL":
            lost.append("%s (%s)" % (t, s.get(t2)))
    new_fail = sorted(
        t
        for t, v in s.items()
        if v == "FAIL" and b.get(t) != "FAIL" and t not in renamed.values()
    )
    not_numeric = [t for t in new_fail if not t.startswith("numeric_")]
    pend_pass = err.count("pending test passes")
    print(
        "%-18s base: %s | S0: %s | base failures that do not fail in S0: %s | S0 failures not in base: %d (%d of them not numeric_: %s), %d of them pending tests that pass"
        % (
            name,
            bt,
            st,
            lost or "none",
            len(new_fail),
            len(not_numeric),
            not_numeric[:3],
            pend_pass,
        )
    )
