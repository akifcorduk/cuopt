# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""check_reasons.py <unit_tests.tsv> <output of gprs_tests numeric_>
Every pending test of the table fails in the C++ run for what the Python judge says fails.
"""

import re
import sys

table = {}
for line in open(sys.argv[1]).read().splitlines()[1:]:
    w = line.split("\t")
    table[w[0]] = w
reports, current = {}, None
status = {}
for line in open(sys.argv[2]).read().splitlines():
    m = re.match(r"(pending|pass|FAIL) (\S+)", line)
    if m:
        current = m.group(2)
        status[current] = m.group(1)
        reports[current] = []
    elif line.startswith("    ") and current:
        reports[current].append(line.strip())
bad = 0
for name, w in table.items():
    py_fails = [] if w[8] == "passes" else w[8].split("; ")
    want = "pending" if w[1] != "-" else "pass"
    if status.get(name) != want:
        print("STATUS", name, status.get(name), want)
        bad += 1
        continue
    if want == "pass":
        continue
    cpp = reports[name]
    kinds_py = set()
    for f in py_fails:
        if (
            f.startswith("reduced model")
            and "exact" in f
            or "stated optimum" in f
            or f.startswith("the postsolved optimal point")
        ):
            kinds_py.add("optimum")
        elif f.startswith("a postsolved point"):
            kinds_py.add("points")
        elif (
            f.startswith("status infeasible")
            or f.startswith("status ")
            or "reduced model is infeasible" in f
        ):
            kinds_py.add("status")
        elif "structure" in f:
            kinds_py.add("structure")
        else:
            kinds_py.add("other:" + f)
    kinds_cpp = set()
    for f in cpp:
        text = f.split(": ", 1)[1]
        # the optimum is two reports where it is off: the reduced optimum and
        # the objective of its postsolved point
        if (
            text.startswith("reduced optimum")
            or text.startswith("the reduced model is")
            and "the optimum is" in text
            or text.startswith("the postsolved optimal point")
        ):
            kinds_cpp.add("optimum")
        elif text.startswith("a postsolved point"):
            kinds_cpp.add("points")
        elif (
            text.startswith("status")
            or "the reduced model is infeasible" in text
        ):
            kinds_cpp.add("status")
        elif "structure" in text:
            kinds_cpp.add("structure")
        else:
            kinds_cpp.add("other:" + text)
    if kinds_py != kinds_cpp:
        print("REASON", name, sorted(kinds_py), sorted(kinds_cpp), cpp)
        bad += 1
print(len(table), "tests of the table,", bad, "differences")
