#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The judge on results whose verdict is known by hand.

Usage: judge_selftest.py            runs the cases, exit 1 when a verdict differs
       judge_selftest.py run ...    (the judge calls this) the planted driver

Small models whose exact answer is known by hand, each with planted
results: what a presolve could return (a status, a reduced model, the
point that its postsolve gives). The script is its own driver: judge.py
gets this file in the place of gprs_numeric, and the file answers in the
protocol of tools/gprs_numeric.cpp with the planted result of the case
that the environment names. No engine is run, so the verdicts say what
the judge says, whatever the engine does.

The cases: an optimum lost; the right optimum next to a postsolved point
that is not optimal (an offset that is off), which is wrong, and a
reduced optimum that is off next to the right point, which is "tol": the
witness reading judges the point, so an offset that is off by any amount
is no WRONG there and shows only as exact -> tol in a comparison of two
tables (the unit tests and the oracle of the campaign read the value); a
model wrongly infeasible;
"infeasible" for a model that is infeasible by less than the tolerance
(rules.hpp (a)) and by more; a row off by 2e-6; a row and a bound off by
the double 1e-6, which lies below 10^-6 (within the tolerance), and by
the next double above it (beyond); unbounded models; the offset as a pair.
"""

import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INF = float("inf")

# Model files (the format of README.md).
MODELS = {
    # min x, x integer in [0, 10], x >= 2.5: the optimum is 3
    "lost": "M lost 1 1\nC 0 10 1 1\nR 2.5 inf 1 0 1\n",
    # min x, x + y = 1, x and y in [0, 1]: the optimum is 0 at (0, 1)
    "pair": "M pair 2 1\nC 0 1 0 1\nC 0 1 0 0\nR 1 1 2 0 1 1 1\n",
    # x <= 1 and x >= 1.0000005: infeasible by 5e-7, a point within 1e-6
    "inf5e7": "M inf5e7 1 1\nC 0 1 0 1\nR 1.0000005 inf 1 0 1\n",
    # x <= 1 and x >= 1.000002: infeasible by 2e-6, no point within 1e-6
    "inf2e6": "M inf2e6 1 1\nC 0 1 0 1\nR 1.000002 inf 1 0 1\n",
    # min x, x integer, 2 x >= 4.000002: the optimum is 3; x = 2 leaves the
    # row 2e-6 off
    "row2e6": "M row2e6 1 1\nC 0 10 1 1\nR 4.000002 inf 1 0 2\n",
    # min x, x >= the double 1e-6, which is below 10^-6
    "on_tol": "M on_tol 1 1\nC -1 10 0 1\nR 1e-6 inf 1 0 1\n",
    # the next double, above 10^-6
    "over_tol": (
        "M over_tol 1 1\nC -1 10 0 1\nR 1.0000000000000002e-06 inf 1 0 1\n"
    ),
    "bound_tol": "M bound_tol 1 0\nC 1e-6 10 0 1\n",
    "bound_over": "M bound_over 1 0\nC 1.0000000000000002e-06 10 0 1\n",
    # min -x, x >= 0, y in [0, 1], x - y >= 0: unbounded
    "unb": "M unb 2 1\nC 0 inf 0 -1\nC 0 1 0 0\nR 0 inf 2 0 1 1 -1\n",
    # min -x, x and y integer >= 0, -0.5 <= x - y <= 0.5: unbounded
    "unbint": (
        "M unbint 2 1\nC 0 inf 1 -1\nC 0 inf 1 0\nR -0.5 0.5 2 0 1 1 -1\n"
    ),
}

# Planted results. status; for a status with a reduced model: offset (and
# its low part), cols [origin, lower, upper, integer, cost], rows, and the
# postsolve map, per column of the model [constant, {reduced column:
# factor}].
EMPTY = "reduced_to_empty"
CASES = {
    "at_4": {"status": EMPTY, "offset": 4.0, "postsolve": [[4.0, {}]]},
    "at_3": {"status": EMPTY, "offset": 3.0, "postsolve": [[3.0, {}]]},
    "value_3_point_4": {
        "status": EMPTY,
        "offset": 3.0,
        "postsolve": [[4.0, {}]],
    },
    "off_5e-10": {
        "status": EMPTY,
        "offset": 3.0000000005,
        "postsolve": [[3.0, {}]],
    },
    "off_4e-9": {
        "status": EMPTY,
        "offset": 3.000000004,
        "postsolve": [[3.0, {}]],
    },
    "pair_2_1": {
        "status": EMPTY,
        "offset": 2.0,
        "low": 1.0,
        "postsolve": [[3.0, {}]],
    },
    "pair_2_0": {
        "status": EMPTY,
        "offset": 2.0,
        "low": 0.0,
        "postsolve": [[3.0, {}]],
    },
    "infeasible": {"status": "infeasible"},
    "unbounded_or_infeasible": {"status": "unbounded_or_infeasible"},
    "at_1": {"status": EMPTY, "offset": 1.0, "postsolve": [[1.0, {}]]},
    "at_2": {"status": EMPTY, "offset": 2.0, "postsolve": [[2.0, {}]]},
    "at_0": {"status": EMPTY, "offset": 0.0, "postsolve": [[0.0, {}]]},
    "pair_right": {
        "status": EMPTY,
        "offset": 0.0,
        "postsolve": [[0.0, {}], [1.0, {}]],
    },
    "unb_cut": {
        "status": "reduced",
        "offset": 0.0,
        "cols": [[0, 0, 5, 0, -1.0]],
        "rows": [],
        "postsolve": [[0.0, {"0": 1.0}], [0.0, {}]],
    },
    "unb_kept": {
        "status": "reduced",
        "offset": 0.0,
        "cols": [[0, 0, "inf", 0, -1.0]],
        "rows": [],
        "postsolve": [[0.0, {"0": 1.0}], [0.0, {}]],
    },
    "unbint_kept": {
        "status": "reduced",
        "offset": 0.0,
        "cols": [[0, 0, "inf", 1, -1.0]],
        "rows": [],
        "postsolve": [[0.0, {"0": 1.0}], [0.0, {"0": 1.0}]],
    },
}

# model, planted result, the verdict by hand, why
RUNS = [
    ("lost", "at_4", "WRONG", "an optimum lost: 4 for 3"),
    ("lost", "at_3", "exact", "3"),
    (
        "lost",
        "value_3_point_4",
        "WRONG",
        "the reduced optimum is 3 and its postsolved point x = 4 costs 4",
    ),
    ("lost", "pair_2_1", "exact", "3 as the pair 2 + 1"),
    (
        "lost",
        "pair_2_0",
        "tol",
        "the pair without its low part, 2 for 3, with the right point: the "
        "judge reads the point, a value that is off shows as exact -> tol",
    ),
    ("lost", "off_5e-10", "exact", "3 + 5e-10 is 3 within 1e-9"),
    ("lost", "off_4e-9", "tol", "3 + 4e-9 with the right point"),
    ("lost", "infeasible", "WRONG", "infeasible for a model with a point"),
    ("pair", "infeasible", "WRONG", "a model wrongly infeasible"),
    ("pair", "pair_right", "exact", "0 at (0, 1)"),
    (
        "inf5e7",
        "infeasible",
        "WRONG",
        "infeasible by 5e-7: a point within the tolerance (rules.hpp (a))",
    ),
    ("inf5e7", "at_1", "tol", "x = 1 is 5e-7 off: within the tolerance"),
    ("inf2e6", "infeasible", "exact", "infeasible by 2e-6"),
    ("inf2e6", "at_1", "WRONG", "x = 1 leaves the row 2e-6 off"),
    ("row2e6", "at_2", "WRONG", "a row off by 2e-6"),
    ("row2e6", "at_3", "exact", "3"),
    ("on_tol", "at_0", "tol", "off by the double 1e-6, below 10^-6"),
    ("over_tol", "at_0", "WRONG", "off by the next double, above 10^-6"),
    ("bound_tol", "at_0", "tol", "a bound off by the double 1e-6"),
    ("bound_over", "at_0", "WRONG", "a bound off by the next double"),
    ("unb", "unbounded_or_infeasible", "exact", "unbounded"),
    ("unb", "infeasible", "WRONG", "infeasible for an unbounded model"),
    ("unb", "unb_cut", "WRONG", "an unbounded model cut to x <= 5"),
    ("unb", "unb_kept", "exact", "the reduced model is unbounded"),
    ("unbint", "unbint_kept", "exact", "unbounded with integers"),
    ("unbint", "infeasible", "WRONG", "infeasible for an unbounded model"),
]


def num(text):
    """Return a number of the protocol as a float."""
    if text in ("inf", "+inf"):
        return INF
    if text == "-inf":
        return -INF
    return float.fromhex(text) if "x" in text.lower() else float(text)


def put(value):
    """Return a float as the protocol prints it."""
    if value == INF:
        return "inf"
    if value == -INF:
        return "-inf"
    return float(value).hex()


def driver():
    """Answer the models of the input with the planted result."""
    case = CASES[os.environ["JUDGE_SELFTEST_CASE"]]
    out, ident, reduced_points, points = [], None, [], []
    for line in sys.stdin:
        w = line.split()
        if not w:
            continue
        if w[0] == "M":
            ident, reduced_points, points = w[1], [], []
        elif w[0] == "Q":
            reduced_points.append([num(t) for t in w[2:]])
        elif w[0] == "P":
            points.append([num(t) for t in w[1:]])
        elif w[0] == "E":
            out.append(
                "RES %s default %s fp 1 dual 0 rounds 1 findings "
                "0 0 0 0 0 0 0 0 0 0 primal 0 enabled 1111111111"
                % (ident, case["status"])
            )
            carries = case["status"] not in (
                "infeasible",
                "unbounded_or_infeasible",
            )
            if carries:
                cols, rows = case.get("cols", []), case.get("rows", [])
                out.append("SC default 1")
                out.append(
                    "RM %d %d %s %s"
                    % (
                        len(cols),
                        len(rows),
                        put(case.get("offset", 0.0)),
                        put(case.get("low", 0.0)),
                    )
                )
                for origin, lower, upper, integer, cost in cols:
                    out.append(
                        "RC %d %s %s %d %s"
                        % (
                            origin,
                            put(num(str(lower))),
                            put(num(str(upper))),
                            integer,
                            put(cost),
                        )
                    )
                for lower, upper, entries in rows:
                    out.append(
                        "RR %s %s %d %s"
                        % (
                            put(num(str(lower))),
                            put(num(str(upper))),
                            len(entries),
                            " ".join(
                                "%s %s" % (k, put(v))
                                for k, v in entries.items()
                            ),
                        )
                    )
                for z in reduced_points:
                    x = [
                        c + sum(f * z[int(k)] for k, f in m.items())
                        for c, m in case["postsolve"]
                    ]
                    out.append("PS default " + " ".join(put(v) for v in x))
                for p in points:
                    z = [p[col[0]] for col in cols]
                    out.append("CR default " + " ".join(put(v) for v in z))
            out.append("END " + ident)
    print("\n".join(out))
    return 0


def main():
    """Run the cases through judge.py; return 1 when a verdict differs."""
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        return driver()
    import tempfile

    bad = 0
    with tempfile.TemporaryDirectory() as work:
        for name, text in MODELS.items():
            with open(os.path.join(work, name + ".txt"), "w") as f:
                f.write(text)
        for model, case, want, why in RUNS:
            env = dict(os.environ, JUDGE_SELFTEST_CASE=case)
            r = subprocess.run(
                [
                    sys.executable,
                    os.path.join(HERE, "judge.py"),
                    "model",
                    os.path.abspath(__file__),
                    os.path.join(work, model + ".txt"),
                    "--sets",
                    "default",
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            m = re.search(r"^\s+default\s+(\S+)", r.stdout, re.M)
            got = m.group(1) if m else "no verdict"
            if got != want:
                bad += 1
            print(
                "%s %-10s %-24s by hand %-5s judge %-5s %s"
                % (
                    "ok " if got == want else "BAD",
                    model,
                    case,
                    want,
                    got,
                    why,
                )
            )
            if not m:
                print(r.stdout[-400:], r.stderr[-400:])
    print(
        "%d planted results, %d verdicts differ from the verdict by hand"
        % (len(RUNS), bad)
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
