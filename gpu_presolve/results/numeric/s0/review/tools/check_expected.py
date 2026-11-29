# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute every expected value of the written numeric tests with myexact.py.

Reads the C++ test files (the models as the tests hold them, not the model files) and, per
test: the model function, expect_exact (outcome, literal), expect_reduced_optimum (literal) and
the other expect_ calls. Solves each model exactly (branch and bound, and enumeration where the
integer box is small), and the model relaxed by 1e-6 for the feasibility kinds of checks.
"""

import re
import sys
import time
from fractions import Fraction as F

sys.path.insert(0, sys.argv[1])
import myexact as E  # noqa: E402

files = sys.argv[2:]
TOL = F(1e-6)


def to_python(body):
    body = re.sub(r"//[^\n]*", "", body)
    body = body.replace("{", "[").replace("}", "]")
    body = re.sub(r"(?<![\w.])inf(?![\w.])", "INF", body)
    return eval("(" + body + ",)", {"INF": E.INF})


def parse_literal(text):
    text = text.strip()
    if "/" in text:
        a, b = text.split("/")
        return F(int(a), int(b))
    if re.fullmatch(r"-?\d+", text):
        return F(int(text))
    if text.lower().startswith(("0x", "-0x")):
        return F(float.fromhex(text))
    return F(float(text))  # a decimal literal is read as its double


models = {}
tests = []
for path in files:
    src = open(path).read()
    for m in re.finditer(
        r"model_t (model_\w+)\(\)\s*\{\s*return numeric::make_model\((.*?)\);\s*\}",
        src,
        re.S,
    ):
        models[m.group(1)] = to_python(m.group(2))
    for m in re.finditer(
        r"^(GPRS_TEST|GPRS_PENDING_TEST)\((\w+)(?:,\s*\"(\w+)\",\s*\"([^\"]*)\")?\)\s*\{(.*?)^\}",
        src,
        re.S | re.M,
    ):
        kind, name, milestone, cid, body = m.groups()
        mm = re.search(r"numeric::judge\((model_\w+)\(\)", body)
        if not mm:
            continue
        ex = re.search(
            r"expect_exact\(\s*j,\s*numeric::outcome_t::(\w+),\s*\"([^\"]*)\"",
            body,
        )
        red = re.search(r"expect_reduced_optimum\(j,\s*\"([^\"]*)\"", body)
        checks = re.findall(r"numeric::(expect_\w+)\(", body)
        tests.append(
            dict(
                name=name,
                pending=milestone,
                cid=cid,
                model=mm.group(1),
                outcome=ex.group(1) if ex else None,
                value=ex.group(2) if ex else None,
                reduced=red.group(1) if red else None,
                checks=checks,
                file=path.split("/")[-1],
            )
        )

print("models", len(models), "tests", len(tests), file=sys.stderr)
solved = {}
bad = 0
for name, model in sorted(models.items()):
    t0 = time.time()
    try:
        r = E.solve(model)
    except RuntimeError as e:
        r = ("limit", str(e))
    size = E.box_size(model)
    r2 = None
    if size is not None and size <= 4000:
        r2 = E.enumerate_solve(model)
        if r2[0] != r[0] or (r[0] == "optimal" and r2[1] != r[1]):
            print("METHODS DIFFER", name, r[:2], r2[:2])
            bad += 1
    try:
        rr = E.solve(model, TOL)
    except RuntimeError as e:
        rr = ("limit", str(e))
    solved[name] = (r, rr, size, r2 is not None)
    print(
        "model %-60s exact %-10s %-28s relaxed %-10s %-28s box %s enum %s %.1fs"
        % (
            name,
            r[0],
            str(r[1]) if r[0] == "optimal" else "",
            rr[0],
            str(rr[1]) if rr[0] == "optimal" else "",
            size,
            "yes" if r2 is not None else "no",
            time.time() - t0,
        )
    )
    sys.stdout.flush()

print()
for t in tests:
    r, rr, size, enum = solved[t["model"]]
    notes = []
    if t["outcome"] is None:
        notes.append("NO expect_exact")
    else:
        if t["outcome"] != r[0]:
            notes.append("OUTCOME test %s mine %s" % (t["outcome"], r[0]))
        elif r[0] == "optimal":
            lit = parse_literal(t["value"])
            if lit != r[1]:
                notes.append(
                    "VALUE test %s (%s) mine %s (%.17g)"
                    % (t["value"], lit, r[1], float(r[1]))
                )
    if t["reduced"] is not None:
        lit = parse_literal(t["reduced"])
        if r[0] != "optimal":
            notes.append(
                "reduced optimum %s stated for a model that is %s"
                % (t["reduced"], r[0])
            )
        elif lit != r[1]:
            rel = abs(lit - r[1]) / max(1, abs(lit))
            if rel > F(1, 10**9):
                notes.append(
                    "REDUCED literal %s is not the exact optimum %s"
                    % (t["reduced"], r[1])
                )
            else:
                notes.append(
                    "reduced literal %s differs from exact %s by %.3g rel"
                    % (t["reduced"], r[1], float(rel))
                )
    ck = set(t["checks"])
    if "expect_feasible" in ck and r[0] == "infeasible":
        notes.append("expect_feasible on a model that is infeasible exactly")
    if "expect_no_infeasible_status" in ck:
        if r[0] != "infeasible":
            notes.append("expect_no_infeasible_status but exact is %s" % r[0])
        if rr[0] == "infeasible":
            notes.append(
                "expect_no_infeasible_status but relaxed model infeasible"
            )
    if "expect_infeasible" in ck and rr[0] != "infeasible":
        notes.append("expect_infeasible but relaxed model is %s" % rr[0])
    if "expect_unbounded" in ck and r[0] != "unbounded":
        notes.append("expect_unbounded but exact is %s" % r[0])
    print(
        "%s\t%s\t%s\t%s\t%s\t%s\t%s"
        % (
            t["name"],
            t["pending"] or "enabled",
            t["model"],
            t["outcome"],
            t["value"],
            t["reduced"],
            "; ".join(notes) if notes else "ok",
        )
    )
    if notes:
        bad += 1
print("differences:", bad, file=sys.stderr)
