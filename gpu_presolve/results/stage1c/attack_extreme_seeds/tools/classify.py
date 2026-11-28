# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Triage of one oracle failure of a --skew campaign: engine, generator or oracle.

  python3 -I classify.py <trace.jsonl> [--steps]

The trace is that of attack_trace on the model that the presolve got (the skewed model). The
script solves, in exact rational arithmetic, the model as the presolve got it (the state after
the start step) and the last stored model, and prints one line:

  class=<engine|generator|oracle|unclassified> kind=<...> model=<outcome> final=<outcome> ...

  engine      the presolve is wrong for the model it got, read exactly: it reports infeasible
              and the model has a point, or its last stored model has a higher optimum or is
              infeasible where the model has an optimum (a lost point), or a lower one (a
              relaxation; kind says so)
  generator   the last stored model has the exact outcome of the model that the presolve got:
              that model, read exactly, is another one than the base model of the oracle
  oracle      the exact outcomes of the model and of the last stored model agree with each
              other and with the verdict that failed nothing: not seen so far
  unclassified  a model that the exact solver does not take (see solve)

With --steps the first step after which the stored model has another exact outcome is named.
Own script of the attack.
"""

import itertools
import json
import math
import sys
from fractions import Fraction as F

INF = float("inf")
MAX_ASSIGNMENTS = 200000
NARROW = 40


class Unclassified(Exception):
    """A model outside what solve() takes."""


def num(s):
    if s == "inf":
        return INF
    if s == "-inf":
        return -INF
    return F(float.fromhex(s))


def fm_min(cons, obj, const, nvar):
    """Minimise obj.y + const over sum a_k y_k <= b; None when infeasible, -inf when unbounded."""
    rows = [(list(a) + [F(0)], b) for a, b in cons]
    rows.append((list(obj) + [F(-1)], -const))
    for k in range(nvar):
        pos = [r for r in rows if r[0][k] > 0]
        neg = [r for r in rows if r[0][k] < 0]
        rest = [r for r in rows if r[0][k] == 0]
        if len(pos) * len(neg) > 4000:
            raise Unclassified("elimination too large")
        for p in pos:
            for n in neg:
                fp, fn = 1 / p[0][k], -1 / n[0][k]
                a = [fp * x + fn * y for x, y in zip(p[0], n[0])]
                rest.append((a, fp * p[1] + fn * n[1]))
        rows = rest
    lo, hi = -INF, INF
    for a, b in rows:
        c = a[nvar]
        if c == 0:
            if b < 0:
                return None
        elif c > 0:
            hi = min(hi, b / c)
        else:
            lo = max(lo, b / c)
    if lo > hi:
        return None
    return lo


def solve(m):
    """Exact outcome of a stored model: ("infeasible",), ("unbounded",) or ("optimal", value).

    Integer columns with at most NARROW + 1 values are enumerated. The other columns are line
    columns: when all of them are continuous, a linear program by elimination; otherwise every
    row must hold at most one of them, and each gets its interval, rounded inwards exactly for
    an integer one.
    """
    cols = [c for c in m["cols"] if c["status"] == 0]
    fixed = {c["col"]: c["lower"] for c in m["cols"] if c["status"] == 1}
    narrow, line = [], []
    for c in cols:
        if c["lower"] > c["upper"]:
            return ("infeasible",)
        if (
            c["type"] == 1
            and c["lower"] != -INF
            and c["upper"] != INF
            and math.floor(c["upper"]) - math.ceil(c["lower"]) <= NARROW
        ):
            narrow.append(c)
        else:
            line.append(c)
    ranges = [
        range(math.ceil(c["lower"]), math.floor(c["upper"]) + 1)
        for c in narrow
    ]
    total = 1
    for r in ranges:
        total *= len(r)
    if total > MAX_ASSIGNMENTS:
        raise Unclassified("too many assignments")
    all_continuous = all(c["type"] == 0 for c in line)
    lidx = {c["col"]: k for k, c in enumerate(line)}
    if not all_continuous:
        for r in m["rows"]:
            if sum(1 for j, _ in r["entries"] if j in lidx) > 1:
                raise Unclassified(
                    "a row with two line columns, one of them integer"
                )
    best, unbounded, feasible = None, False, False
    for values in itertools.product(*ranges):
        x = {c["col"]: F(v) for c, v in zip(narrow, values)}
        const = m["offset"] + sum(c["cost"] * x[c["col"]] for c in narrow)
        ok = True
        cons = []
        lo = [c["lower"] for c in line]
        hi = [c["upper"] for c in line]
        for r in m["rows"]:
            a = [F(0)] * len(line)
            rest = F(0)
            for j, v in r["entries"]:
                if j in fixed:
                    rest += v * fixed[j]
                elif j in x:
                    rest += v * x[j]
                else:
                    a[lidx[j]] += v
            nz = [k for k, v in enumerate(a) if v != 0]
            if not nz:
                if (r["upper"] != INF and rest > r["upper"]) or (
                    r["lower"] != -INF and rest < r["lower"]
                ):
                    ok = False
                    break
                continue
            if all_continuous:
                if r["upper"] != INF:
                    cons.append((a, r["upper"] - rest))
                if r["lower"] != -INF:
                    cons.append(([-v for v in a], rest - r["lower"]))
            else:
                k = nz[0]
                ends = [
                    (s - rest) / a[k]
                    if abs(s) != INF
                    else (s if a[k] > 0 else -s)
                    for s in (r["lower"], r["upper"])
                ]
                if a[k] < 0:
                    ends.reverse()
                lo[k], hi[k] = max(lo[k], ends[0]), min(hi[k], ends[1])
        if not ok:
            continue
        if all_continuous:
            for k, c in enumerate(line):
                e = [F(0)] * len(line)
                e[k] = F(1)
                if c["upper"] != INF:
                    cons.append((e, c["upper"]))
                if c["lower"] != -INF:
                    cons.append(([-v for v in e], -c["lower"]))
            value = fm_min(cons, [c["cost"] for c in line], const, len(line))
            if value is None:
                continue
            feasible = True
            if value == -INF:
                unbounded = True
                continue
        else:
            value = const
            for k, c in enumerate(line):
                low, up = lo[k], hi[k]
                if c["type"] == 1:
                    low = math.ceil(low) if low != -INF else low
                    up = math.floor(up) if up != INF else up
                if low > up:
                    ok = False
                    break
                if c["cost"] > 0:
                    if low == -INF:
                        value = -INF
                    elif value != -INF:
                        value += c["cost"] * low
                elif c["cost"] < 0:
                    if up == INF:
                        value = -INF
                    elif value != -INF:
                        value += c["cost"] * up
            if not ok:
                continue
            feasible = True
            if value == -INF:
                unbounded = True
                continue
        if best is None or value < best:
            best = value
    if unbounded:
        return ("unbounded",)
    if not feasible:
        return ("infeasible",)
    return ("optimal", best)


def load(d):
    m = {"step": d["step"], "name": d["name"]}
    m["offset"] = num(d["offset_hi"]) + num(d["offset_lo"])
    m["rows"] = [
        {
            "lower": num(r["lower"]),
            "upper": num(r["upper"]),
            "entries": [(j, num(v)) for j, v in r["entries"]],
        }
        for r in d["rows"]
    ]
    m["cols"] = [
        {
            "col": c["col"],
            "status": c["status"],
            "type": c["type"],
            "lower": num(c["lower"]),
            "upper": num(c["upper"]),
            "cost": num(c["cost"]),
        }
        for c in d["cols"]
    ]
    return m


def braces(message):
    """The lists of numbers in braces of an oracle message, each as Fractions."""
    out = []
    for part in message.split("{")[1:]:
        body = part.split("}")[0]
        out.append([F(float(v)) for v in body.split(",") if v.strip()])
    return out


def satisfies(m, point, all_columns):
    """The point satisfies the stored model exactly: bounds, integrality and rows.

    all_columns: one value per column of the model, in index order (a point of the model that
    the presolve got); else one per live column, in index order (a point of the reduced model).
    """
    cols = (
        m["cols"]
        if all_columns
        else [c for c in m["cols"] if c["status"] == 0]
    )
    if len(point) != len(cols):
        raise Unclassified("a point of another size")
    x = {c["col"]: v for c, v in zip(cols, point)}
    for c in m["cols"]:
        if c["col"] not in x:
            if c["status"] == 1:
                x[c["col"]] = c["lower"]
            continue
        v = x[c["col"]]
        if (
            v < c["lower"]
            or v > c["upper"]
            or (c["type"] == 1 and v.denominator != 1)
        ):
            return False
    for r in m["rows"]:
        act = F(0)
        for j, v in r["entries"]:
            if j not in x:
                raise Unclassified("an entry of a removed column")
            act += v * x[j]
        if (r["upper"] != INF and act > r["upper"]) or (
            r["lower"] != -INF and act < r["lower"]
        ):
            return False
    return True


def text(o):
    if o[0] != "optimal":
        return o[0]
    return "optimal(%.12g)" % float(o[1])


def same(a, b):
    if a[0] != b[0]:
        return False
    if a[0] != "optimal":
        return True
    scale = max(1, abs(a[1]), abs(b[1]))
    return abs(a[1] - b[1]) <= F(1, 10**9) * scale


def main():
    # --batch <list file>: one line "<label> | <trace file>" per failure; one output line each.
    if sys.argv[1] == "--batch":
        for line in open(sys.argv[2]):
            label, path = [s.strip() for s in line.split("|")]
            sys.stdout.write(label + " | ")
            try:
                one(path)
            except (
                Exception
            ) as e:  # a trace that ended in an assertion, for one
                print("class=unclassified why=%s" % type(e).__name__)
            sys.stdout.flush()
        return
    one(sys.argv[1])


def one(path):
    """Classify the trace of one failure."""
    lines = [json.loads(s) for s in open(path) if s.startswith("{")]
    result = lines[-1]
    steps = lines[:-1]
    try:
        model = solve(load(steps[0]))
        status = result["result"]
        if status in ("infeasible", "unbounded_or_infeasible"):
            final = (
                ("infeasible",) if status == "infeasible" else ("unbounded",)
            )
            ended = True
        else:
            final = solve(load(steps[-1]))
            ended = False
    except Unclassified as e:
        print(
            "class=unclassified why=%s oracle=%s" % (e, result["oracle"][:60])
        )
        return
    try:
        classify(result, steps, model, final, ended, status)
    except Unclassified as e:
        print(
            "class=unclassified why=%s oracle=%s" % (e, result["oracle"][:60])
        )


def classify(result, steps, model, final, ended, status):
    """Print the class of the failure."""
    if ended:
        if status == "infeasible":
            agrees = model[0] == "infeasible"
        else:
            agrees = model[0] != "optimal"
    else:
        agrees = same(model, final)
    kind = "-"
    if agrees:
        cls = "generator"
        message = result["oracle"]
        if "crushes to" in message or "its crushed point" in message:
            # A point of the base model that the reduced model rejects or prices otherwise: the
            # engine's when the point satisfies the model that the presolve got exactly.
            point = braces(message)[0]
            if satisfies(load(steps[0]), point, True):
                cls, kind = "engine", "point_lost"
            else:
                kind = "point_off_model"
        elif "postsolves to" in message:
            # A point of the reduced model whose postsolved image the model rejects: the
            # engine's (a relaxation) when the point satisfies the last stored model exactly.
            point = braces(message)[0]
            if satisfies(load(steps[-1]), point, False):
                cls, kind = "engine", "point_relaxed"
            else:
                kind = "point_off_reduced"
    else:
        cls = "engine"
        if ended:
            kind = "wrong_" + status
        elif (
            final[0] == "infeasible"
            or (
                final[0] == "optimal"
                and model[0] == "optimal"
                and final[1] > model[1]
            )
            or (final[0] == "optimal" and model[0] == "unbounded")
        ):
            kind = "lost"
        else:
            kind = "relaxed"
    first = "-"
    if (
        cls == "engine"
        and "--steps" in sys.argv
        and not kind.startswith("point")
    ):
        for d in steps:
            try:
                o = solve(load(d))
            except Unclassified:
                first = "?"
                break
            if not same(o, model):
                first = "%s@%d" % (d["name"], d["step"])
                break
        if first == "-" and ended:
            first = "after_%s@%d" % (steps[-1]["name"], steps[-1]["step"])
    # The family whose call the presolve ended with, for a result without a reduced model.
    last = steps[-1]["name"] if ended else "-"
    print(
        "class=%s kind=%s first=%s status=%s last=%s model=%s final=%s oracle=%s"
        % (
            cls,
            kind,
            first,
            result["result"],
            last,
            text(model),
            text(final),
            result["oracle"][:70],
        )
    )


main()
