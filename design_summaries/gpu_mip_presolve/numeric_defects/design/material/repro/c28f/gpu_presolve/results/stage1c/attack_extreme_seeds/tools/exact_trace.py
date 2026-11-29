# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact optimum of the stored model after every step of an attack_trace run.

Own script of the attack (not the triage's): every double of the trace is read from its hex
form into a Fraction, the integer columns are enumerated, the continuous columns are
eliminated by Fourier-Motzkin, and the optimum is a Fraction.

  python3 -I exact_trace.py <trace.jsonl> [--tol <t>] [--verbose]

--tol t: rows and bounds are read within t (absolute), as a second column next to the exact one.
"""

import itertools
import json
import math
import sys
from fractions import Fraction as F

INF = float("inf")


def num(s):
    if s == "inf":
        return INF
    if s == "-inf":
        return -INF
    return F(float.fromhex(s))


def fm_min(cons, obj, const, nvar):
    """Minimise obj.y + const over sum a_k y_k <= b; None when infeasible, -inf when unbounded."""
    # Variable nvar is z with z >= obj.y + const: obj.y - z <= -const. Minimise z.
    rows = [(list(a) + [F(0)], b) for a, b in cons]
    rows.append((list(obj) + [F(-1)], -const))
    for k in range(nvar):
        pos = [r for r in rows if r[0][k] > 0]
        neg = [r for r in rows if r[0][k] < 0]
        rest = [r for r in rows if r[0][k] == 0]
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


def solve(model, tol=F(0), sets=None):
    cols = model["cols"]
    live = [c for c in cols if c["status"] == 0]
    fixed = {c["col"]: c["lower"] for c in cols if c["status"] == 1}
    ints = [c for c in live if c["type"] == 1]
    conts = [c for c in live if c["type"] == 0]
    cidx = {c["col"]: k for k, c in enumerate(conts)}
    ranges = []
    for c in ints:
        if c["lower"] == -INF or c["upper"] == INF:
            raise SystemExit(
                "integer column %d without finite bounds" % c["col"]
            )
        ranges.append(
            range(
                math.ceil(c["lower"] - tol), math.floor(c["upper"] + tol) + 1
            )
        )
    best, best_x = None, None
    count = 0
    for values in itertools.product(*ranges):
        x = {c["col"]: F(v) for c, v in zip(ints, values)}
        cons = []
        ok = True
        for r in model["rows"]:
            a = [F(0)] * len(conts)
            const = F(0)
            for j, v in r["entries"]:
                if j in fixed:
                    const += v * fixed[j]
                elif j in x:
                    const += v * x[j]
                else:
                    a[cidx[j]] += v
            if all(v == 0 for v in a):
                if r["upper"] != INF and const > r["upper"] + tol:
                    ok = False
                if r["lower"] != -INF and const < r["lower"] - tol:
                    ok = False
                continue
            if r["upper"] != INF:
                cons.append((a, r["upper"] + tol - const))
            if r["lower"] != -INF:
                cons.append(([-v for v in a], -(r["lower"] - tol) + const))
        if not ok:
            continue
        for k, c in enumerate(conts):
            e = [F(0)] * len(conts)
            e[k] = F(1)
            if c["upper"] != INF:
                cons.append((e, c["upper"] + tol))
            if c["lower"] != -INF:
                cons.append(([-v for v in e], -(c["lower"] - tol)))
        obj = [c["cost"] for c in conts]
        const = model["offset"] + sum(c["cost"] * x[c["col"]] for c in ints)
        value = fm_min(cons, obj, const, len(conts))
        if value is None:
            continue
        count += 1
        if sets is not None:
            box = []
            for k, c in enumerate(conts):
                e = [F(0)] * len(conts)
                e[k] = F(1)
                lo = fm_min(cons, e, F(0), len(conts))
                hi = fm_min(cons, [-v for v in e], F(0), len(conts))
                box.append((c["col"], lo, -hi if hi != -INF else INF))
            sets.append(
                (tuple((c["col"], int(v)) for c, v in zip(ints, values)), box)
            )
        if best is None or value < best:
            best, best_x = value, dict(x)
    return best, best_x, count


def load(line):
    d = json.loads(line)
    if "result" in d:
        return d
    m = {"step": d["step"], "name": d["name"], "findings": d["findings"]}
    m["offset"] = num(d["offset_hi"]) + num(d["offset_lo"])
    m["rows"] = [
        {
            "row": r["row"],
            "lower": num(r["lower"]),
            "upper": num(r["upper"]),
            "entries": [(j, num(v)) for j, v in r["entries"]],
            "raw": r,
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
    m["aliases"] = d["aliases"]
    m["fixed"] = d["fixed"]
    return m


def show(v):
    if v is None:
        return "infeasible"
    if v == -INF:
        return "unbounded"
    return "%s (%.17g)" % (v if v.denominator < 10**6 else "~", float(v))


def text_model(m):
    out = []
    for r in m["rows"]:
        terms = " ".join("%+.17g x%d" % (float(v), j) for j, v in r["entries"])
        out.append(
            "    row %d: %.17g <= %s <= %.17g"
            % (r["row"], float(r["lower"]), terms, float(r["upper"]))
        )
    for c in m["cols"]:
        if c["status"] == 2:
            continue
        out.append(
            "    x%d %s %s [%.17g, %.17g] cost %.17g"
            % (
                c["col"],
                "fixed" if c["status"] == 1 else "live",
                "int" if c["type"] == 1 else "cont",
                float(c["lower"]),
                float(c["upper"]),
                float(c["cost"]),
            )
        )
    for a in m["aliases"]:
        out.append(
            "    alias x%d = %.17g x%d + %.17g (row %d)"
            % (
                a["col"],
                float.fromhex(a["scale"]),
                a["rep"],
                float.fromhex(a["offset"]),
                a["row"],
            )
        )
    return "\n".join(out)


def main():
    path = sys.argv[1]
    tol = None
    verbose = "--verbose" in sys.argv
    if "--tol" in sys.argv:
        tol = F(sys.argv[sys.argv.index("--tol") + 1])
    for line in open(path):
        line = line.strip()
        if not line.startswith("{"):
            continue
        m = load(line)
        if "result" in m:
            print("result:", m)
            continue
        sets = [] if "--set" in sys.argv else None
        best, x, count = solve(m, F(0), sets)
        extra = ""
        if tol is not None:
            b2, x2, c2 = solve(m, tol)
            extra = " | within %g: %s" % (float(tol), show(b2))
        print(
            "step %2d %-18s findings %3d exact optimum %s at %s, %d feasible assignments%s"
            % (
                m["step"],
                m["name"],
                m["findings"],
                show(best),
                {k: int(v) for k, v in (x or {}).items()},
                count,
                extra,
            )
        )
        if verbose:
            print(text_model(m))
        if sets is not None:
            for a, box in sets:
                print(
                    "      point",
                    dict(a),
                    " ".join(
                        "x%d in [%.17g, %.17g] (width %.3g)"
                        % (j, float(lo), float(hi), float(hi - lo))
                        for j, lo, hi in box
                    ),
                )


main()
