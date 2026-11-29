# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact judgement of one result of the presolve, the model read as the doubles it is made of.

  python3 -I exact_judge.py <trace of attack_dump> [--label <text>]
  python3 -I exact_judge.py --batch <list file>

The trace is the output of attack_dump: the model that the presolve got, the reduced model, and
the status. The models are solved in rational arithmetic by solve() of
results/stage1c/attack_extreme_seeds/tools/classify.py (enumeration of the narrow integer
columns, the rest by elimination or as line columns), which this script loads from that file.
One line:

  class=<ok|engine|unclassified> kind=<...> status=<...> model=<outcome> reduced=<outcome>
  within=<outcome of the model with every row and bound relaxed by 1e-6> ...

  ok          the status is right for the model, and the reduced model has the exact outcome of
              the model (optimal values within a relative 1e-9; kind=-), or an outcome that a
              reading of the two models within the tolerance gives (kind=within_tolerance: the
              outcomes of a model that is read within the tolerance lie between that of the
              model with every row and bound relaxed by 1e-6 and that of the model as it is,
              and the two ranges meet). kind=infeasible_as_doubles_only: reported infeasible,
              the model has no point as doubles and has one within the tolerance.
  engine      wrong_infeasible: reported infeasible and the model has a point as doubles;
              lost: the reduced model, even relaxed by the tolerance, is infeasible or has a
              higher optimum than the model as it is; relaxed: the reduced model as it is has a
              lower optimum than the model relaxed by the tolerance, or is unbounded where that
              one is not
  The fields oracle=, structure=, sides= repeat what the checks of the campaign tool said.
--batch: one line "<label> | <trace file>" per result; one output line each.
"""

import json
import os
import sys
from fractions import Fraction as F

here = os.path.dirname(os.path.abspath(__file__))
classify_path = os.path.join(
    here, "..", "..", "..", "attack_extreme_seeds", "tools", "classify.py"
)
source = open(classify_path).read()
# The script of the earlier attack runs its main() when it is loaded: its functions alone.
source = source[: source.rindex("\nmain()")]
lib = {"__name__": "classify"}
exec(compile(source, classify_path, "exec"), lib)
solve, load, same, text, Unclassified = (
    lib["solve"],
    lib["load"],
    lib["same"],
    lib["text"],
    lib["Unclassified"],
)
INF = float("inf")
TOLERANCE = F(1, 10**6)


def relaxed_by_tolerance(m):
    """The model with every finite side and bound moved outwards by the tolerance."""
    r = {"step": m["step"], "name": m["name"], "offset": m["offset"]}
    r["rows"] = [
        {
            "lower": row["lower"] - TOLERANCE
            if row["lower"] != -INF
            else -INF,
            "upper": row["upper"] + TOLERANCE if row["upper"] != INF else INF,
            "entries": row["entries"],
        }
        for row in m["rows"]
    ]
    r["cols"] = [
        dict(
            c,
            lower=c["lower"] - TOLERANCE
            if c["lower"] != -INF and c["type"] == 0
            else c["lower"],
            upper=c["upper"] + TOLERANCE
            if c["upper"] != INF and c["type"] == 0
            else c["upper"],
        )
        for c in m["cols"]
    ]
    return r


def judge(path, label=""):
    lines = [json.loads(s) for s in open(path) if s.startswith("{")]
    result = lines[-1]
    steps = lines[:-1]
    status = result["result"]
    tail = "oracle=%s structure=%s sides=%d/%d worst=%g values=%s" % (
        result["oracle"][:70].replace(" ", "_"),
        result["structure"].strip().replace(" ", "+"),
        result["side_failed"],
        result["side_points"],
        result["side_worst"],
        result["values"] or "-",
    )
    # The points that attack_dump postsolved: the largest violation of a row and of a bound of
    # the model, in rational arithmetic.
    points = result.get("post", [])
    if "empty_point" in result:
        points = points + [result["empty_point"]]
    if points:
        m = load(steps[0])
        worst_row = worst_bound = F(0)
        for p in points:
            x = [F(float.fromhex(v)) for v in p["x"]]
            for c in m["cols"]:
                v = x[c["col"]]
                if c["lower"] != -INF:
                    worst_bound = max(worst_bound, c["lower"] - v)
                if c["upper"] != INF:
                    worst_bound = max(worst_bound, v - c["upper"])
            for r in m["rows"]:
                act = sum(v * x[j] for j, v in r["entries"])
                if r["lower"] != -INF:
                    worst_row = max(worst_row, r["lower"] - act)
                if r["upper"] != INF:
                    worst_row = max(worst_row, act - r["upper"])
        tail += " points=%d point_row=%.6g point_bound=%.6g" % (
            len(points),
            float(worst_row),
            float(worst_bound),
        )
        if max(worst_row, worst_bound) > TOLERANCE:
            tail += " POINT_BEYOND_TOLERANCE"
    try:
        model = solve(load(steps[0]))
        within = solve(relaxed_by_tolerance(load(steps[0])))
        if status == "infeasible":
            reduced = reduced_within = ("infeasible",)
        elif status == "unbounded_or_infeasible":
            reduced = reduced_within = ("unbounded",)
        else:
            reduced = solve(load(steps[-1]))
            reduced_within = solve(relaxed_by_tolerance(load(steps[-1])))
    except Unclassified as e:
        print(
            "%sclass=unclassified why=%s status=%s %s"
            % (label, str(e).replace(" ", "_"), status, tail)
        )
        return

    def value(o):
        return (
            INF
            if o[0] == "infeasible"
            else -INF
            if o[0] == "unbounded"
            else o[1]
        )

    def above(a, b):
        """Whether a is above b by more than a relative 1e-9."""
        if a == b:
            return False
        if a in (INF, -INF) or b in (INF, -INF):
            return a > b
        return a - b > F(1, 10**9) * max(1, abs(a), abs(b))

    # The outcomes that a reading within the tolerance gives a model lie between that of the
    # model with every row and bound relaxed by the tolerance and that of the model as it is.
    cls, kind = "ok", "-"
    if status == "infeasible":
        if model[0] != "infeasible":
            cls, kind = "engine", "wrong_infeasible"
        elif within[0] != "infeasible":
            kind = "infeasible_as_doubles_only"
    elif status == "unbounded_or_infeasible":
        if model[0] == "optimal":
            cls, kind = "engine", "wrong_unbounded"
    elif not same(model, reduced):
        if above(value(reduced_within), value(model)):
            cls, kind = "engine", "lost"
        elif above(value(within), value(reduced)):
            cls, kind = "engine", "relaxed"
        else:
            kind = "within_tolerance"
    print(
        "%sclass=%s kind=%s status=%s model=%s reduced=%s within=%s reduced_within=%s %s"
        % (
            label,
            cls,
            kind,
            status,
            text(model),
            text(reduced),
            text(within),
            text(reduced_within),
            tail,
        )
    )


def main():
    if sys.argv[1] == "--batch":
        for line in open(sys.argv[2]):
            label, path = [s.strip() for s in line.split("|")]
            try:
                judge(path, label + " | ")
            except (
                Exception
            ) as e:  # a trace that ended in an assertion, for one
                print(
                    "%s | class=unclassified why=%s"
                    % (label, type(e).__name__)
                )
            sys.stdout.flush()
        return
    label = ""
    if "--label" in sys.argv:
        label = sys.argv[sys.argv.index("--label") + 1] + " | "
    judge(sys.argv[1], label)


main()
