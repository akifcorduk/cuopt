# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""interplay.py <x_driver> <first seed> <models> [family: par|sing|both]

Tiny models that simple probing, the parallel rows and the singleton-column rules all want,
through the merged engine in the option sets of x_driver (the options of the three works next
to each other), judged in exact rational arithmetic with the frame of the simple-probing
validity review (exactlib.py, spx.py, the generator of sp_exact.py).

A model is one of sp_exact.generate (one or two equations in which a binary carries half of the
activity range, their near misses, one to three other rows) with
  par:  one to three more rows that are multiples of a row of the model, of a probing equation
        with probability 0.7: ratios 1, -1, powers of two up to 2^20, 3, 1.5, 1/3 (rounded to a
        double, so the rows are parallel within tol.zero and not exactly), as an equation with
        the scaled side, as an inequality that the row implies, or with a side that crosses the
        row's by 0.3, 0.6, 0.95, 1.5 or 30 feasibility tolerances in the units of either row;
  gap:  as par, and the probing equation uses its own allowance first (add_gap: a gap that
        the forcing test passes within the tolerance); par and both do so on 4 models in 10.
  sing: one or two singleton columns in rows of the model: continuous or integer, with or
        without a cost, with a wide or an infinite range (what the free and the zero-cost
        singleton rules take), on a probing equation with probability 0.6.

Judged per option set, with the tolerance, as the review judged its perturbed models:
  - a status without a model: infeasible is wrong when the model has an exact point;
  - no exact point is lost: the reduced optimum (rows of the reduced model read with 1e-9) is
    not above the exact optimum of the model;
  - nothing beyond the tolerance is gained: the reduced optimum is not below that of the model
    with every side and continuous bound moved outward by 2e-6 (and that model is feasible);
  - the structure check is silent;
  - strict, as the parallel-row attack judged: the exact optimal point of the reduced model
    (violation 0 there), postsolved, violates no row or bound of the model by more than
    1.02e-6. This one is counted apart (class "point off"), because the tolerance of two rules
    on one row is enough for it and the base engine has such models.
A failure is classed by the option sets that share it: with the parallel rows off (nopar: the
merged engine as simple probing alone), with simple probing off (nosp: as the parallel-row
repair alone), with both off (neither: as d0b01d5e8).
"""

import random
import sys
from fractions import Fraction as F

import exactlib as X
import spx
import sp_exact as SP

TOL = F(1, 10**7)
FEAS = F(1, 10**6)
RATIOS = [
    F(1),
    F(-1),
    F(2),
    F(-2),
    F(1, 2),
    F(4),
    F(1, 4),
    F(1024),
    F(1, 1024),
    F(2**20),
    F(1, 2**20),
    F(3),
    F(-3),
    F(3, 2),
    spx.d(F(1, 3)),
    spx.d(F(2, 3)),
    spx.d(F(1) + F(1, 2**31)),
]
MEASURE = {
    "uneq",
    "uneq_zc",
    "ksi",
    "prbase",
    "loose",
    "share1",
    "bal2",
    "scale_inf",
}


def probing_rows(m):
    return sorted({c[0] for c in SP.candidates(m, FEAS)})


def add_parallel(rng, m):
    rows = m["rows"]
    pr = probing_rows(m)
    for _ in range(rng.randint(1, 3)):
        i = (
            rng.choice(pr)
            if pr and rng.random() < 0.7
            else rng.randrange(len(rows))
        )
        entries, lo, hi = rows[i]
        r = rng.choice(RATIOS)
        new = {j: spx.d(a * r) for j, a in entries.items()}
        slo, shi = (lo, hi) if r > 0 else (hi, lo)
        slo = None if slo is None else slo * abs(r)
        shi = None if shi is None else shi * abs(r)
        if r < 0:
            slo, shi = (
                (None if slo is None else -slo),
                (None if shi is None else -shi),
            )
            # after the sign flip the lower side is the negated upper side of the row
        kind = rng.random()
        cross = (
            rng.choice([F(3, 10), F(6, 10), F(95, 100), F(3, 2), F(30)]) * FEAS
        )
        unit = rng.choice([F(1), abs(r)])
        if kind < 0.3:
            pass  # the scaled sides
        elif kind < 0.5:
            # an inequality that the row implies, with room
            room = F(rng.randint(0, 2))
            if rng.random() < 0.5 and shi is not None:
                slo, shi = None, shi + room
            elif slo is not None:
                slo, shi = slo - room, None
        elif kind < 0.8:
            # sides that cross the row's by a part of the tolerance
            if shi is not None and (slo is None or rng.random() < 0.5):
                slo, shi = None, shi - cross * unit
            elif slo is not None:
                slo, shi = slo + cross * unit, None
        else:
            # both sides moved inward by a part of the tolerance
            if slo is not None:
                slo = slo + cross * unit / 2
            if shi is not None:
                shi = shi - cross * unit / 2
            if slo is not None and shi is not None and slo > shi:
                slo = shi
        slo = None if slo is None else spx.d(slo)
        shi = None if shi is None else spx.d(shi)
        rows.insert(rng.randint(0, len(rows)), [new, slo, shi])


def add_gap(rng, m):
    """The probing equation takes its own allowance: a gap that the forcing test passes within
    the tolerance, with no exact point at one value of the binary: 0.3, 0.6 or 0.95 of what the
    forcing test allows. Next to a continuous column a bound of such a column is moved inward
    (a negative gap, the other gap stays zero); in a row of integer columns the side is moved,
    in either direction.
    """
    cands = SP.candidates(m, FEAS)
    if not cands:
        return
    r, p, aliases = cands[rng.randrange(len(cands))]
    entries, lo, hi = m["rows"][r]
    others = [
        j for j in entries if j != p and m["cols"][j][0] != m["cols"][j][1]
    ]
    size = [abs(entries[j]) for j in others]
    limit = FEAS * min(size) / max(F(1), max(size))
    d = rng.choice([F(3, 10), F(6, 10), F(95, 100)]) * limit
    cont = [j for j in others if not m["cols"][j][2]]
    if cont:
        j = rng.choice(cont)
        a = abs(entries[j])
        if rng.random() < 0.5:
            m["cols"][j][1] = spx.d(m["cols"][j][1] - d / a)
        else:
            m["cols"][j][0] = spx.d(m["cols"][j][0] + d / a)
    else:
        b = spx.d(lo + rng.choice([1, -1]) * d / 2)
        m["rows"][r][1] = b
        m["rows"][r][2] = b


def add_singletons(rng, m):
    cols, rows = m["cols"], m["rows"]
    pr = probing_rows(m)
    for _ in range(rng.randint(1, 2)):
        i = (
            rng.choice(pr)
            if pr and rng.random() < 0.6
            else rng.randrange(len(rows))
        )
        k = len(cols)
        is_int = rng.random() < 0.3
        cost = F(0) if rng.random() < 0.6 else F(rng.randint(-2, 2))
        kind = rng.random()
        if kind < 0.3:
            lo, hi = None, None
        elif kind < 0.5:
            lo, hi = F(rng.randint(-3, 0)), None
        elif kind < 0.6:
            lo, hi = None, F(rng.randint(0, 3))
        else:
            lo = F(rng.randint(-6, 0))
            hi = lo + rng.randint(1, 12)
        cols.append([lo, hi, is_int, cost])
        rows[i][0][k] = (
            F(rng.choice([-2, -1, 1, 1, 2]))
            if is_int
            else F(rng.choice([-3, -1, 1, 2])) / rng.choice([1, 1, 2])
        )


def build(seed, family):
    rng = random.Random(seed)
    m = SP.generate(rng)
    if not SP.candidates(m, FEAS):
        return None
    if family in ("sing", "both"):
        add_singletons(rng, m)
    if family in ("par", "both", "gap") and (
        family == "gap" or rng.random() < 0.4
    ):
        add_gap(rng, m)
    if family in ("par", "both", "gap"):
        add_parallel(rng, m)
    for c in m["cols"]:
        if not (
            spx.is_double(c[0]) and spx.is_double(c[1]) and spx.is_double(c[3])
        ):
            return None
    return m


def main():
    driver, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    family = sys.argv[4] if len(sys.argv) > 4 else "both"
    models, bases, relaxed = {}, {}, {}
    for seed in range(first, first + count):
        m = build(seed, family)
        if m is None:
            continue
        b = X.solve(m)
        if b[0] == "ambiguous":
            continue
        models[seed] = m
        bases[seed] = b
        relaxed[seed] = X.solve(spx.relaxed(m, 2 * FEAS))
    results = spx.engine(driver, models)
    # Second pass: the exact optimal point of every reduced model, postsolved.
    points = {}
    for seed, m in models.items():
        q = []
        for res in results.get(seed) or []:
            if res["model"] is None:
                continue
            r = X.solve(res["model"])
            if r[0] == "optimal":
                q.append((res["set"], r[2]))
        points[seed] = {"Q": q, "P": []}
    second = spx.engine(driver, models, points=points)
    STRICT = F(102, 10**8)
    off = {}
    tally = {}
    failures = {}
    shown = 0
    for seed, m in models.items():
        base, rel = bases[seed], relaxed[seed]
        block = results.get(seed)
        if block is None:
            continue
        failed = {}
        for res in block:
            name = res["set"]
            t = tally.setdefault(
                name,
                {
                    "results": 0,
                    "sp": 0,
                    "par": 0,
                    "checked": 0,
                    "skipped": 0,
                    "fail": 0,
                },
            )
            t["results"] += 1
            t["sp"] += res["sp"] > 0
            why = None
            if res["sc"] is not None and not res["sc"][0]:
                why = "structure check: " + res["sc"][1]
            if res["status"] == "infeasible":
                if base[0] != "infeasible":
                    why = (
                        "infeasible, and the model has the exact optimum %s"
                        % (base[:2],)
                    )
            elif res["status"] == "unbounded_or_infeasible":
                if base[0] not in ("infeasible", "unbounded"):
                    why = "unbounded or infeasible, exact %s" % (base[:2],)
            elif res["model"] is not None:
                r = X.solve(spx.relaxed(res["model"], F(1, 10**9)))
                if r[0] == "ambiguous" or rel[0] == "ambiguous":
                    t["skipped"] += 1
                else:
                    t["checked"] += 1
                    if base[0] == "optimal" and (
                        r[0] != "optimal"
                        or r[1] > base[1] + TOL * (1 + abs(base[1]))
                    ):
                        why = (
                            "a point is lost: reduced optimum %s, exact %s"
                            % (r[:2], base[:2])
                        )
                    elif r[0] == "optimal" and (
                        rel[0] == "infeasible"
                        or (
                            rel[0] == "optimal"
                            and r[1] < rel[1] - TOL * (1 + abs(r[1]))
                        )
                    ):
                        why = (
                            "a point beyond the tolerance is gained: reduced optimum %s, relaxed model %s"
                            % (r[:2], rel[:2])
                        )
                    elif base[0] == "unbounded" and r[0] != "unbounded":
                        why = (
                            "the model is unbounded, the reduced model %s"
                            % (r[:1],)
                        )
            if why:
                t["fail"] += 1
                failed[name] = why
        strict = {}
        for res in second.get(seed) or []:
            for x in res["ps"]:
                v = spx.violation(m, x)
                if v > STRICT:
                    strict[res["set"]] = v
                    tally[res["set"]]["off"] = (
                        tally[res["set"]].get("off", 0) + 1
                    )
        if strict and not failed:
            core = set(strict) - MEASURE
            if "neither" in strict:
                cls = (
                    "point off: also with both later rules off (as d0b01d5e8)"
                )
            elif "nopar" in strict and "nosp" in strict:
                cls = "point off: with either later rule off"
            elif "nopar" in strict:
                cls = "point off: also with the parallel rows off (simple probing or the base)"
            elif "nosp" in strict:
                cls = "point off: also with simple probing off (parallel rows or the base)"
            elif core:
                cls = (
                    "POINT OFF ONLY WITH BOTH LATER RULES ON or with a choice of the switches: "
                    + ",".join(sorted(core))
                )
            else:
                cls = "point off: only in a measurement mode: " + ",".join(
                    sorted(strict)
                )
            off.setdefault(cls, []).append((seed, float(max(strict.values()))))
            if cls.startswith("POINT OFF ONLY") and shown < 12:
                shown += 1
                print(
                    "OFF seed %d [%s] %s"
                    % (
                        seed,
                        cls,
                        {k: float(v) for k, v in sorted(strict.items())},
                    )
                )
                spx.show(m)
        if failed:
            core = set(failed) - MEASURE
            if "neither" in failed:
                cls = "also with both later rules off (as d0b01d5e8)"
            elif "nopar" in failed and "nosp" in failed:
                cls = "with either later rule off"
            elif "nopar" in failed:
                cls = "also with the parallel rows off (simple probing or the base)"
            elif "nosp" in failed:
                cls = (
                    "also with simple probing off (parallel rows or the base)"
                )
            elif core:
                cls = (
                    "ONLY WITH BOTH LATER RULES ON or with a choice of the switches: "
                    + ",".join(sorted(core))
                )
            else:
                cls = "only in a measurement mode: " + ",".join(sorted(failed))
            failures.setdefault(cls, []).append(seed)
            if shown < 12 and (cls.startswith("ONLY") or shown < 4):
                shown += 1
                print("FAIL seed %d [%s]" % (seed, cls))
                for name in sorted(failed):
                    print("   %-9s %s" % (name, failed[name][:230]))
                spx.show(m)
    print(
        "models %d of %d seeds (family %s), with a failure in some option set %d"
        % (len(models), count, family, sum(len(v) for v in failures.values()))
    )
    for cls in sorted(failures):
        print(
            "  class: %s: %d models, first seeds %s"
            % (cls, len(failures[cls]), failures[cls][:8])
        )
    for cls in sorted(off):
        print(
            "  class: %s: %d models, largest %.3g, first seeds %s"
            % (
                cls,
                len(off[cls]),
                max(v for _, v in off[cls]),
                [s_ for s_, _ in off[cls][:8]],
            )
        )
    for name in sorted(tally):
        print("  %-9s %s" % (name, tally[name]))


main()
