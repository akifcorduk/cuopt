"""Simple probing on an equation (R1) in exact rational arithmetic.

sp_exact.py byhand <first seed> <models>
    The rule applied by the conditions of the design (v2_design.txt, R1), with exact gaps: for
    every application, every alias holds on the whole feasible set (the minimum and the maximum
    of x_i - scale * x_p over it are the offset), the deleted row is an identity under the
    aliases, and the optimum is the same for the model's cost and two random ones.
sp_exact.py engine <driver> <first seed> <models>
    The same models through the engine (sp_driver.cpp), every option set: the exact optimum of
    the reduced model against that of the model, the exact optimal point of the reduced model
    postsolved, the exact optimal point of the model crushed.
sp_exact.py perturb <driver> <first seed> <models>
    Models whose probing row holds a continuous column, with the side of that row, a bound of
    that column or both moved by up to 3e-7, and another row that holds the column with a
    coefficient of up to 1e6. Judged with the tolerance: the reduced optimum is not above the
    exact one of the model (no exact point is lost) and not below that of the model with every
    side and continuous bound moved outward by 2e-6 (no point beyond the tolerance is gained).
"""

import random
import sys
from fractions import Fraction as F

import exactlib as X
import spx

TOL = F(1, 10**7)
FEAS = F(1, 10**6)


# ---- the rule by the design's conditions ----


def activity_range(m, row, skip=None):
    lo, hi = F(0), F(0)
    for j, a in m["rows"][row][0].items():
        if j == skip:
            continue
        cl, ch = m["cols"][j][0], m["cols"][j][1]
        if cl is None or ch is None:
            return None
        lo += a * (cl if a > 0 else ch)
        hi += a * (ch if a > 0 else cl)
    return lo, hi


def candidates(m, tolerance=F(0)):
    """Every (row, binary, aliases) that R1 allows; aliases: list of (col, start, scale)."""
    out = []
    for r, (entries, lo, hi) in enumerate(m["rows"]):
        if lo is None or lo != hi:
            continue
        free = [j for j in entries if m["cols"][j][0] != m["cols"][j][1]]
        if len(free) < 3:
            continue
        rng = activity_range(m, r)
        if rng is None:
            continue
        low, high = rng
        b = lo
        for p in sorted(free):
            cl, ch, is_int, _ = m["cols"][p]
            if not is_int or ch - cl != 1:
                continue
            step = abs(entries[p])
            gap_low = (b - low) - step
            gap_high = (high - b) - step
            others = [j for j in free if j != p]
            size = [abs(entries[j]) for j in others]
            limit = tolerance * min(size) / max(F(1), max(size))
            continuous = any(not m["cols"][j][2] for j in others)
            if abs(gap_low) > limit or abs(gap_high) > limit:
                continue
            if continuous and (gap_low > 0 or gap_high > 0):
                continue
            aliases = []
            for j in others:
                l, u = m["cols"][j][0], m["cols"][j][1]
                a = entries[j]
                # x_p at its upper bound is the larger term for a_p > 0: the others at their
                # minimum activity.
                at_min = l if a > 0 else u
                at_max = u if a > 0 else l
                v_high, v_low = (at_min, at_max) if entries[p] > 0 else (at_max, at_min)
                scale = v_high - v_low
                aliases.append((j, v_low - scale * cl, scale))
            out.append((r, p, aliases))
            break
    return out


def apply(m, r, p, aliases):
    red = X.copy_model(m)
    rows = [row for i, row in enumerate(red["rows"]) if i != r]
    gone = set()
    for j, start, scale in aliases:
        gone.add(j)
        for row in rows:
            a = row[0].pop(j, None)
            if a is None:
                continue
            row[0][p] = row[0].get(p, F(0)) + a * scale
            if row[1] is not None:
                row[1] -= a * start
            if row[2] is not None:
                row[2] -= a * start
        cost = red["cols"][j][3]
        red["cols"][p][3] += cost * scale
        red["offset"] += cost * start
    keep = [j for j in range(len(red["cols"])) if j not in gone]
    index = {j: i for i, j in enumerate(keep)}
    out_rows = []
    for row in rows:
        out_rows.append([{index[j]: a for j, a in row[0].items() if a != 0}, row[1], row[2]])
    return {"cols": [red["cols"][j] for j in keep], "rows": out_rows, "offset": red["offset"]}, keep


def with_cost(m, cost):
    c = X.copy_model(m)
    for j, v in enumerate(cost):
        c["cols"][j][3] = v
    c["offset"] = F(0)
    return c


# ---- a generator aimed at the rule ----


def generate(rng, shape=None):
    """A model with one or two equations in which an integer column with two values carries
    half of the range, and their near misses."""
    cols = []
    n_int = rng.randint(2, 4)
    for _ in range(n_int):
        lo = rng.choice([0, 0, 0, -1, 1, 3])
        width = rng.choice([1, 1, 1, 2])
        cols.append([F(lo), F(lo + width), True, F(rng.randint(-2, 2))])
    for _ in range(rng.randint(0 if n_int > 2 else 1, 2)):
        lo = F(rng.randint(-4, 2), 2)
        cols.append([lo, lo + F(rng.randint(1, 6), 2), False, F(rng.randint(-2, 2))])
    n = len(cols)
    rows = []
    for _ in range(rng.randint(1, 2)):
        binaries = [j for j in range(n) if cols[j][2] and cols[j][1] - cols[j][0] == 1]
        if not binaries:
            break
        p = rng.choice(binaries)
        others = [j for j in range(n) if j != p and rng.random() < 0.6]
        if len(others) < 2:
            others = rng.sample([j for j in range(n) if j != p], 2)
        entries = {j: F(rng.choice([-3, -2, -1, 1, 2, 3])) / rng.choice([1, 1, 1, 2]) for j in others}
        span = sum(abs(a) * (cols[j][1] - cols[j][0]) for j, a in entries.items())
        kind = rng.random()
        if kind < 0.12:
            span += rng.choice([-1, 1, F(1, 2)])
        entries[p] = span if rng.random() < 0.5 else -span
        if entries[p] == 0:
            entries[p] = F(1)
        low = sum(a * (cols[j][0] if a > 0 else cols[j][1]) for j, a in entries.items())
        side = low + abs(entries[p])
        if 0.12 <= kind < 0.24:
            side += rng.choice([-1, 1, F(1, 2), F(-1, 2)])
        rows.append([entries, side, side])
    for _ in range(rng.randint(1, 3)):
        entries = {}
        for j in range(n):
            if rng.random() < 0.5:
                entries[j] = F(rng.choice([-2, -1, 1, 2, 3]))
        if not entries:
            entries[rng.randrange(n)] = F(1)
        low = sum(a * (cols[j][0] if a > 0 else cols[j][1]) for j, a in entries.items())
        high = sum(a * (cols[j][1] if a > 0 else cols[j][0]) for j, a in entries.items())
        mid = (low + high) / 2
        kind = rng.random()
        if kind < 0.08:
            s = F(rng.randint(int(low), int(high)))
            lo, hi = s, s
        elif kind < 0.5:
            lo, hi = None, F(rng.randint(int(mid) - 1, int(high) + 1))
        elif kind < 0.9:
            lo, hi = F(rng.randint(int(low) - 1, int(mid) + 1)), None
        else:
            s = F(rng.randint(int(low) - 1, int(mid)))
            lo, hi = s, s + rng.randint(1, 4)
        rows.append([entries, lo, hi])
    rng.shuffle(rows)
    return {"cols": cols, "rows": rows, "offset": F(0)}


def close(a, b):
    return abs(a - b) <= TOL * (1 + abs(a))


# ---- byhand ----


def byhand(first, count):
    applications = failures = models_with = infeasible = 0
    kinds = {"negative binary": 0, "bounds not 0 and 1": 0, "continuous": 0, "range above 1": 0}
    for seed in range(first, first + count):
        rng = random.Random(seed)
        m = generate(rng)
        cands = candidates(m)
        if not cands:
            continue
        models_with += 1
        base = X.solve(m)
        if base[0] == "infeasible":
            infeasible += 1
        for r, p, aliases in cands:
            applications += 1
            entries, b, _ = m["rows"][r]
            kinds["negative binary"] += entries[p] < 0
            kinds["bounds not 0 and 1"] += m["cols"][p][0] != 0
            kinds["continuous"] += any(not m["cols"][j][2] for j, _, _ in aliases)
            kinds["range above 1"] += any(abs(s) > 1 for _, _, s in aliases)
            bad = None
            # The deleted row is an identity under the aliases.
            coef = entries[p] + sum(entries[j] * scale for j, _, scale in aliases)
            const = sum(entries[j] * start for j, start, _ in aliases)
            fixed = sum(a * m["cols"][j][0] for j, a in entries.items() if m["cols"][j][0] == m["cols"][j][1])
            if coef != 0 or const + fixed != b:
                bad = "row %d is %s x_p + %s = %s under its aliases" % (r, coef, const + fixed, b)
            # Every alias holds on the feasible set.
            if base[0] != "infeasible" and bad is None:
                for j, start, scale in aliases:
                    for sign in (1, -1):
                        cost = [F(0)] * len(m["cols"])
                        cost[j] = F(sign)
                        cost[p] = -sign * scale
                        s = X.solve(with_cost(m, cost))
                        if s[0] == "optimal" and s[1] != sign * start:
                            bad = "alias of column %d does not hold: extreme %s against %s" % (j, s[1], sign * start)
            red, keep = apply(m, r, p, aliases)
            costs = [None]
            for _ in range(2):
                costs.append([F(rng.randint(-3, 3)) for _ in m["cols"]])
            for cost in costs:
                if bad is not None:
                    break
                a = X.solve(m) if cost is None else X.solve(with_cost(m, cost))
                if cost is None:
                    b2 = X.solve(red)
                else:
                    full = with_cost(m, cost)
                    red2, _ = apply(full, r, p, aliases)
                    b2 = X.solve(red2)
                if a[0] != b2[0] or (a[0] == "optimal" and a[1] != b2[1]):
                    bad = "optimum %s against %s" % (a[:2], b2[:2])
            if bad is not None:
                failures += 1
                if failures <= 10:
                    print("FAIL seed %d row %d binary %d: %s" % (seed, r, p, bad))
                    spx.show(m)
    print("models %d with an application %d (infeasible %d) applications %d failures %d %s" % (count, models_with, infeasible, applications, failures, kinds))


# ---- engine ----


def judge(seed, m, base, block, tally, fail, relaxed_base=None):
    for res in block:
        name = res["set"]
        t = tally.setdefault(name, {"results": 0, "sp": 0, "aliases": 0, "checked": 0, "skipped": 0, "structure": 0})
        t["results"] += 1
        t["sp"] += res["sp"] > 0
        t["aliases"] += res["pa"]
        if res["sc"] is not None:
            t["structure"] += 1
            if not res["sc"][0]:
                fail(seed, name, "structure check: " + res["sc"][1])
        if base[0] == "ambiguous":
            t["skipped"] += 1
            continue
        if res["status"] == "infeasible":
            if base[0] != "infeasible":
                fail(seed, name, "engine says infeasible, exact %s" % (base[:2],))
            continue
        if res["status"] == "unbounded_or_infeasible":
            if base[0] not in ("infeasible", "unbounded"):
                fail(seed, name, "engine says unbounded or infeasible, exact %s" % (base[:2],))
            continue
        # With perturbed data the reduced model holds rounded coefficients: its rows are read
        # with 1e-9, which is rounding next to the 3e-7 of the probes.
        r = X.solve(res["model"] if relaxed_base is None else spx.relaxed(res["model"], F(1, 10**9)))
        if r[0] == "ambiguous":
            t["skipped"] += 1
            continue
        t["checked"] += 1
        if relaxed_base is None:
            if r[0] != base[0] or (r[0] == "optimal" and not close(r[1], base[1])):
                fail(seed, name, "reduced optimum %s against %s" % (r[:2], base[:2]))
        else:
            # No exact point lost: the reduced optimum is not above the exact one.
            if base[0] == "optimal" and (r[0] != "optimal" or r[1] > base[1] + TOL * (1 + abs(base[1]))):
                fail(seed, name, "a point is lost: reduced optimum %s, exact %s" % (r[:2], base[:2]))
            # Nothing beyond the tolerance gained.
            if r[0] == "optimal" and (relaxed_base[0] == "infeasible" or (relaxed_base[0] == "optimal" and r[1] < relaxed_base[1] - TOL * (1 + abs(r[1])))):
                fail(seed, name, "a point beyond the tolerance is gained: reduced optimum %s, relaxed %s" % (r[:2], relaxed_base[:2]))


def engine(driver, first, count):
    models, bases = {}, {}
    for seed in range(first, first + count):
        m = generate(random.Random(seed))
        if not candidates(m, FEAS):
            continue
        models[seed] = m
        bases[seed] = X.solve(m)
    results = spx.engine(driver, models)
    failures = [0]
    tally = {}

    def fail(seed, name, why):
        failures[0] += 1
        if failures[0] <= 12:
            print("FAIL seed %d set %s: %s" % (seed, name, why))
            spx.show(models[seed])

    points = {}
    for seed, m in models.items():
        block = results.get(seed)
        if block is None:
            continue
        judge(seed, m, bases[seed], block, tally, fail)
        q = []
        for res in block:
            if res["model"] is None:
                continue
            r = X.solve(res["model"])
            if r[0] == "optimal":
                q.append((res["set"], r[2]))
        points[seed] = {"Q": q, "P": [bases[seed][2]] if bases[seed][0] == "optimal" else []}
    second = spx.engine(driver, models, points=points)
    post = crushed = 0
    for seed, m in models.items():
        base = bases[seed]
        for res in second.get(seed) or []:
            for x in res["ps"]:
                post += 1
                if not X.feasible(m, x, TOL):
                    fail(seed, res["set"], "postsolved point %s is infeasible (violation %g)" % ([float(v) for v in x], float(spx.violation(m, x))))
            if base[0] != "optimal" or res["model"] is None:
                continue
            for z in res["cr"]:
                crushed += 1
                if not X.feasible(res["model"], z, TOL):
                    fail(seed, res["set"], "crushed optimal point is infeasible in the reduced model (violation %g)" % float(spx.violation(res["model"], z)))
                    continue
                value = X.objective(res["model"], z)
                if value > base[1] + TOL * (1 + abs(base[1])):
                    fail(seed, res["set"], "crushed objective %s above %s" % (float(value), float(base[1])))
                elif res["dual"] == 0 and not close(value, base[1]):
                    fail(seed, res["set"], "crushed objective %s differs from %s without a dual finding" % (float(value), float(base[1])))
    print("models with a candidate %d of %d failures %d postsolved points %d crushed points %d" % (len(models), count, failures[0], post, crushed))
    for name in sorted(tally):
        print("  %-8s %s" % (name, tally[name]))


# ---- perturb ----


def perturb(driver, first, count):
    deltas = [F(float(v)) for v in (1e-12, 1e-9, 1e-7, 3e-7)]
    models, bases, relaxed = {}, {}, {}
    idx = 0
    for seed in range(first, first + count):
        rng = random.Random(seed)
        m = generate(rng)
        cands = [c for c in candidates(m) if any(not m["cols"][j][2] for j, _, _ in c[2])]
        if not cands:
            continue
        r, p, aliases = cands[0]
        cont = [j for j, _, _ in aliases if not m["cols"][j][2]]
        for _ in range(4):
            v = X.copy_model(m)
            what = rng.randrange(4)
            d = rng.choice(deltas) * rng.choice([1, -1])
            j = rng.choice(cont)
            if what in (0, 3):
                v["rows"][r][1] = spx.d(v["rows"][r][1] + d)
                v["rows"][r][2] = v["rows"][r][1]
            if what in (1, 3):
                v["cols"][j][0] = spx.d(v["cols"][j][0] + d)
            if what == 2:
                v["cols"][j][1] = spx.d(v["cols"][j][1] + d)
            if v["cols"][j][0] >= v["cols"][j][1]:
                continue
            # Another row that holds the column with a large coefficient, written so that bound
            # propagation of one row does not give the bound: two rows over the column and a
            # new continuous column z.
            c = F(rng.choice([1, 1000, 10**6]))
            mid = spx.d((v["cols"][j][0] + v["cols"][j][1]) / 2 + rng.choice([F(0), d, -d]))
            z = len(v["cols"])
            v["cols"].append([F(-8), F(8), False, F(rng.randint(-1, 1))])
            if rng.random() < 0.5:
                v["rows"].append([{j: c, z: c}, None, spx.d(c * mid)])
                v["rows"].append([{j: c, z: -c}, None, spx.d(c * mid)])
            else:
                v["rows"].append([{j: c, z: c}, spx.d(c * mid), None])
                v["rows"].append([{j: c, z: -c}, spx.d(c * mid), None])
            models[idx] = v
            bases[idx] = X.solve(v)
            relaxed[idx] = X.solve(spx.relaxed(v, 2 * FEAS))
            idx += 1
    results = spx.engine(driver, models)
    failures = [0]
    tally = {}

    def fail(seed, name, why):
        failures[0] += 1
        if failures[0] <= 12:
            print("FAIL model %d set %s: %s" % (seed, name, why))
            spx.show(models[seed])

    for k, m in models.items():
        block = results.get(k)
        if block is None:
            continue
        judge(k, m, bases[k], block, tally, fail, relaxed[k])
    print("perturbed models %d failures %d" % (len(models), failures[0]))
    for name in sorted(tally):
        print("  %-8s %s" % (name, tally[name]))


def main():
    mode = sys.argv[1]
    if mode == "byhand":
        byhand(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "engine":
        engine(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "perturb":
        perturb(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))


main()
