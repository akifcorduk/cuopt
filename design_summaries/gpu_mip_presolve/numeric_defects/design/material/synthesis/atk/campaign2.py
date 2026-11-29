"""campaign.py <seed> <count> [sets]
Random small models of the class (tolerance-size offsets next to coefficients of unequal size,
integer columns, doubleton equations, singleton rows) through the engine of 897d43eb0 and the
three prototypes, judged by the exact judge of the reproduction step. Writes out/camp_<seed>.json."""
import json, os, random, subprocess, sys
from collections import Counter, defaultdict
from fractions import Fraction as F
import atk_cfg as atk
from atk_cfg import X, J, CONFIGS, run

COEF = [1.0, -1.0, 2.0, -2.0, 0.5, 3.0, 1e3, -1e3, 1e4, 1e-3, -1e-3, 1e-4, 1.0 / 3.0, 8.0, 1e6]
DS = [0.0, 0.0, 3e-7, -3e-7, 6e-7, -6e-7, 9e-7, -9e-7, 1.2e-6, -1.2e-6, 4e-7, -4e-7]

def gen(rng):
    n = rng.choice([2, 3, 3, 4])
    m = rng.choice([1, 2, 2, 3])
    cols, anchor = [], []
    for j in range(n):
        is_int = rng.random() < 0.5
        lo = float(rng.choice([0, 0, 0, -1, 1, 2]))
        width = float(rng.choice([1, 1, 2, 5, 10, 1000]))
        hi = lo + width
        x = float(rng.choice([lo, hi, lo + rng.randint(0, int(min(width, 5)))]))
        if not is_int:
            if rng.random() < 0.3:
                d = rng.choice(DS)
                if rng.random() < 0.5:
                    lo = lo + d if lo + d <= x else lo
                else:
                    hi = hi + d if hi + d >= x else hi
            if rng.random() < 0.15:
                x = min(hi, max(lo, x + 0.5))
        cost = float(rng.choice([-1, 0, 0, 1]))
        cols.append((lo, hi, 1 if is_int else 0, cost))
        anchor.append(x)
    rows = []
    for i in range(m):
        k = rng.choice([1, 2, 2, 2, 3]) if n >= 3 else rng.choice([1, 2, 2])
        idx = rng.sample(range(n), min(k, n))
        ent = {j: rng.choice(COEF) for j in idx}
        act = sum(F(a) * F(anchor[j]) for j, a in ent.items())
        d = rng.choice(DS)
        if rng.random() < 0.4:
            d = d * abs(rng.choice(list(ent.values())))
        side = float(act + F(d))
        kind = rng.random()
        if kind < 0.45:
            rows.append((side, side, ent))
        elif kind < 0.72:
            rows.append((-float("inf"), side, ent))
        else:
            rows.append((side, float("inf"), ent))
    return {"cols": cols, "rows": rows}

def classify(why):
    kinds = set()
    for w in why:
        if w.startswith("a postsolved point"):
            kinds.add("point_off")
        elif "infeasible in exact terms, but the model relaxed" in w:
            kinds.add("verdict_within_tol")
        elif "for a model with" in w:
            kinds.add("status_wrong")
        elif "reduced model infeasible" in w:
            kinds.add("reduced_infeasible")
        elif "no reading within" in w:
            kinds.add("no_reading")
        elif "reduced model unbounded" in w:
            kinds.add("reduced_unbounded")
        else:
            kinds.add("other")
    return sorted(kinds)

def main():
    seed, count = int(sys.argv[1]), int(sys.argv[2])
    sets = sys.argv[3] if len(sys.argv) > 3 else "default"
    rng = random.Random(seed)
    specs, models, bases = [], [], []
    while len(specs) < count:
        s = gen(rng)
        m = atk.build(s)
        base = X.solve(m, node_limit=600)
        if base[0] == "limit":
            continue
        specs.append(s); models.append(m); bases.append(base)
    rels = [X.solve(X.relaxed(m, J.TOL), node_limit=600) for m in models]
    def rows_only(m):
        r = X.copy_model(m)
        for row in r["rows"]:
            if row[1] is not None: row[1] -= J.TOL
            if row[2] is not None: row[2] += J.TOL
        return r
    ros = [None] * len(models)
    def ro(k):
        if ros[k] is None:
            ros[k] = X.solve(rows_only(models[k]), node_limit=600)[0]
        return ros[k]
    tights = [("skipped",)] * len(models)
    tally = {c[0]: Counter() for c in CONFIGS}
    kinds = {c[0]: Counter() for c in CONFIGS}
    wrong = defaultdict(dict)
    for cname, driver, env in CONFIGS:
        lines = []
        for k, m in enumerate(models):
            lines += X.write_tagged("m%d" % k, m) + ["E"]
        p = run(driver, env, lines, sets)
        if p.returncode != 0:
            print(cname, "driver failed in pass 1", p.returncode, p.stderr[-400:])
            tally[cname]["driver_failed"] += 1
            continue
        first = J.parse(p.stdout)
        lines = []
        for k, m in enumerate(models):
            lines += X.write_tagged("m%d" % k, m)
            for res in first.get("m%d" % k) or []:
                res["points"] = []
                if res["model"] is None:
                    continue
                res["red_solved"] = X.solve(res["model"], node_limit=600)
                res["points"] = J.test_points(res["model"], res["red_solved"])
                for _, z in res["points"]:
                    lines.append("Q %s %s" % (res["set"], " ".join(X.hexf(v) for v in z)))
                res["probe"] = None
                if res["red_solved"][0] == "infeasible":
                    pr = X.solve(X.relaxed(res["model"], J.TOL), node_limit=600)
                    res["probe"] = pr
                    if pr[0] == "optimal" and len(res["model"]["cols"]) > 0:
                        lines.append("Q %s %s" % (res["set"], " ".join(X.hexf(v) for v in pr[2])))
            if bases[k][0] == "optimal":
                lines.append("P " + " ".join(X.hexf(F(float(v))) for v in bases[k][2]))
            lines.append("E")
        p2 = run(driver, env, lines, sets)
        second = J.parse(p2.stdout)
        for k, m in enumerate(models):
            crush = [("exact optimal point", [F(float(v)) for v in bases[k][2]])] if bases[k][0] == "optimal" else []
            b1, b2 = first.get("m%d" % k) or [], second.get("m%d" % k) or []
            for r1, r2 in zip(b1, b2):
                r2["red_solved"] = r1.get("red_solved")
                r2["points"] = r1["points"]
                r2["crush_points"] = crush
                handed = None
                if r1.get("probe") is not None:
                    pr = r1["probe"]
                    feas_reading = "rows" if ro(k) == "optimal" else ("all" if rels[k][0] == "optimal" else "none")
                    if pr[0] == "infeasible":
                        handed = "deferred_infeasible_reading_" + feas_reading
                    elif pr[0] == "optimal":
                        if len(r1["model"]["cols"]) > 0 and len(r2["ps"]) == len(r1["points"]) + 1:
                            xp = r2["ps"].pop()
                            rv, ri, cv, cj, iv = X.violations(m, xp)
                            worst = max(rv, cv)
                        else:
                            xp = None
                            worst = F(0)
                        handed = "handed_probe_ok" if worst <= 2 * J.TOL else ("handed_probe_off_gt_2e-6" if worst <= F(1, 10**4) else "handed_probe_off_gt_1e-4")
                    tally[cname][handed] += 1
                o, why_exact, why_wrong = J.judge_result(m, bases[k], rels[k], tights[k], r2)
                if o.get("note"):
                    tally[cname]["not_judged"] += 1
                    continue
                v = "WRONG" if why_wrong else ("tol" if why_exact else "exact")
                tally[cname][v] += 1
                if handed and handed.startswith(("deferred", "handed_probe_off")) and v != "WRONG":
                    wrong[k][cname + ":" + r2["set"]] = {"kinds": [handed], "status": r2["status"], "why": [handed], "row": None, "bound": None}
                if v == "WRONG":
                    ks = classify(why_wrong)
                    if "verdict_within_tol" in ks:
                        ks = [x for x in ks if x != "verdict_within_tol"] + ["verdict_hard" if ro(k) == "optimal" else "verdict_soft"]
                    if "point_off" in ks:
                        w = max(o["worst_row_violation"][0], o["worst_bound_violation"][0])
                        ks.append("point_off_gt_1e-4" if w > 1e-4 else "point_off_le_1e-4")
                    for kk in ks:
                        kinds[cname][kk] += 1
                    wrong[k][cname + ":" + r2["set"]] = {"kinds": ks, "status": r2["status"], "why": why_wrong, "row": o.get("worst_row_violation"), "bound": o.get("worst_bound_violation")}
    print("seed %d, %d models, sets %s" % (seed, count, sets))
    for cname, _, _ in CONFIGS:
        print("  %-10s %s | kinds of WRONG: %s" % (cname, dict(tally[cname]), dict(kinds[cname])))
    out = {"seed": seed, "count": count, "tally": {k: dict(v) for k, v in tally.items()}, "kinds": {k: dict(v) for k, v in kinds.items()},
           "wrong": {str(k): {"spec": specs[k], "exact": J.brief(bases[k]), "relaxed": J.brief(rels[k]), "results": v} for k, v in wrong.items()}}
    json.dump(out, open("out/camp_%d.json" % seed, "w"), indent=1)

if __name__ == "__main__":
    main()
