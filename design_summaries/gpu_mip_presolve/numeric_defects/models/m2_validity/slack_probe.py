"""A family of models around the first wrong reduction of the review, judged exactly.

slack_probe.py <driver> <seeds>

  A:  ap p + a1 x1 + a2 x2 = b        x1 in [0, U1 + k ulp(U1)], x2 in [0, 1], ap = b = a1 U1 + a2
  B1: c x2 + c z <= c (2 - d)         z in [0, 2], d = what A lets x2 sit below 1 at p = 0
  B2: c x2 - c z <= 0
  min p (the mirrored form: bounds [-U1 - k ulp, 0] and [-1, 0], the rows negated, slack at
  the minimum activity).
With p = 0, A needs a1 x1 + a2 x2 = a1 U1 + a2, so x2 >= 1 - d, and B1 + B2 need x2 <= 1 - d/2.
Judged: the reduced optimum is not above the exact optimum of the model (rows of the reduced
model read with 1e-9), in every option set.
"""

import math
import random
import sys
from fractions import Fraction as F

import exactlib as X
import spx


def build(rng):
    U1 = rng.choice([4e5, 1e3, 77.0, 1.0, 3e4])
    a1 = rng.choice([100.0, 1.0, 3.0, 0.5])
    a2 = rng.choice([100.0, 1.0, 0.5, 1e-3])
    k = rng.choice([0, 1, 1, 2, 3, 6, 8, 12])
    c = rng.choice([1.0, 1e3, 1e5, 1e7])
    mirror = rng.random() < 0.5
    ulp = F(math.ulp(U1))
    u1 = F(U1) + k * ulp
    ap = spx.d(F(a1) * F(U1) + F(a2))
    b = ap
    slack = F(a1) * u1 + F(a2) - (b)
    d = slack / F(a2)
    side = spx.d(F(c) * (2 - d))
    if not mirror:
        cols = [[F(0), F(1), True, F(1)], [F(0), u1, False, F(0)], [F(0), F(1), False, F(0)], [F(0), F(2), False, F(0)]]
        rows = [
            [{0: ap, 1: F(a1), 2: F(a2)}, b, b],
            [{2: F(c), 3: F(c)}, None, side],
            [{2: F(c), 3: F(-c)}, None, F(0)],
        ]
    else:
        # x -> -x for x1, x2 and z: the same model with the slack at the minimum activity and a
        # binary with a negative coefficient.
        cols = [[F(0), F(1), True, F(1)], [-u1, F(0), False, F(0)], [F(-1), F(0), False, F(0)], [F(-2), F(0), False, F(0)]]
        rows = [
            [{0: -ap, 1: F(a1), 2: F(a2)}, -b, -b],
            [{2: F(c), 3: F(c)}, -side, None],
            [{2: F(c), 3: F(-c)}, F(0), None],
        ]
    return {"cols": cols, "rows": rows, "offset": F(0)}, (U1, a1, a2, k, c, mirror, float(d))


def main():
    driver, count = sys.argv[1], int(sys.argv[2])
    models, info, bases = {}, {}, {}
    for seed in range(count):
        m, what = build(random.Random(seed))
        models[seed], info[seed] = m, what
        bases[seed] = X.solve(m)
    results = spx.engine(driver, models)
    lost = {}
    lost6 = {}
    fired = {}
    refused = 0
    shown = 0
    for seed, m in models.items():
        base = bases[seed]
        for res in results[seed]:
            name = res["set"]
            fired[name] = fired.get(name, 0) + (res["sp"] > 0)
            if res["model"] is None:
                if base[0] == "optimal":
                    lost[name] = lost.get(name, 0) + 1
                continue
            r6 = X.solve(spx.relaxed(res["model"], F(1, 10**6)))
            if base[0] == "optimal" and (r6[0] != "optimal" or r6[1] > base[1] + F(1, 10**5)):
                lost6[name] = lost6.get(name, 0) + 1
            r = X.solve(spx.relaxed(res["model"], F(1, 10**9)))
            if base[0] == "optimal" and (r[0] != "optimal" or r[1] > base[1] + F(1, 10**7)):
                lost[name] = lost.get(name, 0) + 1
                if shown < 3 and name == "default":
                    shown += 1
                    print("LOST seed %d (U1 %g a1 %g a2 %g k %d c %g mirror %s d %.3g): exact %s reduced %s" % ((seed,) + info[seed] + (base[:2], r[:2])))
    feasible_at_zero = sum(1 for s in bases.values() if s[0] == "optimal" and s[1] == 0)
    print("models %d (exact optimum 0, the point with p = 0, in %d)" % (count, feasible_at_zero))
    for name in sorted(fired):
        print("  %-8s simple probing fired on %d, an exact point lost on %d with the rows of the reduced model read with 1e-9, on %d read with 1e-6" % (name, fired[name], lost.get(name, 0), lost6.get(name, 0)))


main()
