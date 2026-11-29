# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The kept side of a subtraction against rationals (review of step M1c).

Usage: exact_sides.py <subdrv> <seed> <models> <out prefix> [family|all
                      [<words>]]

Random models with an equation E and one or two rows T that are parallel to
E up to singleton columns, through the review driver (subdrv.cpp) with the
parallel rows alone, in the positions exact and factor of
options_t::subtraction_shift. For every subtraction that the engine made
(its record names the two rows) the sides of the kept row are recomputed
with Python fractions from the doubles of the model:

    side(T) - (side(E) - fixed terms of E) * t / e - fixed terms of T

with t and e the coefficients of the two rows in their smallest core column
and the fixed terms those of the columns with equal bounds that the reduced
row no longer holds. A line of the table is a family, whether the model has
a fixed column, and whether the shift, (side(E) - fixed terms) * t / e, is
a double. The engine's side is compared with that value rounded
once (Fraction.__float__). Nothing here is taken from the implementation.

<words> are added to both option sets (subdrv.cpp): norebuild keeps the
terms of fixed columns in their rows until the subtraction has been made,
rebuild0 moves them into the sides before it.

Families (the fifth argument restricts the run to one):
  multiple   integer rows, T an exact multiple of E plus an offset
  nodouble   the side of E one off (and more): the quotient is no double
  rounded    the side of T is the rounded quotient (the data of a modeller
             who multiplied in doubles): the exact kept side is a rounding
  fixed      a column with equal bounds in both rows (a fixed core column)
  fixed_one  a fixed column in E alone or in T alone
  factors    row factors up to 1e9, sides up to the limit of the step
  scaled     rows times powers of two: exponents of t and e far apart
  bits53     core coefficients of 53 significant bits in an exact ratio
  limit      sides within 1000 of 1e8 and above it (refused: counted)
  tiny       sides of 2^-1040 and less; one of 0; underflowing products
  unit       factors of exactly 1, -1 and powers of two
"""

import math
import random
import subprocess
import sys
from fractions import Fraction as Fr

INF = float("inf")
FAMILIES = [
    "multiple",
    "nodouble",
    "rounded",
    "fixed",
    "fixed_one",
    "factors",
    "scaled",
    "bits53",
    "limit",
    "tiny",
    "unit",
]
RATIOS = [
    (2, 3),
    (14, 41),
    (28, 82),
    (3, 7),
    (5, 11),
    (1, 3),
    (2, 7),
    (3, 5),
    (5, 6),
    (7, 9),
    (10, 13),
    (6, 7),
    (9, 10),
    (11, 13),
    (5, 7),
    (4, 6),
    (1, 7),
    (1, 10),
    (3, 10),
    (7, 10),
    (1, 100),
    (99, 100),
]
LARGE = [
    99991,
    262144,
    524288,
    786433,
    999983,
    999999,
    1000003,
    1048576,
    1234567,
    2097151,
    3000017,
    4166666,
    99999989,
    123456789,
    999999937,
]
SINGLE_VALUES = [
    1.0,
    2.0,
    3.0,
    -1.0,
    0.999,
    1.001,
    0.751,
    1.251,
    1023 / 512,
    513 / 512,
    0.1,
    1e-3,
    1e3,
    0.5,
    -0.999,
    7.0,
]
FIXED_VALUES = [
    0.1,
    0.2,
    0.3,
    0.7,
    1.1,
    2.5,
    1 / 3,
    0.001,
    1.0,
    -2.0,
    3.0,
    1e-9,
    123.456,
    1e5 + 0.1,
    0.5,
    2**-29,
]


def hx(v):
    """Return a double as the driver reads it."""
    if v == INF:
        return "inf"
    if v == -INF:
        return "-inf"
    return float(v).hex()


def is_double(q):
    """Return whether a rational is a double."""
    try:
        return Fr(float(q)) == q
    except OverflowError:
        return False


def rn(q):
    """Return the nearest double of a rational."""
    return float(q)


def pick_pair(rng, family):
    """Return the row factors (t, e) with |t| <= |e| as doubles."""
    if family == "unit":
        e = float(rng.choice([1, 3, 7, 999999, 12345]))
        t = e * rng.choice([1.0, -1.0, 0.5, -0.25, 2.0**-10, 2.0**-40])
        return t, e
    if family == "factors":
        e = rng.choice(LARGE + [rng.randrange(2, 10**9) for _ in range(6)])
        t = rng.choice(
            [
                rng.randrange(1, e + 1),
                rng.choice(LARGE),
                rng.randrange(1, 1000),
            ]
        )
        if t > e:
            t, e = e, t
        return float(t), float(e)
    kind = rng.randrange(10)
    if kind < 5:
        t, e = rng.choice(RATIOS)
    elif kind < 8:
        e = rng.choice(LARGE[:12])
        t = rng.choice(
            [
                rng.choice(LARGE[:12]),
                rng.randrange(1, e + 1),
                rng.choice([3, 7, 11, 100, 1000, 12345, 65537]),
            ]
        )
        if t > e:
            t, e = e, t
    else:
        e = rng.randrange(2, 5000000)
        t = rng.randrange(1, e + 1)
    if rng.random() < 0.3:
        t = -t
    if rng.random() < 0.2:
        e = -e
    return float(t), float(e)


def make(rng, family):
    """Return one model: columns, rows and what the check needs."""
    cols = []  # (lower, upper, integer, cost)
    t, e = pick_pair(rng, family)
    ncore = rng.choice([2, 2, 2, 3])
    core_a = [
        float(rng.choice([1, 2, 3, 5, -1, -2, -3, 7])) for _ in range(ncore)
    ]
    if family == "bits53":
        # e_k = q * m_k and t_k = p * m_k with m_k of about 50 bits.
        p, q = rng.choice(RATIOS)
        top = (1 << 53) // q
        core_m = [rng.randrange(top // 2, top) for _ in range(ncore)]
        t_core = [float(p * m) for m in core_m]
        e_core = [float(q * m) for m in core_m]
        down = 2.0 ** -rng.randrange(30, 52)
        t_core = [v * down for v in t_core]
        e_core = [v * down for v in e_core]
    else:
        t_core = [t * a for a in core_a]
        e_core = [e * a for a in core_a]
    if family == "scaled":
        up = 2.0 ** rng.randrange(-60, 1)
        t_core = [v * up for v in t_core]
        if rng.random() < 0.5:
            down = 2.0 ** rng.randrange(-30, 31)
            t_core = [v * down for v in t_core]
            e_core = [v * down for v in e_core]
    # x0 free; the other core columns integer with small bounds.
    cols.append((-INF, INF, 0, 0.0))
    for _ in range(ncore - 1):
        lower = rng.randrange(-3, 4)
        cols.append(
            (
                float(lower),
                float(lower + rng.randrange(1, 3)),
                1,
                float(rng.randrange(-3, 4)),
            )
        )
    core = list(range(ncore))
    # The size of the side of E.
    e_first = abs(e_core[0])
    if family == "tiny":
        side_e = rng.choice(
            [
                0.0,
                2.0**-1074,
                3 * 2.0**-1070,
                2.0**-1040,
                2.0**-1022 * 1.5,
                float(rng.randrange(1, 99)) * 2.0**-1000,
                2.0**-600 * 3,
            ]
        )
        if rng.random() < 0.5:
            side_e = -side_e
    elif family == "limit":
        side_e = float(100000000 + rng.randrange(-1000, 1001))
        if rng.random() < 0.3:
            side_e += rng.random()
    else:
        most = max(1, int(99990000 // max(1.0, e_first)))
        b = rng.randrange(1, most + 1)
        if rng.random() < 0.4:
            b = max(1, most - rng.randrange(0, 50))
        if rng.random() < 0.5:
            b = -b
        side_e = e_core[0] * b
        if family in ("nodouble", "rounded") or (
            family in ("factors", "bits53", "scaled") and rng.random() < 0.5
        ):
            side_e += rng.choice(
                [1.0, -1.0, 0.5, 7.0, rng.random(), 1e-3, 0.1]
            )
    quotient = Fr(side_e) * Fr(t_core[0]) / Fr(e_core[0])
    rows = []
    # Fixed columns.
    fixed = {}
    e_row = {k: e_core[k] for k in core}
    targets = []
    ntargets = 2 if rng.random() < 0.2 else 1
    target_rows = [{k: t_core[k] for k in core} for _ in range(ntargets)]
    if ntargets == 2:
        # The second target in another ratio.
        m = rng.choice([1.0, -1.0, 0.5, 2.0**-3])
        target_rows[1] = {k: t_core[k] * m for k in core}
    if family in ("fixed", "fixed_one"):
        for _ in range(rng.choice([1, 1, 2])):
            v = rng.choice(FIXED_VALUES)
            j = len(cols)
            integer = 1 if v == math.floor(v) and rng.random() < 0.5 else 0
            cols.append((v, v, integer, float(rng.randrange(-2, 3))))
            fixed[j] = v
            a = float(rng.choice([1, 2, 3, 5, -1, 7]))
            where = "both" if family == "fixed" else rng.choice(["e", "t"])
            if where in ("both", "e"):
                e_row[j] = e * a if rng.random() < 0.7 else a * 0.3
            if where in ("both", "t"):
                for row in target_rows:
                    row[j] = t * a if rng.random() < 0.7 else a * 1.7
    # E may hold a singleton column when the factor is 1 or -1.
    if (
        abs(t_core[0]) == abs(e_core[0])
        and ntargets == 1
        and rng.random() < 0.5
    ):
        j = len(cols)
        cols.append((-1.0, 2.0, 1, 1.0))
        e_row[j] = rng.choice([1.0, 3.0, 0.999, -2.0])
    for q, row in enumerate(target_rows):
        nsingles = rng.randrange(1, 5)
        for _ in range(nsingles):
            j = len(cols)
            integer = 0 if rng.random() < 0.15 else 1
            lower = float(rng.randrange(-3, 1))
            cols.append(
                (
                    lower,
                    lower + rng.randrange(1, 4),
                    integer,
                    float(rng.randrange(-3, 4)),
                )
            )
            row[j] = rng.choice(SINGLE_VALUES)
        ratio = Fr(row[core[0]]) / Fr(e_core[0])
        exact = Fr(side_e) * ratio
        # The offset of the sides from the multiple of the side of E.
        kind = rng.randrange(10)
        if family == "rounded":
            base = Fr(rn(exact))
        elif is_double(exact):
            base = exact
        else:
            base = (
                Fr(rn(exact)) if rng.random() < 0.5 else Fr(math.floor(exact))
            )
        if family == "tiny":
            offset = rng.choice(
                [
                    0.0,
                    2.0**-1074,
                    -(2.0**-1050),
                    1.0,
                    2.0**-1040,
                    -3 * 2.0**-1040,
                    0.25,
                ]
            )
        elif kind < 4:
            offset = 0.0
        elif kind < 6:
            offset = float(rng.randrange(-3, 4))
        elif kind < 7:
            offset = rng.choice([1e-9, -1e-9, 2.0**-30, 1e-7, 0.001, 0.999])
        elif kind < 8:
            offset = float(rng.randrange(-(10**8), 10**8))
        else:
            offset = (rng.random() - 0.5) * 10.0 ** rng.randrange(-12, 9)
        at = rn(base + Fr(offset))
        form = rng.randrange(10)
        width = rng.choice([0.5, 1.0, 2.0, 1e-7, 1e6, 3.0])
        if form < 4:
            lower = upper = at
        elif form < 6:
            lower, upper = at, INF
        elif form < 8:
            lower, upper = -INF, at
        else:
            lower, upper = at, rn(Fr(at) + Fr(width))
        targets.append(q)
        rows.append((lower, upper, row))
    rows.append((side_e, side_e, e_row))
    order = list(range(len(rows)))
    rng.shuffle(order)
    rows = [rows[k] for k in order]
    equation = order.index(len(order) - 1)
    return {
        "cols": cols,
        "rows": rows,
        "equation": equation,
        "core": core,
        "fixed": fixed,
        "family": family,
        "quotient_double": is_double(quotient),
    }


def text(m, name):
    """Return the model as the driver reads it."""
    out = ["M %s %d %d" % (name, len(m["cols"]), len(m["rows"]))]
    for lower, upper, integer, cost in m["cols"]:
        out.append("C %s %s %d %s" % (hx(lower), hx(upper), integer, hx(cost)))
    for lower, upper, row in m["rows"]:
        entries = " ".join("%d %s" % (j, hx(row[j])) for j in sorted(row))
        out.append("R %s %s %d %s" % (hx(lower), hx(upper), len(row), entries))
    out.append("E")
    return "\n".join(out)


def parse(out):
    """Return the results of the driver by (model, set)."""
    results = {}
    cur = None
    for line in out.splitlines():
        w = line.split()
        if w[0] == "RES":
            cur = {
                "status": w[3],
                "adds": [],
                "rows": {},
                "shifted": int(w[7]),
            }
            results[(w[1], w[2])] = cur
        elif w[0] == "A":
            cur["adds"].append((int(w[1]), int(w[2]), float.fromhex(w[3])))
        elif w[0] == "RR":
            n = int(w[4])
            entries = {int(w[5 + 2 * k]): num(w[6 + 2 * k]) for k in range(n)}
            cur["rows"][int(w[1])] = (num(w[2]), num(w[3]), entries)
    return results


def num(word):
    """Return a number of the driver's output."""
    if word == "inf":
        return INF
    if word == "-inf":
        return -INF
    return float.fromhex(word)


def expected(m, target, equation, kept_entries):
    """Return the exact kept sides of a target as rationals (or None)."""
    lower, upper, row = m["rows"][target]
    e_lower, e_upper, e_row = m["rows"][equation]
    first = min(m["core"])
    rhs = Fr(e_upper) - sum(
        Fr(e_row[j]) * Fr(v) for j, v in m["fixed"].items() if j in e_row
    )
    shift = rhs * Fr(row[first]) / Fr(e_row[first])
    gone = sum(
        Fr(row[j]) * Fr(v)
        for j, v in m["fixed"].items()
        if j in row and j not in kept_entries
    )
    lo = None if lower == -INF else Fr(lower) - shift - gone
    hi = None if upper == INF else Fr(upper) - shift - gone
    # In two steps, as the engine has to with one double for a side while
    # the fixed terms of the target are entries of its row: the shift
    # rounded once, then the fixed terms rounded once at the extraction.
    lo2 = None if lower == -INF else rn(Fr(rn(Fr(lower) - shift)) - gone)
    hi2 = None if upper == INF else rn(Fr(rn(Fr(upper) - shift)) - gone)
    return lo, hi, shift, lo2, hi2


def ulps(got, want):
    """Return |got - want| in steps of want (a double), as a float."""
    if got == want:
        return 0.0
    step = math.ulp(want) if want != 0.0 else 5e-324
    steps = abs(Fr(got) - Fr(want)) / Fr(step)
    return float(steps) if steps < 10**300 else 1e300


def main():
    """Run the models and print the table."""
    drv, seed, count, prefix = (
        sys.argv[1],
        int(sys.argv[2]),
        int(sys.argv[3]),
        sys.argv[4],
    )
    only = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "all" else None
    words = "," + sys.argv[6] if len(sys.argv) > 6 else ""
    rng = random.Random(seed)
    table = {}
    worst = []
    made = refused = other_role = 0
    worse_than_factor = 0
    batch = 4000
    index = 0
    while index < count:
        models = {}
        for _ in range(min(batch, count - index)):
            family = only or FAMILIES[index % len(FAMILIES)]
            models["m%d" % index] = make(rng, family)
            index += 1
        src = "\n".join(text(m, name) for name, m in models.items()) + "\n"
        out = subprocess.run(
            [
                drv,
                "pe=only:parallel_rows,exact" + words,
                "pf=only:parallel_rows,factor" + words,
            ],
            input=src,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        results = parse(out)
        for name, m in models.items():
            re_, rf = results[(name, "pe")], results[(name, "pf")]
            if [a[:2] for a in re_["adds"]] != [a[:2] for a in rf["adds"]]:
                print("OTHER SUBTRACTIONS in the two positions:", name, seed)
            if not re_["adds"]:
                refused += 1
            for target, equation, factor in re_["adds"]:
                if target not in re_["rows"]:
                    print("UNEXPECTED record", name, target, equation)
                    continue
                made += 1
                other_role += equation != m["equation"]
                lower, upper, entries = re_["rows"][target]
                f_lower, f_upper, _ = rf["rows"][target]
                lo, hi, shift, lo2, hi2 = expected(
                    m, target, equation, entries
                )
                key = (
                    m["family"],
                    "fixed" if m["fixed"] else "free",
                    "double" if is_double(shift) else "nodouble",
                )
                row = table.setdefault(
                    key,
                    {
                        "sides": 0,
                        "exact": 0,
                        "one": 0,
                        "more": 0,
                        "max_abs": 0.0,
                        "max_rel": 0.0,
                        "factor_exact": 0,
                        "worse": 0,
                        "max_ulps": 0.0,
                        "two_step": 0,
                        "max_abs2": 0.0,
                    },
                )
                for got, got_f, want, want2 in (
                    (lower, f_lower, lo, lo2),
                    (upper, f_upper, hi, hi2),
                ):
                    if want is None:
                        if got not in (INF, -INF):
                            print("FINITE for an infinite side", name)
                        continue
                    want_d = rn(want)
                    row["sides"] += 1
                    row["two_step"] += got == want2
                    if got != want2:
                        row["max_abs2"] = max(
                            row["max_abs2"], float(abs(Fr(got) - Fr(want2)))
                        )
                    row["factor_exact"] += got_f == want_d
                    off = abs(Fr(got) - want)
                    off_f = abs(Fr(got_f) - want)
                    if off > off_f:
                        row["worse"] += 1
                        worse_than_factor += 1
                    if got == want_d:
                        row["exact"] += 1
                        continue
                    u = ulps(got, want_d)
                    row["one" if u <= 1.0 else "more"] += 1
                    row["max_ulps"] = max(row["max_ulps"], u)
                    a = float(abs(Fr(got) - Fr(want_d)))
                    row["max_abs"] = max(row["max_abs"], a)
                    if shift != 0:
                        scale = float(abs(shift)) * 2.0**-53
                        if scale > 0.0:
                            row["max_rel"] = max(row["max_rel"], a / scale)
                    worst.append(
                        (
                            a,
                            u,
                            name,
                            m["family"],
                            key[1],
                            key[2],
                            got,
                            want_d,
                            got_f,
                            float(shift),
                        )
                    )
        worst.sort(reverse=True)
        del worst[40:]
    with open(prefix + ".txt", "w") as f:
        f.write("options: the parallel rows alone%s\n" % words)
        f.write(
            "seed %d, %d models, %d subtractions made, %d models without a "
            "subtraction, %d subtractions with a target as the equation\n"
            % (seed, count, made, refused, other_role)
        )
        f.write(
            "family fixed quotient: sides, engine = exact rounded once, "
            "within one step, more than one step (largest in steps), "
            "largest |difference|, largest difference / (2^-53 |shift|), "
            "factor position = exact rounded once, sides where exact "
            "is farther from the rational than factor, engine = the "
            "exact shift rounded once and then the fixed terms of the "
            "target rounded once, largest |difference| from that\n"
        )
        tot = {}
        for key in sorted(table):
            r = table[key]
            f.write(
                "%-9s %-5s %-8s %8d %8d %7d %7d (%.3g) %.3g %.3g %8d %6d %8d %.3g\n"
                % (
                    key[0],
                    key[1],
                    key[2],
                    r["sides"],
                    r["exact"],
                    r["one"],
                    r["more"],
                    r["max_ulps"],
                    r["max_abs"],
                    r["max_rel"],
                    r["factor_exact"],
                    r["worse"],
                    r["two_step"],
                    r["max_abs2"],
                )
            )
            for k in (
                "sides",
                "exact",
                "one",
                "more",
                "factor_exact",
                "worse",
                "two_step",
            ):
                tot[k] = tot.get(k, 0) + r[k]
        f.write(
            "all: sides %(sides)d exact %(exact)d one %(one)d more %(more)d "
            "factor_exact %(factor_exact)d worse %(worse)d two_step "
            "%(two_step)d\n" % tot
        )
        f.write(
            "largest differences: |d|, steps, model, family, fixed, "
            "quotient, engine, exact rounded once, factor position, shift\n"
        )
        for w in worst:
            f.write(
                "%.3g %.3g %s %s %s %s %s %s %s %.17g\n"
                % (
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                    w[4],
                    w[5],
                    w[6].hex(),
                    w[7].hex(),
                    w[8].hex(),
                    w[9],
                )
            )
    print(open(prefix + ".txt").read())


if __name__ == "__main__":
    main()
