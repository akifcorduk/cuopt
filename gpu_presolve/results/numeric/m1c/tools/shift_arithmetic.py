# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The arithmetic of the exact shift of step M1c, against rationals.

Usage: shift_arithmetic.py <cases> [<seed>]

A copy in Python of exact_shift (src/rules_parallel_rows.cpp) and of the
side less a pair with one rounding (shifted_side and sum_to_odd of
src/state_ops.cpp), run on random inputs and compared with fractions:
  sum      side - hi - lo for triples of every relative size, ties and
           cancellations: is the result the nearest double of the exact
           sum
  shift    the kept side of a subtraction, side - rhs * numerator /
           denominator, by kind of input: is the pair the quotient, is the
           kept side the exact one rounded once, and how often the rounded
           factor of the engine before gives that side
  finite   quotients that are finite binary numbers with denominators of 2
           to 52 bits: is the pair the quotient
Python floats are the doubles of the engine; the fused multiply-add is
computed in fractions and rounded once.
"""

import math
import random
import struct
import sys
from fractions import Fraction as F

INF = float("inf")


def two_sum(a, b):
    """Return fl(a + b) and its error."""
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def two_prod(a, b):
    """Return fl(a * b) and its error."""
    p = a * b
    return p, float(F(a) * F(b) - F(p))


def fma(a, b, c):
    """Return a * b + c with one rounding."""
    return float(F(a) * F(b) + F(c))


def last_bit(x):
    """Return the last bit of the double."""
    return struct.unpack("<Q", struct.pack("<d", x))[0] & 1


def sum_to_odd(a, b):
    """Return a + b rounded to odd."""
    s, e = two_sum(a, b)
    if e == 0.0 or last_bit(s):
        return s
    return math.nextafter(s, INF if e > 0 else -INF)


def side_less_pair(side, hi, lo):
    """Return side - hi - lo with one rounding."""
    high, low = two_sum(-hi, -lo)
    s, e = two_sum(side, high)
    return s + sum_to_odd(e, low)


def exact_shift(rhs, num, den):
    """Return rhs * num / den as a pair of doubles."""
    rm, re = math.frexp(rhs)
    nm, ne = math.frexp(num)
    dm, de = math.frexp(den)
    p, pe = two_prod(rm, nm)
    q = p / dm
    rest = (fma(-q, dm, p) + pe) / dm
    hi = q + rest
    lo = rest - (hi - q)
    e = re + ne - de
    return math.ldexp(hi, e), math.ldexp(lo, e)


def factor_side(side, rhs, num, den):
    """Return the side that the rounded factor leaves."""
    hi, lo = two_prod(num / den, rhs)
    d, e = two_sum(side, -hi)
    return d + (e - lo)


def value(rng, low=-40, high=40, bits=53):
    """Return a random double with that many bits and an exponent in range."""
    m = rng.getrandbits(bits) | (1 << (bits - 1))
    x = math.ldexp(float(m), rng.randint(low, high) - bits)
    return -x if rng.random() < 0.5 else x


def check_sum(n, seed):
    """Check the sum of three with one rounding."""
    rng = random.Random(seed)
    bad = 0
    for k in range(n):
        kind = k % 6
        a = value(rng)
        if kind == 0:
            b, c = value(rng), value(rng)
        elif kind == 1:
            b = -a * (1 + rng.choice([0, 1, -1, 2, 3]) * 2.0**-52)
            c = value(rng, -120, -40)
        elif kind == 2:
            b = math.ldexp(1.0, rng.randint(-60, 60)) * rng.choice([1, -1])
            c = (
                math.ulp(a)
                / 2
                * rng.choice([1, -1])
                * rng.choice([1, 1.5, 0.5])
            )
        elif kind == 3:
            b = value(rng, -40, 40, rng.randint(1, 53))
            c = value(rng, -150, 40, rng.randint(1, 53))
        elif kind == 4:
            b = (a + value(rng)) - a
            c = math.ulp(a + b) / 2 * rng.choice([1, -1])
        else:
            b = -a
            c = value(rng, -300, 300)
        bad += side_less_pair(a, -b, -c) != float(F(a) + F(b) + F(c))
    print(
        "sum: %d triples, %d not the nearest double of the exact sum"
        % (n, bad)
    )
    return bad


KINDS = [
    "random doubles",
    "integer rows, the side the multiple or a small integer off",
    "the quotient a double, any side",
    "small ratios (2/3, 14/41, ...), sides up to 1e8",
    "the denominator a power of two",
    "the denominator divides the right-hand side",
    "sizes of 2^-1000 to 2^-900",
    "the side is fl(fl(n / d) * rhs)",
]


def draw(rng, kind):
    """Return side, rhs, numerator, denominator of one case, or None."""
    if kind == 0:
        return tuple(value(rng) for _ in range(4))
    if kind == 1:
        e, t = rng.randint(1, 5000000), rng.randint(1, 5000000)
        a = rng.choice([-5, -3, -2, -1, 1, 2, 3, 5])
        b = rng.randint(-100, 100)
        side = float(t * b) + rng.choice([0, 0, 0, 1, -1, 7, 0.5])
        return side, float(e * b), float(t * a), float(e * a)
    if kind == 2:
        den = value(rng, -10, 10, rng.randint(1, 53))
        q = value(rng, -20, 20, rng.randint(1, 30))
        num = math.ldexp(1.0, rng.randint(-10, 10)) * rng.choice([1, -1])
        rhs = q * den / num
        if F(rhs) * F(num) != F(q) * F(den):
            return None
        side = rng.choice(
            [q, q, value(rng), q + 1, 0.0, math.nextafter(q, INF)]
        )
        return side, rhs, num, den
    if kind == 3:
        a, b = rng.choice(
            [(2, 3), (14, 41), (28, 82), (3, 7), (5, 11), (1, 3)]
        )
        base = rng.randint(1, 33000000)
        side = float(a * base) + rng.choice(
            [0, 0, 0, 1, -1, 0.999, 1023 / 512]
        )
        return side, float(b * base), float(a), float(b)
    if kind == 4:
        rhs, num = value(rng), value(rng)
        den = math.ldexp(1.0, rng.randint(-20, 20)) * rng.choice([1, -1])
        side = rng.choice([float(F(rhs) * F(num) / F(den)), value(rng), 0.0])
        return side, rhs, num, den
    if kind == 5:
        den = value(rng, -5, 5, rng.randint(2, 26))
        w = value(rng, -5, 30, rng.randint(2, 27))
        rhs = den * w
        if F(rhs) != F(den) * F(w):
            return None
        num = value(rng, -5, 5)
        return (
            rng.choice([float(F(w) * F(num)), 0.0, value(rng)]),
            rhs,
            num,
            den,
        )
    if kind == 6:
        rhs = value(rng, -1000, -900)
        num, den = value(rng), value(rng)
        side = rng.choice(
            [0.0, value(rng, -1000, -900), float(F(rhs) * F(num) / F(den))]
        )
        return side, rhs, num, den
    rhs, num, den = value(rng), value(rng), value(rng)
    if abs(num) > abs(den):
        num, den = den, num
    return (num / den) * rhs, rhs, num, den


def check_shift(n, seed):
    """Check the kept side of a subtraction by kind of input."""
    rng = random.Random(seed)
    rows = [[0] * 8 for _ in KINDS]
    worst = F(0)
    for k in range(n):
        kind = k % len(KINDS)
        case = draw(rng, kind)
        if case is None:
            continue
        side, rhs, num, den = case
        if abs(num) > abs(den):
            num, den = den, num
        q = F(rhs) * F(num) / F(den)
        want = float(F(side) - q)
        hi, lo = exact_shift(rhs, num, den)
        got = side_less_pair(side, hi, lo)
        pair = F(hi) + F(lo)
        finite = q.denominator & (q.denominator - 1) == 0
        row = rows[kind]
        row[0] += 1
        row[1] += F(float(q)) == q
        row[2] += finite
        row[3] += pair == q
        row[4] += finite and pair != q
        row[5] += got == want
        row[6] += F(float(q)) == q and got != want
        row[7] += factor_side(side, rhs, num, den) == want
        if kind != 6 and q != 0:
            worst = max(worst, abs(pair - q) / abs(q))
    print(
        "shift, by kind: cases | quotient a double | quotient a finite binary "
        "number | pair is the quotient | finite and the pair is not | kept "
        "side is the exact one rounded once | quotient a double and it is not "
        "| the side of the rounded factor is"
    )
    for name, row in zip(KINDS, rows):
        print("  %-58s %s" % (name, " | ".join("%7d" % v for v in row)))
    total = [sum(r[i] for r in rows) for i in range(8)]
    print("  %-58s %s" % ("all", " | ".join("%7d" % v for v in total)))
    print(
        "largest distance of the pair from the quotient, relative, without "
        "the tiny sizes: 2^%.2f" % (math.log2(worst) if worst else -math.inf)
    )
    return total[4] + total[6]


def check_finite(n, seed):
    """Check quotients that end, with denominators of many bits."""
    rng = random.Random(seed)
    cases = exact = sides = 0
    for k in range(n):
        bits = rng.randint(2, 52)
        den = float(rng.getrandbits(bits) | (1 << (bits - 1)) | 1)
        wide = rng.randint(1, 53 - bits)
        w = float(rng.getrandbits(wide) | (1 << (wide - 1)))
        rhs = den * w
        num = value(rng, -5, 5, rng.randint(1, 53))
        q = F(rhs) * F(num) / F(den)
        side = rng.choice([float(q), 0.0, value(rng), float(q) + 1.0])
        hi, lo = exact_shift(rhs, num, den)
        cases += 1
        exact += F(hi) + F(lo) == q
        sides += side_less_pair(side, hi, lo) == float(F(side) - q)
    print(
        "finite: %d quotients that end, denominators of 2 to 52 bits: the "
        "pair is the quotient on %d, the kept side the exact one rounded "
        "once on %d" % (cases, exact, sides)
    )
    return cases - exact


def main():
    """Run the three checks and return the exit code."""
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261129
    bad = check_sum(n, seed)
    bad += check_shift(n, seed + 1)
    bad += check_finite(n, seed + 2)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
