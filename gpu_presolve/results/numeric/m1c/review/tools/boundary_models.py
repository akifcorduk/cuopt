# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Models at the edges of the exact shift, each judged in rationals.

Usage: boundary_models.py <subdrv>

T: t (x0 + x1) + s {=, >=, <=} side and E: e (x0 + x1) = rhs with x0 free, x1
binary and the singleton column s integer in [-1, 1], under the parallel
rows alone in both positions of options_t::subtraction_shift. Per model:
whether the subtraction was made, the kept sides of the two positions as hex
floats, and the exact side side - rhs * t / e rounded once (Python
fractions). "same" says that the exact position gives that double.
"""

import subprocess
import sys
from fractions import Fraction as F

INF = float("inf")


def hx(v):
    """Return a double as the driver reads it."""
    return "inf" if v == INF else "-inf" if v == -INF else float(v).hex()


def num(word):
    """Return the double of a word of the driver or of float.hex()."""
    return (
        INF
        if word == "inf"
        else -INF
        if word == "-inf"
        else float.fromhex(word)
    )


def main():
    """Run the models and print the table."""
    drv = sys.argv[1]
    tiny = 2.0**-1070
    cases = [
        # name, t, e, rhs, lower, upper
        (
            "subnormal sides, quotient a double",
            2.0,
            3.0,
            3 * tiny,
            2 * tiny,
            2 * tiny,
        ),
        ("subnormal rhs, quotient no double", 2.0, 3.0, 2.0**-1040, 0.0, 0.0),
        ("product underflows to 0", 1.0, 3.0, 2.0**-1074, 0.25, 0.25),
        ("smallest double, factor 1", 3.0, 3.0, 2.0**-1074, 0.25, 0.25),
        ("just below the limit", 2.0, 3.0, 99999999.0, 66666666.0, 66666666.0),
        ("at the limit", 2.0, 3.0, 100000000.0, 66666667.0, 66666667.0),
        ("above the limit", 2.0, 3.0, 100000002.0, 66666668.0, 66666668.0),
        ("far above the limit", 2.0, 3.0, 1e300, 1.0, 1.0),
        ("equation side 0", 2.0, 3.0, 0.0, -1.0, 0.5),
        ("lower side infinite", 2.0, 3.0, 30000001.0, -INF, 20000001.0),
        ("upper side infinite", 2.0, 3.0, 30000001.0, 20000001.0, INF),
        ("target an equation", 14.0, 41.0, 82000001.0, 28000000.0, 28000000.0),
        ("a range", 14.0, 41.0, 82000001.0, 28000000.0, 28000001.5),
        ("factor 1", 7.0, 7.0, 30000001.3, 5.0, 6.0),
        ("factor -1", -7.0, 7.0, 30000001.3, 5.0, 6.0),
        ("factor 2^-40", 3.0 * 2.0**-40, 3.0, 30000001.3, 5.0, 6.0),
        (
            "exponents far apart, 1 : 999999937",
            1.0,
            999999937.0,
            99999993.7,
            0.1,
            0.1,
        ),
        (
            "exponents far apart, 2^-60 : 3",
            2.0**-60,
            3.0,
            99999999.0,
            1e-10,
            1e-10,
        ),
        (
            "53 bits, ratio 2 : 3",
            2.0 * 2251799813685333.0,
            3.0 * 2251799813685333.0,
            99999999.123456789,
            1.0,
            2.0,
        ),
        (
            "53 bits in all three",
            float.fromhex("0x1.b6db6db6db6dbp+20"),
            float.fromhex("0x1.fffffffffffffp+20"),
            float.fromhex("0x1.7d783ffffffffp+26"),
            float.fromhex("0x1.46fd2a1c9e3b7p+26"),
            float.fromhex("0x1.46fd2a1c9e3b7p+26"),
        ),
    ]
    models = []
    for k, (_, t, e, rhs, lower, upper) in enumerate(cases):
        models.append(
            "\n".join(
                [
                    "M c%d 3 2" % k,
                    "C -inf inf 0 0",
                    "C 0 1 1 0",
                    "C -1 1 1 0",
                    "R %s %s 3 0 %s 1 %s 2 1"
                    % (hx(lower), hx(upper), hx(t), hx(t)),
                    "R %s %s 2 0 %s 1 %s" % (hx(rhs), hx(rhs), hx(e), hx(e)),
                    "E",
                ]
            )
        )
    out = subprocess.run(
        [drv, "e=only:parallel_rows,exact", "f=only:parallel_rows,factor"],
        input="\n".join(models) + "\n",
        capture_output=True,
        text=True,
    ).stdout
    res = {}
    cur = None
    for line in out.splitlines():
        w = line.split()
        if w[0] == "RES":
            cur = {"adds": int(w[5]), "shifted": int(w[7]), "row": None}
            res[(w[1], w[2])] = cur
        elif w[0] == "RR" and w[1] == "0":
            cur["row"] = (w[2], w[3])
    for k, (name, t, e, rhs, lower, upper) in enumerate(cases):
        re_, rf = res[("c%d" % k, "e")], res[("c%d" % k, "f")]
        if not re_["adds"]:
            print(
                "%-38s no subtraction in exact; in factor: %s"
                % (name, "none" if not rf["adds"] else "MADE")
            )
            continue
        want = []
        for side in (lower, upper):
            if side in (INF, -INF):
                want.append(hx(side))
            else:
                want.append(float(F(side) - F(rhs) * F(t) / F(e)).hex())
        same = all(num(a) == num(b) for a, b in zip(want, re_["row"]))
        print(
            "%-38s made, shifted %d | exact %s %s | factor %s %s | rational %s %s | %s"
            % (
                name,
                re_["shifted"],
                re_["row"][0],
                re_["row"][1],
                rf["row"][0],
                rf["row"][1],
                want[0],
                want[1],
                "same" if same else "OTHER",
            )
        )


if __name__ == "__main__":
    main()
