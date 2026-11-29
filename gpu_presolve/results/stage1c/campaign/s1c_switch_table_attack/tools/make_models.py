# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writes the model files of ../models (the form "<columns> <rows>" of attack_dump.cpp).

  python3 make_models.py <out dir>

Every number is written as the hexadecimal double that the expression gives. The models:

  slack_bigterm     the first wrong reduction of the validity review of simple probing, as
                    tests/test_columns_probing_review.cpp builds it (small_term_t, k = 6,
                    c = 1e7): (4e7 + 100) p + 100 x1 + 100 x2 = 4e7 + 100, x1 in
                    [0, 4e5 + 6 steps], x2 in [0, 1], and two rows that hold x2 with 1e7.
  slack_errterm     the second one (huge_terms_t): 2 p + x1 + x2 + 1e19 f1 - 1e19 f2 =
                    2 + 5e-13 with f1 = f2 = 1 fixed, and two rows that hold x1 with 5e7.
  keep_larger       r1 = 2^18 r0 over a continuous column without cost of range 9e7 that only
                    the two rows hold (test parallel_larger_row_is_kept_before_a_singleton_
                    column_leaves, the smaller row first).
  scale_range_2p36, scale_range_2p41
                    aimed at alias_scale_limit inf: a probing row 2^26 p + a x + 2^-26 y1 +
                    2^-29 y2 = 2^25 whose continuous column x has the bounds
                    -(R - u) and R - 4 u, R = 2^35 or 2^40, u the rounding step below R, and
                    the coefficient a = 2^25 / R. The range 2 R - 5 u is no double and rounds
                    up by u; the two gaps of the row are zero exactly. The size test of the
                    offset passes (R a = 2^25).
  share_stack_NN    aimed at parallel_tolerance_share above the default: the model stack_c of
                    the catalogue (B6) with its crossing at NN hundredths of the tolerance:
                    2 p + x1 + x2 = 2 and 2 p + x1 + x2 >= 2 + crossing, x1 in
                    [0, 1 - 9.5e-7].
  share_pair_NN     two rows of one size alone: x0 + x1 <= 2 and x0 + x1 >= 2 + crossing,
                    x0 and x1 in [-64, 64], cost 1 on both.
  share_fixed_NN    the same next to fixed terms that leave the kept row: x0 + x1 + 3e7 f1 +
                    0.1 f2 <= 2 + 3e7 + 0.1 with f1 = f2 = 1 fixed, and x0 + x1 >= 2 +
                    crossing.
"""

import math
import os
import sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
INF = float("inf")


def number(v):
    if v == INF:
        return "inf"
    if v == -INF:
        return "-inf"
    return float(v).hex()


def write(name, cols, rows):
    """cols: (lower, upper, type, cost); rows: (lower, upper, {column: value})."""
    with open(os.path.join(out, name + ".txt"), "w") as f:
        f.write("%d %d\n" % (len(cols), len(rows)))
        for lower, upper, kind, cost in cols:
            f.write(
                "%s %s %d %s\n"
                % (number(lower), number(upper), kind, number(cost))
            )
        for lower, upper, entries in rows:
            f.write("%s %s %d" % (number(lower), number(upper), len(entries)))
            for col in sorted(entries):
                f.write(" %d %s" % (col, number(entries[col])))
            f.write("\n")


# slack_bigterm
ulp = math.nextafter(4e5, INF) - 4e5
k, c = 6.0, 1e7
write(
    "slack_bigterm",
    [(0, 1, 1, 1), (0, 4e5 + k * ulp, 0, 0), (0, 1, 0, 0), (0, 2, 0, 0)],
    [
        (4e7 + 100.0, 4e7 + 100.0, {0: 4e7 + 100.0, 1: 100.0, 2: 100.0}),
        (-INF, c * (2.0 - k * ulp), {2: c, 3: c}),
        (-INF, 0.0, {2: c, 3: -c}),
    ],
)

# slack_errterm
g, c, big = 5e-13, 5e7, 1e19
write(
    "slack_errterm",
    [
        (0, 1, 1, -1),
        (0, 1, 0, 0),
        (0, 1, 0, 0),
        (1, 1, 0, 0),
        (1, 1, 0, 0),
        (0, 2, 0, 0),
    ],
    [
        (2.0 + g, 2.0 + g, {0: 2.0, 1: 1.0, 2: 1.0, 3: big, 4: -big}),
        (c * (1.0 + g / 2.0), INF, {1: c, 5: c}),
        (-c, INF, {1: c, 5: -c}),
    ],
)

# keep_larger: columns s (range 9e7, no cost), y, z; rows r0, 2^18 r0, and two that hold y, z.
factor = 262144.0
write(
    "keep_larger",
    [(0, 9e7, 0, 0), (-1e8, 10, 0, 1), (0, 1, 0, 1)],
    [
        (0.1, 5.3, {0: 1.0, 1: 1.0, 2: 1.0}),
        (factor * 0.1, factor * 5.3, {0: factor, 1: factor, 2: factor}),
        (-INF, 100.0, {1: 1.0, 2: 1.0}),
        (-2e8, INF, {1: 1.0, 2: -1.0}),
    ],
)

# scale_range_*: the range of x rounds up by one step of its bounds.
for name, exponent in (("scale_range_2p36", 35), ("scale_range_2p41", 40)):
    size = 2.0**exponent
    step = size - math.nextafter(size, 0.0)
    lower, upper, a = -(size - step), size - 4.0 * step, 2.0**25 / size
    assert upper - lower == 2.0 * size - 4.0 * step  # rounded up by one step
    write(
        name,
        [(0, 1, 1, -1), (lower, upper, 0, 0), (0, 1, 1, 0), (-2, 0, 1, 0)],
        [(2.0**25, 2.0**25, {0: 2.0**26, 1: a, 2: 2.0**-26, 3: 2.0**-29})],
    )

# share_*: crossings in hundredths of the tolerance.
tolerance = 1e-6
for hundredths in (85, 89, 91, 92, 94, 96):
    crossing = hundredths / 100.0 * tolerance
    tag = "%02d" % hundredths
    write(
        "share_stack_" + tag,
        [(0, 1, 1, 1), (0, 1.0 - 9.5e-7, 0, 0.25), (0, 1, 1, 0.125)],
        [
            (2.0, 2.0, {0: 2.0, 1: 1.0, 2: 1.0}),
            (2.0 + crossing, INF, {0: 2.0, 1: 1.0, 2: 1.0}),
        ],
    )
    write(
        "share_pair_" + tag,
        [(-64, 64, 0, 1), (-64, 64, 0, 1)],
        [
            (-INF, 2.0, {0: 1.0, 1: 1.0}),
            (2.0 + crossing, INF, {0: 1.0, 1: 1.0}),
        ],
    )
    write(
        "share_fixed_" + tag,
        [(-64, 64, 0, 1), (-64, 64, 0, 1), (1, 1, 0, 0), (1, 1, 0, 0)],
        [
            (-INF, 2.0 + 3e7 + 0.1, {0: 1.0, 1: 1.0, 2: 3e7, 3: 0.1}),
            (2.0 + crossing, INF, {0: 1.0, 1: 1.0}),
        ],
    )
print(
    "wrote %d models" % len([f for f in os.listdir(out) if f.endswith(".txt")])
)
