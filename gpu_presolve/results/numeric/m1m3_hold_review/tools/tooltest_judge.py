#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tooltest_judge.py <tools/numeric dir>: judge.parse on driver output with the counter lines NS
and GC present, non-zero, and missing; and campaign.guard_pair / totals_text on totals in the
three stored forms. Prints PASS or FAIL per case.
"""

import sys

sys.path.insert(0, sys.argv[1])
import campaign as C  # noqa: E402
import judge as J  # noqa: E402

bad = 0


def check(what, got, want):
    global bad
    ok = got == want
    bad += not ok
    print(
        "%s %s: %r%s"
        % (
            "PASS" if ok else "FAIL",
            what,
            got,
            "" if ok else " (wanted %r)" % (want,),
        )
    )


RES = "RES m0 %s reduced fp 1 dual 0 rounds 2 findings 1 2 3 4 5 6 7 8 9 10 primal 0 enabled 1111111111"
END = "END m0"
# both lines, every counter non-zero
text = "\n".join(
    [
        RES % "default",
        "NS default 1 2 3 4 5 6",
        "GC default band_refused 7",
        END,
    ]
)
r = J.parse(text)["m0"][0]
check("both lines: numeric", r["numeric"], [1, 2, 3, 4, 5, 6])
check("both lines: guards", r["guards"], {"band_refused": 7})
check(
    "the names of the six",
    J.NUMERIC,
    [
        "row_unit_bounds",
        "rows_kept",
        "crossings_row",
        "crossings_propagation",
        "crossings_explicit",
        "rest_sums",
    ],
)
# the driver of M1: no GC line
r = J.parse("\n".join([RES % "default", "NS default 1 2 3 4 5 6", END]))["m0"][
    0
]
check(
    "NS alone: numeric, guards",
    (r["numeric"], r["guards"]),
    ([1, 2, 3, 4, 5, 6], {}),
)
# the driver of M3: no NS line
r = J.parse("\n".join([RES % "default", "GC default band_refused 7", END]))[
    "m0"
][0]
check(
    "GC alone: numeric, guards",
    (r["numeric"], r["guards"]),
    (None, {"band_refused": 7}),
)
# the driver of the base: neither
r = J.parse("\n".join([RES % "default", END]))["m0"][0]
check("neither: numeric, guards", (r["numeric"], r["guards"]), (None, {}))
# two results of one model: the second has no lines and must not inherit
two = J.parse(
    "\n".join(
        [
            RES % "default",
            "NS default 1 2 3 4 5 6",
            "GC default band_refused 7",
            RES % "primal",
            END,
        ]
    )
)["m0"]
check(
    "two results, the second without lines",
    (two[1]["numeric"], two[1]["guards"]),
    (None, {}),
)
# GC in the other order, two guards, a GC line without a guard
r = J.parse(
    "\n".join(
        [
            RES % "default",
            "GC default band_refused 7 take_refused 9",
            "NS default 6 5 4 3 2 1",
            END,
        ]
    )
)["m0"][0]
check(
    "GC before NS, two guards",
    (r["numeric"], r["guards"]),
    ([6, 5, 4, 3, 2, 1], {"band_refused": 7, "take_refused": 9}),
)
r = J.parse("\n".join([RES % "default", "GC default", END]))["m0"][0]
check("GC line without a guard", r["guards"], {})
# an NS line of a later engine with a seventh counter: what the campaign does with it
r = J.parse("\n".join([RES % "default", "NS default 1 2 3 4 5 6 99", END]))[
    "m0"
][0]
print(
    "NOTE an NS line with seven numbers: numeric %r; the campaign zips it with the six names, the "
    "seventh is dropped without a word: %r"
    % (r["numeric"], dict(zip(J.NUMERIC, r["numeric"])))
)

# ---- campaign.py: the three stored forms of "guards"
m1_form = {
    "seed": 1,
    "count": 10,
    "tally": {"exact": 10},
    "kinds": {},
    "planted": {},
    "by_knob": {},
    "guards": {n: [k + 1, 10 * (k + 1)] for k, n in enumerate(J.NUMERIC)},
}
m3_form = {
    "seed": 2,
    "count": 10,
    "tally": {"exact": 10},
    "kinds": {},
    "planted": {},
    "by_knob": {},
    "guards": {"band_refused": 71},
    "guard_results": {"band_refused": 52},
    "guards_by_set": {"default": {"band_refused": 71}},
}
new_form = {
    "seed": 3,
    "count": 10,
    "tally": {"exact": 10},
    "kinds": {},
    "planted": {},
    "by_knob": {},
    "guards": dict({n: [1, 2] for n in J.NUMERIC}, band_refused=[3, 4]),
    "guards_by_set": {
        "default": dict({n: 2 for n in J.NUMERIC}, band_refused=4)
    },
}
old_form = {"seed": 4, "count": 10, "tally": {"exact": 10}, "kinds": {}}
check("guard_pair, M1 form", C.guard_pair(m1_form, "rows_kept"), [2, 20])
check("guard_pair, M3 form", C.guard_pair(m3_form, "band_refused"), [52, 71])
check(
    "guard_pair, merged form", C.guard_pair(new_form, "band_refused"), [3, 4]
)
check(
    "guard_pair, a counter that the totals do not hold",
    C.guard_pair(m3_form, "rows_kept"),
    [0, 0],
)
lines = C.totals_text([m1_form, m3_form, new_form, old_form])
line = [x for x in lines if x.startswith("counters of the numerical repair")][
    0
]
check(
    "totals of the four forms together, the counter line",
    line,
    "counters of the numerical repair, sum (results with one): row_unit_bounds 12 (2), "
    "rows_kept 22 (3), crossings_row 32 (4), crossings_propagation 42 (5), "
    "crossings_explicit 52 (6), rest_sums 62 (7), band_refused 75 (55)",
)
band = [x for x in lines if x.startswith("guard band_refused")][0]
check(
    "the per-set line of band_refused",
    band,
    "guard band_refused: fired 75 times in 55 results; per set: default 75",
)
# the totals of a seed whose probe the exact solver did not decide, in the three stored names
for name in ("handed_probe_not_solved", "probe_limit", "probe_unbounded"):
    item = {
        "seed": 5,
        "count": 10,
        "tally": {"exact": 9, name: 1},
        "kinds": {},
    }
    shown = [
        x
        for x in C.totals_text([item])
        if "not_solved" in x or "probe_" in x.split("\t")[0]
    ]
    check(
        "total prints a probe that was not decided, stored as %s" % name,
        len(shown),
        1,
    )
# by_knob of a file that the campaign of M3 wrote holds the sum of a guard, the merged tool the
# results with one
item = dict(
    m3_form,
    planted={"k2": 5},
    by_knob={"k2": {"exact": 50, "guard:band_refused": 71}},
)
knob = [x for x in C.totals_text([item]) if x.startswith("knob k2")][0]
print(
    "NOTE the knob line of totals in the form of M3 (by_knob holds the sum 71, the results are 52): %s"
    % knob
)
check(
    "the knob line does not call the sum of M3 a number of results",
    "band_refused in 71" in knob,
    False,
)
print("%d cases fail" % bad)
