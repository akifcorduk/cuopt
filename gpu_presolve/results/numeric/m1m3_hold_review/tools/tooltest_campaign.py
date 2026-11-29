#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tooltest_campaign.py <tools/numeric dir> <out dir> <seed> <count> <name>=<gprs_numeric>[@flags] ...

campaign.py run on a small seed with the knobs k1, k2 and k8 (which fire the counters of the
repair) through drivers that print both counter lines, one of them, or none; then the counters
of the totals against sums that are taken here from the raw output of the driver with an own
reading of the lines NS and GC.
"""

import json
import os
import re
import subprocess
import sys

tools, out, seed, count = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    int(sys.argv[4]),
)
sys.path.insert(0, tools)
import campaign as C  # noqa: E402
import exact as X  # noqa: E402

KNOBS = "k1,k2,k8"
SETS = "default,off_row_rules"
NAMES = [
    "row_unit_bounds",
    "rows_kept",
    "crossings_row",
    "crossings_propagation",
    "crossings_explicit",
    "rest_sums",
]
bad = 0
knobs = C.parse_knobs(KNOBS)
lines = []
for k, (spec, m, base, planted) in enumerate(C.models(seed, count, knobs)):
    lines += X.write_tagged("m%d" % k, m) + ["E"]
for arg in sys.argv[5:]:
    name, _, spec = arg.partition("=")
    driver, _, flags = spec.partition("@")
    d = os.path.join(out, name)
    cmd = [
        sys.executable,
        os.path.join(tools, "campaign.py"),
        "run",
        driver,
        str(seed),
        str(count),
        d,
        "--sets",
        SETS,
        "--knobs",
        KNOBS,
    ]
    if flags:
        cmd += ["--flags", flags]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(
            "FAIL %s: campaign.py run exits %d: %s"
            % (name, p.returncode, p.stderr[-300:])
        )
        bad += 1
        continue
    item = json.load(open(os.path.join(d, "seed_%d.json" % seed)))
    raw = subprocess.run(
        [driver, "run", SETS] + flags.split(),
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
    ).stdout
    sums, results, per_set = {}, {}, {}
    ns_lines = gc_lines = res_lines = 0
    for line in raw.splitlines():
        if line.startswith("RES "):
            res_lines += 1
        m = re.match(r"NS (\S+) (.*)", line)
        if m:
            ns_lines += 1
            for n, v in zip(NAMES, m.group(2).split()):
                sums[n] = sums.get(n, 0) + int(v)
                results[n] = results.get(n, 0) + (int(v) > 0)
                per_set.setdefault(m.group(1), {})
                per_set[m.group(1)][n] = per_set[m.group(1)].get(n, 0) + int(v)
        m = re.match(r"GC (\S+) (.*)", line)
        if m:
            gc_lines += 1
            w = m.group(2).split()
            for n, v in zip(w[0::2], w[1::2]):
                sums[n] = sums.get(n, 0) + int(v)
                results[n] = results.get(n, 0) + (int(v) > 0)
                per_set.setdefault(m.group(1), {})
                per_set[m.group(1)][n] = per_set[m.group(1)].get(n, 0) + int(v)
    want = {n: [results[n], sums[n]] for n in sums}
    ok = item["guards"] == want and item.get("guards_by_set", {}) == per_set
    bad += not ok
    print(
        "%s %s: results %d, lines NS %d, GC %d; counters of the totals, results with one and sum: %s%s"
        % (
            "PASS" if ok else "FAIL",
            name,
            res_lines,
            ns_lines,
            gc_lines,
            ", ".join(
                "%s %d %d" % (n, v[0], v[1]) for n, v in item["guards"].items()
            )
            or "none",
            ""
            if ok
            else " | from the raw lines: %s | per set %s against %s"
            % (want, item.get("guards_by_set"), per_set),
        )
    )
    zero = [n for n, v in item["guards"].items() if v[1] == 0]
    if zero:
        print("     counters that stayed 0 in this run: %s" % ", ".join(zero))
    total = subprocess.run(
        [sys.executable, os.path.join(tools, "campaign.py"), "total", d],
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    for line in total:
        if (
            line.startswith("counters of")
            or line.startswith("guard ")
            or line.startswith("knob ")
        ):
            print("     total: %s" % line[:330])
print("%d cases fail" % bad)
