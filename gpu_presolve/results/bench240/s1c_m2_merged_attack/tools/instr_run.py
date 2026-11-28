#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""instr_run.py <set: d240|d17> [--primal-only]

The tracing copy of the merged engine (tools/instr_build.sh) on the dumps: for every row that
simple probing takes, whether a parallel record names it as its kept row and whether one of
its two gaps is beyond its error bound (the row then uses the allowance of the forcing test).
Prints the totals and the instances with a taken kept row or a taken row with a gap.
"""

import collections
import glob
import os
import subprocess
import sys

SCRATCH = "/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad"
S = SCRATCH + "/s1c_m2_merge4_attack"
dset = sys.argv[1]
extra = sys.argv[2:]
if dset == "d240":
    dumps = sorted(glob.glob(SCRATCH + "/csr_dumps_bench/*.csr"))
else:
    dumps = sorted(
        glob.glob(
            "/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps/*.csr"
        )
    )
env = dict(os.environ, GPRS_PROBE_TRACE="1")
tot = collections.Counter()
rows = []
for d in dumps:
    name = os.path.basename(d)[:-4]
    r = subprocess.run(
        [S + "/instr/build/gprs_presolve", d] + extra,
        capture_output=True,
        text=True,
        env=env,
    )
    c = collections.Counter()
    worst = 0.0
    for line in r.stderr.split("\n"):
        if not line.startswith("PROBE "):
            continue
        w = line.split()
        kept = w[4] == "1"
        low, high, le, he = (
            float(w[6]),
            float(w[8]),
            float(w[10]),
            float(w[12]),
        )
        gap = abs(low) > le or abs(high) > he
        c["taken"] += 1
        c["kept"] += kept
        c["gap"] += gap
        c["kept and gap"] += kept and gap
        if kept and gap:
            worst = max(worst, abs(low), abs(high))
    tot.update(c)
    tot["instances"] += 1
    tot["instances with a taken row"] += c["taken"] > 0
    if c["kept"] or c["gap"]:
        rows.append((name, dict(c), worst))
print("%s %s: %s" % (dset, " ".join(extra), dict(tot)))
for name, c, worst in rows:
    print(
        "   %-32s %s%s"
        % (
            name,
            c,
            (" largest gap on a kept row %.3g" % worst) if worst else "",
        )
    )
