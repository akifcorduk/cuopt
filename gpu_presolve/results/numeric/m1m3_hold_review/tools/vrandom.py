#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own driver of gprs_ident random: two builds side by side, line by line.

  vrandom.py <out dir> <first seed> <seeds per profile> <ident a> "<args a>" <ident b> "<args b>"
             [--flags "plain,--singletons,--columns,--probing"] [--modes default,primal]

Runs both tools with --verbose (one line per result) for every mode and profile option, two
processes at a time, and prints per run the lines and the lines that differ, then the sums.
The outputs are deleted after the comparison unless they differ.
"""

import os
import subprocess
import sys


def main():
    out, first, count = sys.argv[1], sys.argv[2], sys.argv[3]
    a, args_a, b, args_b = (
        sys.argv[4],
        sys.argv[5].split(),
        sys.argv[6],
        sys.argv[7].split(),
    )
    rest = sys.argv[8:]
    flags = ["plain", "--singletons", "--columns", "--probing"]
    modes = ["default", "primal"]
    while rest:
        if rest[0] == "--flags":
            flags = rest[1].split(",")
        elif rest[0] == "--modes":
            modes = rest[1].split(",")
        rest = rest[2:]
    os.makedirs(out, exist_ok=True)
    total, differ_total = 0, 0
    for mode in modes:
        for flag in flags:
            tag = "%s_%s" % (mode, flag.strip("-") or "plain")
            cmd = ["random", first, count, mode, "--verbose"] + (
                [] if flag == "plain" else [flag]
            )
            pa, pb = (
                os.path.join(out, "a_%s.txt" % tag),
                os.path.join(out, "b_%s.txt" % tag),
            )
            with open(pa, "w") as fa, open(pb, "w") as fb:
                ea = open(pa + ".err", "w")
                eb = open(pb + ".err", "w")
                qa = subprocess.Popen([a] + cmd + args_a, stdout=fa, stderr=ea)
                if os.environ.get("VR_SERIAL"):
                    qa.wait()  # one process at a time
                qb = subprocess.Popen([b] + cmd + args_b, stdout=fb, stderr=eb)
                ca, cb = qa.wait(), qb.wait()
                ea.close()
                eb.close()
            lines, differ = 0, 0
            with open(pa) as fa, open(pb) as fb:
                la, lb = fa.readlines(), fb.readlines()
            lines = len(la)
            if len(la) != len(lb):
                differ = abs(len(la) - len(lb)) + sum(
                    1 for x, y in zip(la, lb) if x != y
                )
            else:
                differ = sum(1 for x, y in zip(la, lb) if x != y)
            err_a = open(pa + ".err").read().strip().replace("\n", " ")
            err_b = open(pb + ".err").read().strip().replace("\n", " ")
            print(
                "%s: lines %d | %d, differing %d, exit %d | %d, stderr a: %s; b: %s"
                % (
                    tag,
                    len(la),
                    len(lb),
                    differ,
                    ca,
                    cb,
                    err_a or "-",
                    err_b or "-",
                )
            )
            sys.stdout.flush()
            total += lines
            differ_total += differ
            if differ == 0:
                os.remove(pa)
                os.remove(pb)
    print("sum: lines %d, differing %d" % (total, differ_total))
    return 1 if differ_total else 0


sys.exit(main())
