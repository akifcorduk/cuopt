#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""camp_total.py <scratch> [prefix]...: the totals of the campaign runs camp/<prefix>*_<build>*.txt
(the summaries that tools/run_campaign.sh prints), per prefix and build, with every failure
line and every run that did not exit with 0.
"""

import collections
import glob
import os
import re
import sys

S = sys.argv[1]
prefixes = sys.argv[2:] or ["A_", "X_", "Y_", "P_"]


def number_after(line, text):
    m = re.search(re.escape(text) + r" (-?[0-9.e+-]+)", line)
    return float(m.group(1)) if m else 0.0


for prefix in prefixes:
    for build in ["release", "assert"]:
        files = [
            f
            for f in sorted(
                glob.glob(os.path.join(S, "camp", prefix + "*.txt"))
            )
            if ("_" + build) in os.path.basename(f)
        ]
        if not files:
            continue
        t = collections.Counter()
        fails, bad_exit, later = [], [], collections.Counter()
        for f in files:
            for line in open(f, errors="replace"):
                if line.startswith("models "):
                    t["models"] += number_after(line, "models")
                    t["oracle failures"] += number_after(
                        line, "oracle failures"
                    )
                elif line.startswith("structure check:"):
                    t["results with a reduced model"] += number_after(
                        line, "reduced model"
                    )
                    t["structure failed"] += number_after(line, "failed")
                elif line.startswith("crush test:"):
                    t["second presolves"] += number_after(line, "fixed point")
                    t["second changed"] += number_after(line, "changed")
                elif line.startswith("simple probing: results"):
                    t["results with a probing alias"] += number_after(
                        line, "with an alias"
                    )
                elif line.startswith("side points"):
                    t["side results"] += number_after(line, "results")
                    t["side results failed"] += number_after(
                        line, "point that failed"
                    )
                elif line.startswith("accepted points"):
                    t["accepted presolves"] += number_after(line, "presolves")
                    t["accepted infeasible"] += number_after(
                        line, "reported infeasible"
                    )
                    t["accepted rejected"] += number_after(
                        line, "rejected by the reduced model"
                    )
                elif line.startswith("switches: models"):
                    t["results changed by drawn switches"] += number_after(
                        line, "changed"
                    )
                elif line.startswith("later: models"):
                    t["models with a later value"] += number_after(
                        line, "later value"
                    )
                    later["restrictions only"] += number_after(
                        line, "restrictions only"
                    )
                    later["with a measurement value"] += number_after(
                        line, "measurement value"
                    )
                elif line.startswith("later_sides:"):
                    later["sides: restrictions only"] += number_after(
                        line, "restrictions only"
                    )
                    later["sides: with a measurement value"] += number_after(
                        line, "measurement value"
                    )
                    later["sides: no later value"] += number_after(
                        line, "no later value"
                    )
                elif re.match(
                    r"^(FAIL|STRUCTURE-ONLY|MISSED|SECOND|SIDES|ACCEPTED|run_campaign)",
                    line,
                ):
                    fails.append(
                        os.path.basename(f) + ": " + line.strip()[:260]
                    )
                elif (
                    ": exit " in line
                    and " in " in line
                    and not line.rstrip().split(": exit ")[1].startswith("0 ")
                ):
                    bad_exit.append(line.strip()[:200])
        print(
            "%s %s: %d runs | %s"
            % (
                prefix,
                build,
                len(files),
                ", ".join("%s %d" % (k, v) for k, v in t.items()),
            )
        )
        if later:
            print(
                "    later: " + ", ".join("%s %d" % kv for kv in later.items())
            )
        for b in bad_exit:
            print("    not exit 0: " + b)
        for x in fails[:14]:
            print("    " + x)
        if len(fails) > 14:
            print("    ... %d failure lines in all" % len(fails))
