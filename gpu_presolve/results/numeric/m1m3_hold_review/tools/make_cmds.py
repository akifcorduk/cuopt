#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""make_cmds.py: the command files of pool.py for the catalogue and the planted campaign."""

import os

V = (
    "/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/"
    "c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify"
)
T = V + "/export_hold/gpu_presolve/tools/numeric"
os.makedirs(V + "/catalogue", exist_ok=True)
os.makedirs(V + "/planted", exist_ok=True)
with open(V + "/scripts/catalogue.cmds", "w") as f:
    for name, build, flags in (
        ("hold_pin", "hold", "--implied-band rounding"),
        ("merged_asis", "merged", ""),
        ("hold_asis", "hold", ""),
        ("m1_asis", "m1", ""),
        ("base_asis", "base", ""),
    ):
        for kind in ("", "--critics"):
            tag = name + ("_critics" if kind else "")
            flag = ' --flags "%s"' % flags if flags else ""
            f.write(
                "catalogue_%s | python3 %s/judge.py catalogue %s/build_%s/release/gprs_numeric "
                "%s/catalogue/%s%s %s > %s/catalogue/%s.out 2>&1\n"
                % (tag, T, V, build, V, tag, flag, kind, V, tag)
            )
with open(V + "/scripts/planted.cmds", "w") as f:
    for seed in (9101, 9102, 9103, 9104):
        for build in ("base", "hold"):
            f.write(
                "planted_%s_%d | python3 %s/campaign.py run %s/build_%s/release/gprs_numeric "
                "%d 30000 %s/planted/%s --sets all > %s/planted/%s_%d.out 2>&1\n"
                % (build, seed, T, V, build, seed, V, build, V, build, seed)
            )
    # seed 321 of the stored runs: the one result whose probe the exact solver does not decide
    f.write(
        "planted_base_321 | python3 %s/campaign.py run %s/build_base/release/gprs_numeric "
        "321 20000 %s/planted/base321 --sets all > %s/planted/base_321.out 2>&1\n"
        % (T, V, V, V)
    )
print(open(V + "/scripts/catalogue.cmds").read())
print(open(V + "/scripts/planted.cmds").read())
