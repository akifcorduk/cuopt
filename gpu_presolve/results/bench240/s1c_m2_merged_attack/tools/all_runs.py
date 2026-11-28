#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""all_runs.py <part>...   The runs of the identity matrix on the dumps, one after another.

Parts: core (merged and parents, default and primal-only, base setting, off, prow_base),
assert (the assertion build of the merged engine), switches (the 41 stored settings of the
switches with the base setting on the 240; on the 17 against my build of d0b01d5e8).
"""

import json
import os
import subprocess
import sys

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(S, "tools", "run_dumps.sh")
STORED = os.path.join(
    S, "export", "merged", "gpu_presolve", "results", "bench240"
)
BASE = [
    "--off",
    "simple_probing",
    "--parallel-keep-smaller-index",
    "--parallel-drift-share",
    "inf",
    "--parallel-tolerance-share",
    "inf",
    "--parallel-side-share",
    "inf",
    "--parallel-unequal-sides",
]
PROW_BASE = BASE[2:]


def run(engine, build, dset, label, args):
    out = os.path.join(
        S, "runs", "%s_%s" % (engine, build), dset, label, "summary.json"
    )
    if os.path.exists(out):
        return
    subprocess.run(
        ["bash", RUN, engine, build, dset, label] + args, check=False
    )


def core():
    for dset in ["d17", "d240"]:
        for mode, margs in [("", []), ("_primal", ["--primal-only"])]:
            run("merged", "release", dset, "default" + mode, margs)
            run("merged", "release", dset, "base" + mode, margs + BASE)
            run(
                "merged",
                "release",
                dset,
                "off" + mode,
                margs + ["--off", "simple_probing"],
            )
            run(
                "merged",
                "release",
                dset,
                "prow_base" + mode,
                margs + PROW_BASE,
            )
            for engine in ["sw", "sp", "pr"]:
                run(engine, "release", dset, "default" + mode, margs)
            run(
                "sw",
                "release",
                dset,
                "off" + mode,
                margs + ["--off", "simple_probing"],
            )
            run(
                "sp",
                "release",
                dset,
                "off" + mode,
                margs + ["--off", "simple_probing"],
            )
            run(
                "pr",
                "release",
                dset,
                "off" + mode,
                margs + ["--off", "simple_probing"],
            )
        run("merged", "release", dset, "unequal", ["--parallel-unequal-sides"])
        run(
            "merged",
            "release",
            dset,
            "smaller_index",
            ["--parallel-keep-smaller-index"],
        )
        run("pr", "release", dset, "unequal", ["--parallel-unequal-sides"])
        run(
            "pr",
            "release",
            dset,
            "smaller_index",
            ["--parallel-keep-smaller-index"],
        )


def assert_build():
    for dset in ["d17", "d240"]:
        for mode, margs in [("", []), ("_primal", ["--primal-only"])]:
            run("merged", "assert", dset, "default" + mode, margs)
            run("merged", "assert", dset, "base" + mode, margs + BASE)
            run(
                "merged",
                "assert",
                dset,
                "off" + mode,
                margs + ["--off", "simple_probing"],
            )
            run(
                "merged", "assert", dset, "prow_base" + mode, margs + PROW_BASE
            )


def switches():
    root = os.path.join(STORED, "s1c_m1_switches")
    for label in sorted(os.listdir(root)):
        args = json.load(open(os.path.join(root, label, "summary.json")))[
            "tool_args"
        ]
        run("merged", "release", "d240", "sw__" + label, args + BASE)
        run("merged", "release", "d17", "sw__" + label, args + BASE)
        run("sw", "release", "d17", "sw__" + label, args)
        # The switch settings with both later works on: nothing to compare with, only that
        # every instance ends with a reduced model.
        run("merged", "release", "d240", "on__" + label, args)


for part in sys.argv[1:]:
    {"core": core, "assert": assert_build, "switches": switches}[part]()
