# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the jobs of pinned runs for pool.sh.

make_pin_jobs.py <gprs_fuzz> <out dir> <first seed> <probing seeds> <profile seeds> <value>...

Per value: one run with --probing over all profiles, and one run per profile that draws
parallel rows, without a profile option and (for the generated profiles) with --singletons.
Every run has its own seed range.
"""

import sys

PARALLEL = [
    "parallel",
    "parallel_equations",
    "huge_parallel",
    "parallel_scale",
    "scale_pair",
    "scale_chain",
]
FIXED_SHAPE = ("scale_pair", "scale_chain")


def main():
    tool, out, first, probing_seeds, profile_seeds = sys.argv[1:6]
    first, probing_seeds, profile_seeds = (
        int(first),
        int(probing_seeds),
        int(profile_seeds),
    )
    seed = first
    step = max(probing_seeds, profile_seeds)
    for value in sys.argv[6:]:
        print(
            f"{out}/{value}/probing.txt|{tool} {seed} {probing_seeds} --probing --pin {value}"
        )
        seed += step
        for profile in PARALLEL:
            kinds = [""] if profile in FIXED_SHAPE else ["", "--singletons"]
            for kind in kinds:
                name = profile + ("_singletons" if kind else "")
                print(
                    f"{out}/{value}/{name}.txt|{tool} {seed} {profile_seeds} "
                    f"--profile {profile} {kind} --pin {value}"
                )
                seed += step


main()
