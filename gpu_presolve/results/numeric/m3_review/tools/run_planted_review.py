# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The planted-class campaign of the review of milestone M3, on seeds of its own.

Usage: run_planted_review.py <campaign.py> <gprs_numeric of the base> <gprs_numeric of the tip>
                             <out root> <workers> [part ...]

Three engines per part: the base binary (directory <part>_base), the tip at its defaults
(<part>_new, implied_band rounding) and the tip with --implied-band tolerance-share
(<part>_today). Parts:
  main   seeds 601 to 606, 20,000 models each, no knob, --sets all (default, primal-only and
         each of the eight families off): 120,000 models, 1,200,000 results per engine
  k2     seed 71, 20,000 models with knob k2 in every model, --sets all
  knobs  seed 72, 20,000 models with each knob at 0.25, default options
A seed whose totals are there is not run again.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ALL_KNOBS = ",".join("k%d=0.25" % k for k in range(1, 9))
PARTS = {
    "main": ([(s, 20000) for s in range(601, 607)], "all", ""),
    "k2": ([(71, 20000)], "all", "k2=1"),
    "knobs": ([(72, 20000)], "default", ALL_KNOBS),
}


def main():
    """Run the parts and return the exit code."""
    tool, base, tip, root = (
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        Path(sys.argv[4]),
    )
    workers = int(sys.argv[5])
    jobs = []
    for part in sys.argv[6:] or list(PARTS):
        seeds, sets, knobs = PARTS[part]
        for side, driver, flags in (
            ("new", tip, ""),
            ("today", tip, "--implied-band tolerance-share"),
            ("base", base, ""),
        ):
            out = root / ("%s_%s" % (part, side))
            for seed, count in seeds:
                if (out / ("seed_%d.json" % seed)).exists():
                    continue
                command = [
                    "python3",
                    tool,
                    "run",
                    driver,
                    str(seed),
                    str(count),
                    str(out),
                ]
                command += ["--sets", sets]
                if knobs:
                    command += ["--knobs", knobs]
                if flags:
                    command += ["--flags", flags]
                jobs.append(command)

    def run(command):
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            print("FAILED: %s\n%s" % (" ".join(command), done.stderr[-2000:]))
        return done.returncode

    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(run, jobs))
    print("%d runs, %d failed" % (len(jobs), sum(1 for c in codes if c)))
    return 1 if any(codes) else 0


if __name__ == "__main__":
    sys.exit(main())
