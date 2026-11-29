# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate G3 of milestone M3: the planted-class campaign in both positions.

Usage: run_planted.py <gpu_presolve dir> <gprs_numeric> <out root> [part ...]

Runs tools/numeric/campaign.py, three processes at a time, with the switch
implied_band at its default (rounding, directories *_new) and at the
tolerance share (the engine before the option, directories *_today):
  main   1,000,000 models without a knob, at the default options, in
         primal-only mode and with each built family off in turn
         (--sets all): the six seeds of the baseline of S0 (11, 12 with
         10,000 models, 21 to 24 with 20,000) and the seeds 301 to 345 with
         20,000 each
  base   the six seeds of the baseline at the default options alone, as
         results/numeric/s0/planted holds them: the tolerance share must
         give those files byte for byte
  k2     seed 51, 20,000 models with knob k2 in every model, --sets all
  knobs  seed 41, 20,000 models with each knob at 0.25, default options,
         as results/numeric/s0/planted_knobs
Without a part all four run. A seed whose totals are there is not run
again.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASELINE = [(11, 10000), (12, 10000)] + [(s, 20000) for s in (21, 22, 23, 24)]
MAIN = BASELINE + [(s, 20000) for s in range(301, 346)]
ALL_KNOBS = ",".join("k%d=0.25" % k for k in range(1, 9))
TODAY = "--implied-band tolerance-share"
# part: (seeds, sets, knobs)
PARTS = {
    "main": (MAIN, "all", ""),
    "base": (BASELINE, "default", ""),
    "k2": ([(51, 20000)], "all", "k2=1"),
    "knobs": ([(41, 20000)], "default", ALL_KNOBS),
}


def main():
    """Run the parts and return the exit code."""
    tree, driver, root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    tool = str(tree / "tools" / "numeric" / "campaign.py")
    jobs = []
    for part in sys.argv[4:] or list(PARTS):
        seeds, sets, knobs = PARTS[part]
        for side, flags in (("new", ""), ("today", TODAY)):
            out = root / ("%s_%s" % (part, side))
            for seed, count in seeds:
                if (out / ("seed_%d.json" % seed)).exists():
                    continue
                command = ["python3", tool, "run", driver, str(seed)]
                command += [str(count), str(out), "--sets", sets]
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

    with ThreadPoolExecutor(max_workers=3) as pool:
        codes = list(pool.map(run, jobs))
    print("%d runs, %d failed" % (len(jobs), sum(1 for c in codes if c)))
    return 1 if any(codes) else 0


if __name__ == "__main__":
    sys.exit(main())
