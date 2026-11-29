# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate G3 of the merge of M1 and M3: the planted-class campaign per engine.

Usage: planted_m1m3.py <gpu_presolve dir> <out root> <part>[,<part>...]
                       <name>=<gprs_numeric>[@<flags>] ...

Runs tools/numeric/campaign.py of the tree, three processes at a time, for
each named engine (base: the driver of 2f83cdca4; new: the merged engine;
m1, m3: the drivers of the two reviewed branches alone; today: the merged
engine with the flags of today's position behind an @, which go to
campaign.py --flags) into <out root>/<part>_<name>:
  main    1,000,000 models without a knob, at the default options, in
          primal-only mode and with each built family off in turn (--sets
          all): the six seeds of the baseline of S0 (11, 12 with 10,000
          models, 21 to 24 with 20,000) and the seeds 301 to 345 with
          20,000 each (the seeds of results/numeric/m3/planted/million)
  sub     the first 300,000 of them (the six seeds and 301 to 310), into
          the directory of main: for the two branches alone
  s0      the six seeds at the default options alone, as
          results/numeric/s0/planted holds them
  knobs41 seed 41, 20,000 models, each knob at 0.25, default options, as
          results/numeric/s0/planted_knobs
  knobs   seeds 2001 and 2002, 40,000 models, each knob at 0.25, --sets
          all (the seeds of results/numeric/m1/planted/knobs_40000)
  k2      seed 51, 20,000 models with knob k2 in every model, --sets all
          (results/numeric/m3/planted/knob_k2)
A seed whose totals are there is not run again.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASELINE = [(11, 10000), (12, 10000)] + [(s, 20000) for s in (21, 22, 23, 24)]
MAIN = BASELINE + [(s, 20000) for s in range(301, 346)]
SUB = BASELINE + [(s, 20000) for s in range(301, 311)]
ALL_KNOBS = ",".join("k%d=0.25" % k for k in range(1, 9))
# part: (directory, seeds, sets, knobs)
PARTS = {
    "main": ("main", MAIN, "all", ""),
    "sub": ("main", SUB, "all", ""),
    "s0": ("s0", BASELINE, "default", ""),
    "knobs41": ("knobs41", [(41, 20000)], "default", ALL_KNOBS),
    "knobs": ("knobs", [(2001, 20000), (2002, 20000)], "all", ALL_KNOBS),
    "k2": ("k2", [(51, 20000)], "all", "k2=1"),
}


def main():
    """Run the parts and return the exit code."""
    tree, root = Path(sys.argv[1]), Path(sys.argv[2])
    parts = sys.argv[3].split(",")
    engines = [a.split("=", 1) for a in sys.argv[4:]]
    tool = str(tree / "tools" / "numeric" / "campaign.py")
    jobs = []
    for part in parts:
        directory, seeds, sets, knobs = PARTS[part]
        for name, spec in engines:
            driver, _, flags = spec.partition("@")
            out = root / ("%s_%s" % (directory, name))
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
