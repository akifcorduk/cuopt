# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seeds of the planted campaign through one driver, three processes at a time.

Usage: run_seeds.py <gpu_presolve dir> <gprs_numeric> <out dir> <sets>
                    "<flags>" <first seed> <last seed> <models per seed>

tools/numeric/campaign.py run for every seed from the first to the last,
without a knob; "<flags>" may be empty. A seed whose totals are there is
not run again.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    """Run the seeds and return the exit code."""
    tree, driver, out, sets, flags = sys.argv[1:6]
    first, last, count = (int(v) for v in sys.argv[6:9])
    tool = str(Path(tree) / "tools" / "numeric" / "campaign.py")
    jobs = []
    for seed in range(first, last + 1):
        if (Path(out) / ("seed_%d.json" % seed)).exists():
            continue
        command = ["python3", tool, "run", driver, str(seed), str(count), out]
        command += ["--sets", sets]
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
