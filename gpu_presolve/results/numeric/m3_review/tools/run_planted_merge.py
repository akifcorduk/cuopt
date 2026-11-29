# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The planted campaign on the scratch merge of M1 and M3: seeds 601 to 606, --sets all.

Usage: run_planted_merge.py <campaign.py> <gprs_numeric of the merge> <out root> <workers>

Two positions of the merged engine: its defaults (M1 and M3: directory m1m3) and
--implied-band tolerance-share (M1 alone: directory m1).
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    """Run the seeds and return the exit code."""
    tool, driver, root, workers = (
        sys.argv[1],
        sys.argv[2],
        Path(sys.argv[3]),
        int(sys.argv[4]),
    )
    jobs = []
    for side, flags in (
        ("m1m3", ""),
        ("m1", "--implied-band tolerance-share"),
    ):
        for seed in range(601, 607):
            out = root / side
            if (out / ("seed_%d.json" % seed)).exists():
                continue
            command = [
                "python3",
                tool,
                "run",
                driver,
                str(seed),
                "20000",
                str(out),
                "--sets",
                "all",
            ]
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
