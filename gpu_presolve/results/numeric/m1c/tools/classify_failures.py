# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Classify the oracle failures of a gprs_fuzz run by what makes them pass.

Usage: classify_failures.py <gprs_fuzz> <out file> <part file>... -- <flags>

The part files are outputs of gprs_fuzz with GPRS_FUZZ_LIST=1 (the lines
"LIST <profile> <seed> <variant>[ switches <values>]: <message>"); <flags>
are the flags of that run (--free-singletons, --singletons, ...). Every
failing seed is run again, one model per run, with the flags as they are
and
  shift_factor   --subtraction-shift factor (the engine before step M1c)
  shift_exact    --subtraction-shift exact
  off_<family>   GPRS_FUZZ_OFF=<family>, for doubleton, row_rules,
                 parallel_rows, tightening and singleton_cols
and gets the class of the first line that holds:
  not reproduced     the seed passes when it is run alone
  B13                fails with the factor, passes with the exact shift
  doubleton          fails with both shifts, passes with the doubleton
                     equations off (the alias map: class B10 at the
                     default options)
  row_rules          fails with both, passes with the row rules off (no
                     singleton row fixes a column, no side is rounded)
  parallel_rows      fails with both, passes with the parallel rows off
  tightening         fails with both, passes with row tightening off
  singleton_cols     fails with both, passes with the singleton columns off
  other              none of these
The out file gets one line per failure; the totals are printed.
"""

import os
import subprocess
import sys
from collections import Counter

FAMILIES = [
    "doubleton",
    "row_rules",
    "parallel_rows",
    "tightening",
    "singleton_cols",
]


def fails(tool, profile, seed, flags, off=None):
    """Return whether the seed fails the oracle, and its message."""
    env = dict(os.environ)
    env["GPRS_FUZZ_LIST"] = "1"
    env.pop("GPRS_FUZZ_SHOW", None)
    if off:
        env["GPRS_FUZZ_OFF"] = off
    out = subprocess.run(
        [tool, seed, "1", "--profile", profile] + flags,
        capture_output=True,
        text=True,
        env=env,
    ).stdout
    for line in out.splitlines():
        if line.startswith("LIST "):
            return True, line.split(": ", 1)[1]
    return False, ""


def main():
    """Classify and return the exit code."""
    if "--" not in sys.argv or len(sys.argv) < 5:
        print(__doc__)
        return 2
    cut = sys.argv.index("--")
    tool, out_path, parts = sys.argv[1], sys.argv[2], sys.argv[3:cut]
    flags = sys.argv[cut + 1 :]
    plain = [f for f in flags if f not in ("exact", "factor")]
    plain = [f for f in plain if f != "--subtraction-shift"]
    seen = set()
    rows = []
    for path in parts:
        for line in open(path):
            if not line.startswith("LIST "):
                continue
            w = line.split()
            key = (w[1], w[2])
            if key in seen:
                continue
            seen.add(key)
            rows.append((w[1], w[2], line.split(": ", 1)[1].strip()))
    totals = Counter()
    with open(out_path, "w") as out:
        out.write("class\tprofile\tseed\tpasses with\tmessage\n")
        for profile, seed, message in rows:
            as_run, _ = fails(tool, profile, seed, flags)
            factor, _ = fails(
                tool, profile, seed, plain + ["--subtraction-shift", "factor"]
            )
            exact, _ = fails(
                tool, profile, seed, plain + ["--subtraction-shift", "exact"]
            )
            passing = [
                f
                for f in FAMILIES
                if not fails(tool, profile, seed, flags, f)[0]
            ]
            if not as_run:
                cls = "not reproduced"
            elif factor and not exact:
                cls = "B13"
            else:
                cls = next((f for f in FAMILIES if f in passing), "other")
            totals[cls] += 1
            out.write(
                "%s\t%s\t%s\t%s\t%s\n"
                % (cls, profile, seed, ",".join(passing) or "-", message[:100])
            )
    print("%d failures: %s" % (len(rows), dict(totals)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
