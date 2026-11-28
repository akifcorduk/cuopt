# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": first family call that differs.

Usage: trace_diff.py <gprs_presolve> <dump.csr> <work dir> <mode env>...

Runs the tool on the dump once without a switch and once with the given
environment (VAR=value ...), each with GPRS_PROBE_TRACE, and prints the
number of family calls of both, the first call whose line differs and the
calls around it.
"""

import os
import subprocess
import sys
from pathlib import Path


def run(tool, dump, trace, env_add):
    """Run the tool with a trace file and return its lines."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPRS_")}
    env.update(env_add)
    env["GPRS_PROBE_TRACE"] = str(trace)
    subprocess.run([tool, dump], env=env, stdout=subprocess.DEVNULL, check=True)
    return Path(trace).read_text().splitlines()


def main():
    """Print the first difference of the two traces."""
    tool, dump, work = sys.argv[1:4]
    env_add = dict(item.split("=", 1) for item in sys.argv[4:])
    Path(work).mkdir(parents=True, exist_ok=True)
    name = Path(dump).stem
    a = run(tool, dump, Path(work) / (name + ".base.trace"), {})
    b = run(tool, dump, Path(work) / (name + ".mode.trace"), env_add)
    print("%s: %d calls in the base, %d with %s" % (name, len(a), len(b), env_add))
    first = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None)
    if first is None:
        print("  no call differs in the common part")
        return 0
    print("  first call that differs: number %d" % first)
    for k in range(max(0, first - 2), min(len(a), len(b), first + 3)):
        mark = " " if a[k] == b[k] else "*"
        print("  %s base %s" % (mark, a[k]))
        print("  %s mode %s" % (mark, b[k]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
