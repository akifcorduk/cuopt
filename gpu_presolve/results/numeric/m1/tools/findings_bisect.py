# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Find the seeds on which two engines differ in the findings of a family.

Usage: findings_bisect.py <base gprs_fuzz> <new gprs_fuzz> <family>
                          <first seed> <seeds per profile> [gprs_fuzz flags]

Runs both tools per profile and halves every seed range in which the sum
of the findings of the family differs, down to single seeds. Prints each
such seed with the findings of the family in both engines, the status
counts that the tools print and the line "numeric" of the new engine (the
counters of the numerical repair on that model).
"""

import subprocess
import sys

PROFILES = None


def run(tool, first, count, flags, profile):
    """Return the output lines of one run of gprs_fuzz."""
    cmd = [tool, str(first), str(count), "--profile", profile] + flags
    return subprocess.run(
        cmd, capture_output=True, text=True
    ).stdout.splitlines()


def findings(lines, family):
    """Return the findings of the family in the line "models"."""
    for line in lines:
        w = line.split()
        if w and w[0] == "models":
            return int(w[w.index(family) + 1])
    return None


def profiles(tool, first, flags):
    """Return the profile names, tried one by one."""
    names = [
        "default",
        "integer",
        "equations",
        "parallel",
        "scaled",
        "open_ends",
        "dense",
        "binary",
        "parallel_equations",
        "bounded_continuous",
        "huge_parallel",
        "huge_equations",
        "parallel_scale",
        "scale_pair",
        "scale_chain",
    ]
    known = []
    for name in names:
        if findings(run(tool, first, 1, flags, name), "row_rules") is not None:
            known.append(name)
    return known


def bisect(base, new, family, first, count, flags, profile, found):
    """Collect the seeds of the range on which the findings differ."""
    a = findings(run(base, first, count, flags, profile), family)
    lines = run(new, first, count, flags, profile)
    b = findings(lines, family)
    if a == b:
        return
    if count == 1:
        numeric = [line for line in lines if line.startswith("numeric")]
        found.append((profile, first, a, b, numeric[0] if numeric else ""))
        return
    half = count // 2
    bisect(base, new, family, first, half, flags, profile, found)
    bisect(
        base, new, family, first + half, count - half, flags, profile, found
    )


def main():
    """Print the seeds and return the exit code."""
    base, new, family = sys.argv[1:4]
    first, count = int(sys.argv[4]), int(sys.argv[5])
    flags = sys.argv[6:]
    found = []
    names = profiles(new, first, flags)
    print("profiles: %s" % ", ".join(names))
    for profile in names:
        bisect(base, new, family, first, count, flags, profile, found)
    for profile, seed, a, b, numeric in found:
        print(
            "%s %d: %s %d -> %d | %s" % (profile, seed, family, a, b, numeric)
        )
    print("%d seeds differ" % len(found))
    return 0


if __name__ == "__main__":
    sys.exit(main())
