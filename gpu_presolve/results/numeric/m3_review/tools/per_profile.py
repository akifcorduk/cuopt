# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Findings of the singleton-column rules per generator profile, base against tip.

Usage: per_profile.py <gprs_fuzz of the base> <gprs_fuzz of the tip> <out dir> <first seed>
                      <seeds per profile> <workers>

gprs_fuzz --profile <name> for each of the 13 generator profiles and the flag sets none,
--columns and --singletons, with both engines on the same seeds. Prints, per flag set and
profile: oracle failures, second presolves of a fixed point and those that changed, the
findings of the four singleton-column reductions (base | tip), their ratio, and band_refused.
"""

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROFILES = [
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
]
SETS = [
    ("plain", []),
    ("columns", ["--columns"]),
    ("singletons", ["--singletons"]),
]


def read(path):
    """Return the figures of one run."""
    text = Path(path).read_text()
    out = {}
    m = re.search(r"^models (\d+) .*? failures (\d+)", text, re.M)
    out["models"], out["failures"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"second (\d+) changed (\d+)", text)
    out["second"], out["changed"] = int(m.group(1)), int(m.group(2))
    m = re.search(
        r"^columns free_singleton \d+ (\d+) free_singleton_dual \d+ (\d+) "
        r"zero_cost_singleton \d+ (\d+) forcing_column \d+ (\d+)",
        text,
        re.M,
    )
    out["columns"] = [int(v) for v in m.groups()]
    m = re.search(r"^guards band_refused (\d+)", text, re.M)
    out["band"] = int(m.group(1)) if m else 0
    m = re.search(r"^structure carried \d+ failed (\d+)", text, re.M)
    out["structure"] = int(m.group(1))
    return out


def main():
    """Run and print."""
    base, tip, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    first, count, workers = (
        int(sys.argv[4]),
        int(sys.argv[5]),
        int(sys.argv[6]),
    )
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k, (name, flags) in enumerate(SETS):
        for profile in PROFILES:
            for side, binary in (("base", base), ("new", tip)):
                path = out / ("%s.%s.%s.txt" % (name, profile, side))
                if path.exists() and "structure carried" in path.read_text():
                    continue
                seed = first + k * 100000000
                jobs.append(
                    (
                        path,
                        [binary, str(seed), str(count), "--profile", profile]
                        + flags,
                    )
                )

    def run(job):
        path, command = job
        with open(path, "w") as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, jobs))
    for name, _ in SETS:
        print(
            "== %s: profile, models, oracle failures b|n, structure b|n, second presolves n "
            "(changed), free_singleton b|n, free_singleton_dual b|n, zero_cost b|n, "
            "forcing b|n, free singleton ratio, all four ratio, band_refused"
            % name
        )
        for profile in PROFILES:
            a = read(out / ("%s.%s.base.txt" % (name, profile)))
            b = read(out / ("%s.%s.new.txt" % (name, profile)))
            free_a, free_b = (
                a["columns"][0] + a["columns"][1],
                b["columns"][0] + b["columns"][1],
            )
            print(
                "%-19s %7d  %d|%d  %d|%d  %d (%d)  %d|%d  %d|%d  %d|%d  %d|%d  %s  %s  %d"
                % (
                    profile,
                    b["models"],
                    a["failures"],
                    b["failures"],
                    a["structure"],
                    b["structure"],
                    b["second"],
                    b["changed"],
                    a["columns"][0],
                    b["columns"][0],
                    a["columns"][1],
                    b["columns"][1],
                    a["columns"][2],
                    b["columns"][2],
                    a["columns"][3],
                    b["columns"][3],
                    "%.5f" % (free_b / free_a) if free_a else "-",
                    "%.5f" % (sum(b["columns"]) / sum(a["columns"]))
                    if sum(a["columns"])
                    else "-",
                    b["band"],
                )
            )


if __name__ == "__main__":
    main()
