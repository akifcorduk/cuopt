# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The probe counters of runs of run_set.py: sums and the instances that carry them.

Usage: counter_table.py <runs dir> <set> <kind> <label> [<label> ...]

Per run <set>_<kind>_<label>.jsonl and per counter of the probes (probe.hpp,
the names of the call sites): the sum over the instances, the number of
instances with a count, and the three instances with the largest counts.
"""

import json
import sys
from pathlib import Path

PREFIXES = (
    "leaders_",
    "alias_",
    "singleton_",
    "tightening_",
    "fused_",
    "rows_batch_",
    "propagation_batch_",
    "neighbour_",
    "stopped_",
    "limited_",
)


def main():
    """Print the table."""
    runs = Path(sys.argv[1])
    name, kind = sys.argv[2], sys.argv[3]
    for label in sys.argv[4:]:
        counters = {}
        errors = 0
        with open(runs / ("%s_%s_%s.jsonl" % (name, kind, label))) as f:
            for line in f:
                record = json.loads(line)
                if "error" in record:
                    errors += 1
                    continue
                for key, value in record["probe"].items():
                    if key.startswith(PREFIXES):
                        counters.setdefault(key, []).append(
                            (value, record["n"])
                        )
        print("== %s, %s, %s (errors %d)" % (name, kind, label, errors))
        for key in sorted(counters):
            found = sorted(counters[key], reverse=True)
            top = ", ".join("%s %d" % (n, v) for v, n in found[:3])
            print(
                "   %-38s %11d on %3d instances; most: %s"
                % (key, sum(v for v, _ in found), len(found), top)
            )


if __name__ == "__main__":
    main()
