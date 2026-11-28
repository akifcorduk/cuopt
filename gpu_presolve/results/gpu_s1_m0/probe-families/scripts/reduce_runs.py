# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reduce the runs of run_set.py to one CSV file.

Usage: reduce_runs.py <runs dir> <out.csv> [--machine NAME]

One line per run file <set>_<default|primal>_<label>.jsonl and instance: the
machine, the set, the mode, the label, the instance, status, rows, columns and
nonzeros of the reduced model, its hash, rounds, the fixed-point flag, the
work of all families, the engine seconds of that one run, the stopped and the
limited calls (family:count, separated by spaces) and the probe mode.
"""

import argparse
import csv
import json
from pathlib import Path

FIELDS = (
    "machine",
    "set",
    "kind",
    "label",
    "instance",
    "status",
    "rows",
    "cols",
    "nnz",
    "hash",
    "rounds",
    "fixed_point",
    "work",
    "seconds",
    "stopped",
    "limited",
    "probe_mode",
)


def calls(record, prefix):
    """Return the counters of the record with the prefix as text."""
    found = [
        "%s:%d" % (key[len(prefix) :], value)
        for key, value in sorted(record["probe"].items())
        if key.startswith(prefix)
    ]
    return " ".join(found)


def main():
    """Write the CSV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs")
    parser.add_argument("out")
    parser.add_argument("--machine", default="mac")
    args = parser.parse_args()
    rows = []
    for path in sorted(Path(args.runs).glob("*.jsonl")):
        parts = path.stem.split("_", 2)
        if len(parts) != 3 or parts[1] not in ("default", "primal"):
            continue
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if "error" in r:
                    rows.append(
                        [args.machine, parts[0], parts[1], parts[2], r["n"]]
                        + ["error: " + r["error"][:80]]
                        + [""] * (len(FIELDS) - 6)
                    )
                    continue
                rows.append(
                    [
                        args.machine,
                        parts[0],
                        parts[1],
                        parts[2],
                        r["n"],
                        r["status"],
                        r["red"][0],
                        r["red"][1],
                        r["red"][2],
                        r["hash"],
                        r["rounds"],
                        int(r["fixed_point"]),
                        sum(v[1] for v in r["rules"].values()),
                        "%.4f" % r["seconds"],
                        calls(r, "stopped_"),
                        calls(r, "limited_"),
                        r["probe"].get("mode", ""),
                    ]
                )
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print("%s: %d lines" % (args.out, len(rows)))


if __name__ == "__main__":
    main()
