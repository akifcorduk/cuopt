# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare a run of run_set.py with the stored reports of the batch prototype.

Usage: against_prototype.py <run.jsonl> <directory of <instance>.json reports>

The directory holds the reports of gprs_presolve that the design round stored
for its batch prototype (GPRS_BATCH=7: row rules and propagation as batch
rounds with the crossing rule, ascending lists). Prints how many instances
have the same status, hash and rounds, and names the others.
"""

import json
import sys
from pathlib import Path


def main():
    """Print the comparison."""
    run = {}
    with open(sys.argv[1]) as f:
        for line in f:
            record = json.loads(line)
            run[record["n"]] = record
    same = 0
    other = []
    for path in sorted(Path(sys.argv[2]).glob("*.json")):
        with open(path) as f:
            report = json.load(f)
        mine = run.get(path.stem)
        if mine is None:
            other.append((path.stem, "not run"))
        elif (
            mine["hash"] == report["hash"]
            and mine["status"] == report["status"]
            and mine["rounds"] == report["rounds"]
        ):
            same += 1
        else:
            other.append(
                (
                    path.stem,
                    mine["status"],
                    report["status"],
                    mine["red"],
                    report["reduced"],
                    mine["rounds"],
                    report["rounds"],
                )
            )
    print(
        "%s against %s: status, hash and rounds equal on %d of %d"
        % (sys.argv[1], sys.argv[2], same, same + len(other))
    )
    for row in other:
        print("   differs: %s" % (row,))


if __name__ == "__main__":
    main()
