# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split the runs of the 35 dumps of csr_dumps_dev by their role in the testbed.

Usage: split_sets.py <runs dir> <out dir> <testbed.json>

Every dev35_<kind>_<label>.jsonl of the runs directory is written as
dev31_<kind>_<label>.jsonl (the entries of 'main' in the testbed file, which
below 1e7 nonzeros are 'the 31') and status4_<kind>_<label>.jsonl (the entries
of 'status'). An instance of neither list is reported and left out.
"""

import json
import sys
from pathlib import Path


def main():
    """Write the split runs."""
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    with open(sys.argv[3]) as f:
        testbed = json.load(f)
    main_names = {entry["name"] for entry in testbed["main"]}
    status_names = {entry["name"] for entry in testbed["status"]}
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(runs.glob("dev35_*.jsonl")):
        rest = path.name[len("dev35_") :]
        split = {"dev31": [], "status4": []}
        with open(path) as f:
            for line in f:
                name = json.loads(line)["n"]
                if name in main_names:
                    split["dev31"].append(line)
                elif name in status_names:
                    split["status4"].append(line)
                else:
                    print("%s: %s is in neither list" % (path.name, name))
        for key, lines in split.items():
            with open(out / ("%s_%s" % (key, rest)), "w") as f:
                f.writelines(lines)
        print(
            "%s: %d main, %d status"
            % (path.name, len(split["dev31"]), len(split["status4"]))
        )


if __name__ == "__main__":
    main()
