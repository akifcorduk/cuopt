# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time gprs_presolve without and with --start-filters on one machine.

Usage: filter_time.py <tool> <dump dir> <passes> <out.jsonl> [tool option]...

Alternating passes over the *.csr dumps of the directory, one process at a
time: in every pass each dump is run without the start filters ("off") and
with them ("on"), and the order of the two turns with every pass, because
the first run on a dump reads it into the file cache. The engine reports its
own seconds, so reading the dump is not part of them.

Every run appends one line to the output file: instance, mode, pass, status,
hash, sizes, the seconds of the engine and of its parts, per family seconds,
calls, work and findings, and the "filters" object of the report. A run that
is already in the file is not repeated, so a restart continues where the
last one stopped. tools/filter_table.py makes the tables from the file.
"""

import glob
import json
import os
import subprocess
import sys
import tempfile

MODES = (("off", []), ("on", ["--start-filters"]))


def main():
    """Run the passes."""
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    tool, directory, passes, out = sys.argv[1:5]
    options = sys.argv[5:]
    dumps = sorted(glob.glob(directory + "/*.csr"), key=os.path.getsize)
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            for line in f:
                row = json.loads(line)
                done.add((row["instance"], row["mode"], row["pass"]))
    with tempfile.TemporaryDirectory() as tmp:
        path = tmp + "/report.json"
        for p in range(int(passes)):
            for dump in dumps:
                instance = os.path.basename(dump)[:-4]
                order = MODES if p % 2 == 0 else MODES[::-1]
                for mode, flags in order:
                    if (instance, mode, p) in done:
                        continue
                    row = {"instance": instance, "mode": mode, "pass": p}
                    if os.path.exists(path):
                        os.unlink(path)
                    result = subprocess.run(
                        [tool, dump, "--json", path] + flags + options,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    row["exit_code"] = result.returncode
                    row["load"] = os.getloadavg()[0]
                    if result.returncode == 0 and os.path.exists(path):
                        with open(path) as f:
                            report = json.load(f)
                        for key in (
                            "status",
                            "hash",
                            "original",
                            "reduced",
                            "seconds",
                            "seconds_outside_rules",
                            "rounds",
                            "fixed_point",
                            "filters",
                        ):
                            row[key] = report[key]
                        row["rules"] = {
                            name: {
                                k: stats[k]
                                for k in (
                                    "seconds",
                                    "calls",
                                    "work",
                                    "findings",
                                    "rows_removed",
                                    "cols_removed",
                                    "nnz_removed",
                                )
                            }
                            for name, stats in report["rules"].items()
                        }
                    else:
                        row["error"] = result.stderr.decode()[-400:]
                    with open(out, "a") as f:
                        f.write(json.dumps(row) + "\n")
            print(
                "pass %d done, load average %.2f %.2f %.2f"
                % ((p + 1,) + os.getloadavg()),
                flush=True,
            )
    print("ENDED", flush=True)


if __name__ == "__main__":
    main()
