# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Judge every model file of a directory with the exact judge.

Usage: judge_dir.py <tree (gpu_presolve dir)> <gprs_numeric> <model dir>
                    <out prefix> [--flags "<flags>"] [--sets a,b]

The model files are those of tools/numeric (format tagged), in the order of
their names. Writes <out prefix>.txt, .tsv and .json as judge.py catalogue
does and prints the totals.
"""

import json
import os
import sys


def main():
    """Judge the directory and return the exit code."""
    argv = sys.argv[1:]
    flags, sets = (), None
    if "--flags" in argv:
        i = argv.index("--flags")
        flags = tuple(argv[i + 1].split())
        del argv[i : i + 2]
    if "--sets" in argv:
        i = argv.index("--sets")
        sets = argv[i + 1]
        del argv[i : i + 2]
    tree, driver, models, prefix = argv
    sys.path.insert(0, os.path.join(tree, "tools", "numeric"))
    import catalogue as C  # noqa: E402
    import judge as J  # noqa: E402

    entries = [
        C.load_file(os.path.join(models, name))
        for name in sorted(os.listdir(models))
        if name.endswith(".txt")
    ]
    report, text = J.judge_entries(driver, entries, sets, flags=flags)
    counts, default = J.tally(report)
    total = (
        "%d models, %d results: exact %d, tol %d, WRONG %d | at the defaults:"
        " exact %d, tol %d, WRONG %d"
        % (
            len(report),
            sum(counts.values()),
            counts["exact"],
            counts["tol"],
            counts["WRONG"],
            default["exact"],
            default["tol"],
            default["WRONG"],
        )
    )
    with open(prefix + ".txt", "w") as f:
        f.write("\n".join(text + [total]) + "\n")
    with open(prefix + ".tsv", "w") as f:
        f.write("\n".join(J.tsv_lines(report)) + "\n")
    with open(prefix + ".json", "w") as f:
        json.dump(report, f, indent=1)
    print(total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
