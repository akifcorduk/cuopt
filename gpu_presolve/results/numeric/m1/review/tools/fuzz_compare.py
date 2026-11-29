# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the runs of fuzz_sets.sh: the engine of the base and of the branch.

Usage: fuzz_compare.py <out dir of fuzz_sets.sh> [--list <n>] [--new <file>]

Per flag set (every pair of directories base_<name> and new_<name>), on the
same seeds: models, oracle failures, structure failures, second presolves
of a fixed point and those that changed; the oracle failures seed by seed
(the LIST lines of gprs_fuzz): in both runs, only in the base, only in the
branch, with the messages by kind; the findings of every family with the
ratio branch over base; the counters of the numerical repair of the
branch. --new writes one line per failure that only the branch has
(set, profile, seed, variant, message). The exit code is 1 when the branch
has an oracle failure that the base does not have, a structure failure or
a changed second presolve.
"""

import glob
import os
import re
import sys
from collections import Counter


def kind(message):
    """Return a failure message without its numbers."""
    return re.sub(r"-?\d[\d.e+-]*", "#", message)[:110]


def read(path):
    """Return the totals and the listed failures of one run."""
    out = {"fail": {}, "findings": Counter(), "numeric": Counter()}
    totals = Counter()
    for part in sorted(glob.glob(os.path.join(path, "part.*.txt"))):
        with open(part) as f:
            for line in f:
                w = line.split()
                if not w:
                    continue
                if w[0] == "LIST":
                    key, _, message = line[5:].partition(": ")
                    words = key.split()
                    out["fail"][(words[0], words[1])] = (
                        " ".join(words[2:]),
                        message.strip(),
                    )
                elif w[0] == "models":
                    totals["models"] += int(w[1])
                    totals["oracle"] += int(w[7])
                    for i in range(14, len(w) - 1, 2):
                        out["findings"][w[i]] += int(w[i + 1])
                elif w[0] == "structure":
                    totals["structure"] += int(w[4])
                elif w[0] == "crush":
                    totals["second"] += int(w[12])
                    totals["changed"] += int(w[14])
                elif w[0] == "numeric":
                    for i in range(1, len(w) - 2, 3):
                        out["numeric"][w[i]] += int(w[i + 2])
    out["totals"] = totals
    return out


def main():
    """Print the comparison and return the exit code."""
    argv = sys.argv[1:]
    limit, new_file = 0, None
    if "--list" in argv:
        i = argv.index("--list")
        limit = int(argv[i + 1])
        del argv[i : i + 2]
    if "--new" in argv:
        i = argv.index("--new")
        new_file = argv[i + 1]
        del argv[i : i + 2]
    out = argv[0]
    names = sorted(
        os.path.basename(p)[5:]
        for p in glob.glob(os.path.join(out, "base_*"))
        if os.path.isdir(p)
    )
    bad = 0
    new_lines = []
    for name in names:
        if not os.path.isdir(os.path.join(out, "new_" + name)):
            continue
        base = read(os.path.join(out, "base_" + name))
        new = read(os.path.join(out, "new_" + name))
        print("== %s" % name)
        for side, r in (("base", base), ("branch", new)):
            t = r["totals"]
            print(
                "  %s: models %d, oracle failures %d (listed %d), structure "
                "failures %d, second presolves %d, changed %d"
                % (
                    side,
                    t["models"],
                    t["oracle"],
                    len(r["fail"]),
                    t["structure"],
                    t["second"],
                    t["changed"],
                )
            )
        both = set(base["fail"]) & set(new["fail"])
        only_base = set(base["fail"]) - both
        only_new = set(new["fail"]) - both
        print(
            "  oracle failures seed by seed: in both %d, only in the base "
            "%d, only in the branch %d"
            % (len(both), len(only_base), len(only_new))
        )
        for title, keys, table in (
            ("only in the branch", only_new, new["fail"]),
            ("in both", both, new["fail"]),
            ("only in the base", only_base, base["fail"]),
        ):
            kinds = Counter(kind(table[k][1]) for k in keys)
            for text, n in kinds.most_common(6):
                print("    %s, %d: %s" % (title, n, text))
        for k in sorted(only_new):
            new_lines.append(
                "%s\t%s\t%s\t%s\t%s"
                % (name, k[0], k[1], new["fail"][k][0], new["fail"][k][1])
            )
        for k in sorted(only_new)[:limit]:
            print(
                "    new: %s %s %s: %s"
                % (k[0], k[1], new["fail"][k][0], new["fail"][k][1][:200])
            )
        ratios = []
        low = []
        for family, n in base["findings"].items():
            m = new["findings"][family]
            ratios.append(
                "%s %d -> %d%s"
                % (family, n, m, " (%.4f)" % (m / n) if n else "")
            )
            if n and m < 0.99 * n:
                low.append(family)
        print("  findings: " + ", ".join(ratios))
        if low:
            print("  findings below 99%% of the base: %s" % ", ".join(low))
        if new["numeric"]:
            print(
                "  counters of the branch: "
                + ", ".join("%s %d" % kv for kv in new["numeric"].items())
            )
        t = new["totals"]
        bad += len(only_new) + t["structure"] + t["changed"]
    if new_file:
        with open(new_file, "w") as f:
            f.write("\n".join(new_lines) + ("\n" if new_lines else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
