# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the campaign runs of g4_campaign.sh, flag set by flag set.

Usage: g4_compare.py <out dir of g4_campaign.sh>

For every flag set with a run exact_<name> and a run base_<name> or
factor_<name> (the part files of tools/run_campaign.sh, written with
GPRS_FUZZ_LIST=1): the models, the oracle failures of both and those of the
exact run that the other run does not have on the same seed (the gate: none),
the structure failures and the second presolves that change a fixed point of
the exact run (the gate: none), the findings per family as exact over base
(the gate: at least 0.99), and what the subtractions line of the exact run
counts. Exit code 1 when a gate fails.
"""

import glob
import os
import sys


def read(directory):
    """Return the sums of a run and its failing (profile, seed) pairs."""
    run = {"models": 0, "failures": 0, "outside": 0, "base_outside": 0}
    run.update(reduced=0, structure=0, second=0, changed=0, findings={})
    run.update(shifted=0, differ=0, zero=0, results=0, largest=0.0, free=0)
    failing = {}
    for path in sorted(glob.glob(os.path.join(directory, "part.*.txt"))):
        for line in open(path, errors="replace"):
            w = line.split()
            if not w:
                continue
            if w[0] == "models":
                run["models"] += int(w[1])
                run["reduced"] += int(w[5])
                run["failures"] += int(w[7])
                run["outside"] += int(w[9])
                run["base_outside"] += int(w[11])
                for k in range(14, len(w) - 1, 2):
                    run["findings"][w[k]] = run["findings"].get(w[k], 0) + int(
                        w[k + 1]
                    )
            elif w[0] == "structure":
                run["structure"] += int(w[4])
            elif w[0] == "crush":
                run["second"] += int(w[12])
                run["changed"] += int(w[14])
            elif w[0] == "subtractions":
                run["shifted"] += int(w[2])
                run["differ"] += int(w[4])
                run["zero"] += int(w[6])
                run["results"] += int(w[8])
                run["largest"] = max(run["largest"], float(w[10]))
            elif w[0] == "free_singletons":
                run["free"] += int(w[2])
            elif w[0] == "LIST":
                failing[(w[1], w[2])] = line.split(": ", 1)[1].strip()
    return run, failing


def main():
    """Print the table and return the exit code."""
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = sys.argv[1]
    bad = 0
    for directory in sorted(glob.glob(os.path.join(out, "exact_*"))):
        if not os.path.isdir(directory):
            continue
        name = os.path.basename(directory)[len("exact_") :]
        other = next(
            (
                kind
                for kind in ("base", "factor")
                if os.path.isdir(os.path.join(out, kind + "_" + name))
            ),
            None,
        )
        if other is None:
            continue
        e, ef = read(directory)
        b, bf = read(os.path.join(out, other + "_" + name))
        new = sorted(set(ef) - set(bf))
        gone = sorted(set(bf) - set(ef))
        ratios = []
        low = []
        for family, count in b["findings"].items():
            mine = e["findings"].get(family, 0)
            if count != mine:
                ratios.append("%s %d -> %d" % (family, count, mine))
            if mine < 0.99 * count:
                low.append(family)
        print("== %s (exact against %s)" % (name, other))
        print(
            "   models %d | %d; oracle failures %s %d, exact %d; of the exact "
            "run not in the other: %d; gone: %d; outside the class of the "
            "oracle (reduced, base): exact %d, %d"
            % (
                b["models"],
                e["models"],
                other,
                b["failures"],
                e["failures"],
                len(new),
                len(gone),
                e["outside"],
                e["base_outside"],
            )
        )
        print(
            "   structure failures: %s %d, exact %d; second presolves of a "
            "fixed point: exact %d, changed %d (%s: %d, changed %d)"
            % (
                other,
                b["structure"],
                e["structure"],
                e["second"],
                e["changed"],
                other,
                b["second"],
                b["changed"],
            )
        )
        print(
            "   reduced %d -> %d; findings that differ: %s"
            % (b["reduced"], e["reduced"], "; ".join(ratios) or "none")
        )
        print(
            "   subtractions that moved a side %d, with a side that differs "
            "%d (at zero %d) in %d results, largest difference %.6g%s"
            % (
                e["shifted"],
                e["differ"],
                e["zero"],
                e["results"],
                e["largest"],
                "; models with a pair of --free-singletons %d" % e["free"]
                if e["free"]
                else "",
            )
        )
        for key in new[:20]:
            print("   NEW FAILURE %s %s: %s" % (key[0], key[1], ef[key][:110]))
        if (
            new
            or e["structure"]
            or e["changed"]
            or low
            or b["models"] != e["models"]
        ):
            bad = 1
            print(
                "   GATE: new failures %d, structure failures %d, changed "
                "second presolves %d, families below 0.99: %s"
                % (
                    len(new),
                    e["structure"],
                    e["changed"],
                    ", ".join(low) or "none",
                )
            )
    return bad


if __name__ == "__main__":
    sys.exit(main())
