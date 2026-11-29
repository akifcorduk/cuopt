# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Judge a sample of the failing seeds of a campaign with the exact judge.

Usage: judge_failures.py <tree> <gprs_numeric> <classes.tsv> <out.tsv>
                         <per class> -- <generator flags>

classes.tsv is the table of classify_failures.py (class, profile, seed,
passes with, message). For up to <per class> seeds of every class: the
model of the seed (gprs_numeric gen with the generator flags) through
tools/numeric/judge.py at the options of the seed (variant) and at the
defaults, with subtraction_shift exact and factor. Writes one line per
seed: the verdicts of the four results and the reasons of the result at
the options of the seed with the exact shift. A campaign failure whose
exact verdict is "exact" is one that the oracle of the campaign cannot
judge (its tolerance on a row with coefficients that are no integers), not
a wrong result of the engine.
"""

import os
import subprocess
import sys
import tempfile
from collections import Counter


def judge(tree, driver, model, seed, position):
    """Return {set: (verdict, status, reason)} of the model."""
    out = subprocess.run(
        [
            sys.executable,
            os.path.join(tree, "tools", "numeric", "judge.py"),
            "model",
            driver,
            model,
            "--sets",
            "default,seed",
            "--own",
            "O seed variant %s" % seed,
            "--flags",
            "--subtraction-shift %s" % position,
        ],
        capture_output=True,
        text=True,
    ).stdout
    found, last = {}, None
    for line in out.splitlines():
        w = line.split()
        if (
            len(w) >= 3
            and w[0] in ("default", "seed")
            and w[1] in ("exact", "tol", "WRONG")
        ):
            last = w[0]
            found[last] = [w[1], w[2], ""]
        elif last and line.strip().startswith("- ") and not found[last][2]:
            found[last][2] = line.strip()[2:120]
    return found


def main():
    """Judge the sample and return the exit code."""
    if "--" not in sys.argv or len(sys.argv) < 7:
        print(__doc__)
        return 2
    cut = sys.argv.index("--")
    tree, driver, classes, out_path, per = sys.argv[1:cut]
    flags = sys.argv[cut + 1 :]
    taken = Counter()
    totals = Counter()
    with open(out_path, "w") as out, tempfile.TemporaryDirectory() as work:
        out.write(
            "class\tprofile\tseed\tseed options, exact shift\tdefaults, exact "
            "shift\tseed options, factor\tdefaults, factor\treason\n"
        )
        for line in open(classes):
            w = line.rstrip("\n").split("\t")
            if w[0] == "class" or taken[w[0]] >= int(per):
                continue
            taken[w[0]] += 1
            model = os.path.join(work, "m.txt")
            text = subprocess.run(
                [driver, "gen", "m", w[1], w[2]] + flags,
                capture_output=True,
                text=True,
            ).stdout
            with open(model, "w") as f:
                f.write(
                    "\n".join(
                        x
                        for x in text.splitlines()
                        if not x.startswith("# base")
                    )
                    + "\n"
                )
            exact = judge(tree, driver, model, w[2], "exact")
            factor = judge(tree, driver, model, w[2], "factor")
            cell = lambda r, k: " ".join(r.get(k, ["-", "-"])[:2])  # noqa: E731
            totals[(w[0], exact.get("seed", ["-"])[0])] += 1
            out.write(
                "\t".join(
                    [
                        w[0],
                        w[1],
                        w[2],
                        cell(exact, "seed"),
                        cell(exact, "default"),
                        cell(factor, "seed"),
                        cell(factor, "default"),
                        exact.get("seed", ["", "", ""])[2],
                    ]
                )
                + "\n"
            )
    for key in sorted(totals):
        print(
            "class %s: %d seeds with the exact verdict %s at their options"
            % (key[0], totals[key], key[1])
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
