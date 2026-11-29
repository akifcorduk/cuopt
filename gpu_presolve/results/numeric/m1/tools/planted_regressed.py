# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The results of a planted campaign that are right in the base and wrong now.

Usage: planted_regressed.py <tree (gpu_presolve dir)> <gprs_numeric>
                            <base dir> <new dir> <out dir> [--knobs K]

The two directories are those of tools/numeric/campaign.py run on the same
seeds (planted_compare.py). For every result that the judge calls exact or
tol in the base run and WRONG in the new run: the model is written to
<out dir>/m_<seed>_<index>.txt (campaign.py show, with the knobs of the
run), and the result is judged again in its option set with each switch of
milestone M1 alone in today's position. Prints one line per result: seed,
model, option set, the kinds of the wrong result, and the verdict with
singleton_rounding at column, with column_crossing at column_tolerance and
with rest_error at with_own_term. A switch whose line reads exact or tol
is the one that turns the result.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import planted_compare as pc  # noqa: E402

SWITCHES = [
    ("singleton_rounding at column", "--singleton-rounding column"),
    (
        "column_crossing at column_tolerance",
        "--column-crossing column-tolerance",
    ),
    ("rest_error at with_own_term", "--rest-error with-own-term"),
]


def verdict(tree, driver, model, name, flags):
    """Return the verdict of one option set of one model file."""
    cmd = [
        sys.executable,
        os.path.join(tree, "tools", "numeric", "judge.py"),
        "model",
        driver,
        model,
        "--sets",
        name,
    ]
    if flags:
        cmd += ["--flags", flags]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    for line in out.splitlines():
        words = line.split()
        if len(words) >= 2 and words[0] == name:
            return words[1]
    return "?"


def main():
    """Print the table and return the exit code."""
    args = sys.argv[1:]
    knobs = None
    if "--knobs" in args:
        k = args.index("--knobs")
        knobs = args[k + 1]
        del args[k : k + 2]
    tree, driver, base, new, out = args
    os.makedirs(out, exist_ok=True)
    seeds = [s for s in pc.seeds_of(new) if s in set(pc.seeds_of(base))]
    found = []
    for seed in seeds:
        vb, vn = pc.verdicts(base, seed), pc.verdicts(new, seed)
        wn = pc.wrong(new, seed)
        sets = pc.SETS
        if vb and len(vb[0]) == 1:
            sets = ["default"]
        for index, (a, b) in enumerate(zip(vb, vn)):
            for k, (x, y) in enumerate(zip(a, b)):
                if x in "et" and y == "W":
                    row = wn.get((index, sets[k]), {})
                    found.append((seed, index, sets[k], row.get("kinds", "?")))
    print(
        "%d results right in the base and wrong in the new run, of %d seeds"
        % (len(found), len(seeds))
    )
    tool = os.path.join(tree, "tools", "numeric", "campaign.py")
    for seed, index, name, kinds in found:
        model = os.path.join(out, "m_%d_%d.txt" % (seed, index))
        if not os.path.exists(model):
            cmd = [sys.executable, tool, "show", str(seed), str(index)]
            if knobs:
                cmd += ["--knobs", knobs]
            text = subprocess.run(cmd, capture_output=True, text=True).stdout
            with open(model, "w") as f:
                f.write(text)
        now = verdict(tree, driver, model, name, "")
        parts = [
            "%s: %s" % (label, verdict(tree, driver, model, name, flags))
            for label, flags in SWITCHES
        ]
        print(
            "seed %d model %d | %s | %s | now %s | %s"
            % (seed, index, name, kinds, now, " | ".join(parts))
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
