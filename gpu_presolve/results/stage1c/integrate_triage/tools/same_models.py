# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Does the merged fuzz tool still draw the stored model of each triage seed?

Usage: same_models.py <run_model binary> <seeds dir> <work dir>

For every line of <seeds dir>/list.txt (name, profile, seed, option) the model
that the tool draws for the seed is dumped (run_model --seed ... --dump) and
compared, number by number, with the stored file <name>_<seed>.txt, the model
as the presolve got it when the triage ran. Prints one line per seed.
"""

import subprocess
import sys
from pathlib import Path


def numbers(path):
    """Return the numbers of a model file."""
    out = []
    for word in Path(path).read_text().split():
        out.append(float.fromhex(word) if "x" in word.lower() else float(word))
    return out


def main():
    """Compare the drawn model of every seed with the stored one."""
    tool, seeds, work = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    work.mkdir(parents=True, exist_ok=True)
    same = 0
    total = 0
    for line in (seeds / "list.txt").read_text().splitlines():
        if not line.strip():
            continue
        name, profile, seed, option = line.split()
        stored = seeds / ("%s_%s.txt" % (name, seed))
        dump = work / ("%s_%s.drawn.txt" % (name, seed))
        cmd = [tool, "--seed", seed, "--profile", profile, "--quiet"]
        if option != "-":
            cmd.append(option)
        cmd += ["--dump", str(dump)]
        subprocess.run(cmd, capture_output=True, check=False)
        a, b = numbers(stored), numbers(dump)
        equal = a == b
        total += 1
        same += equal
        print(
            "%s %s %s %s: %s (%d numbers stored, %d drawn)"
            % (
                name,
                profile,
                seed,
                option,
                "the same model" if equal else "ANOTHER MODEL",
                len(a),
                len(b),
            )
        )
    print("%d of %d seeds draw the stored model" % (same, total))


main()
