# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Points off by more than the tolerance, by the family that they need.

Usage: family_points.py <family> <dir of a run with --sets all> [...]

For each directory (tools/numeric/campaign.py run ... --sets all): the
models with a postsolved point off by more than 1e-6 at the default
options (kind point_off of seed_<s>.wrong.tsv), and of them those that
have no such point with the family switched off (set off_<family>): the
points that need the family. Their first lines are printed, with what was
planted.
"""

import os
import sys


def read(directory):
    """Return, per (seed, index), the sets with a point off and a line."""
    off, line_of = {}, {}
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".wrong.tsv"):
            continue
        seed = name.split(".")[0]
        with open(os.path.join(directory, name)) as f:
            next(f)
            for line in f:
                w = line.rstrip("\n").split("\t")
                if "point_off" not in w[2].split("+"):
                    continue
                key = (seed, int(w[0]))
                off.setdefault(key, set()).add(w[1])
                if w[1] == "default":
                    line_of[key] = w
    return off, line_of


def main():
    """Print the counts of each directory."""
    family = sys.argv[1]
    for directory in sys.argv[2:]:
        off, line_of = read(directory)
        default = sorted(k for k, sets in off.items() if "default" in sets)
        need = [k for k in default if "off_" + family not in off[k]]
        any_set = len(off)
        print(
            "%s: models with a point off in some set %d, at the default "
            "options %d, of them none with %s off: %d"
            % (directory, any_set, len(default), family, len(need))
        )
        for key in need[:30]:
            w = line_of[key]
            print(
                "  %s model %d: %s, status %s, row %s, bound %s, planted %s"
                % (key[0], key[1], w[2], w[3], w[4], w[5], w[6])
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
