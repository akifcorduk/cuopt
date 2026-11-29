# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which families do the points off of a planted campaign come from?

Usage: planted_points.py <dir of campaign.py run --sets all> [<base dir>]

For every model whose result at the default options has a postsolved point
off by more than 1e-6 (kind point_off): the families without which the
point is not off (the sets off_<family> of the same model). Prints the
number of such models, how many keep the point off with each family
switched off, and the models by the set of families that remove it. A
family that the milestone touches is responsible only for the models whose
point is gone without it. With a base directory, the same for the base and
the models that are off in the new run and not in the base.
"""

import os
import sys
from collections import Counter

FAMILIES = [
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "simple_probing",
    "singleton_cols",
]


def points_off(path):
    """Return, per (seed, model), the sets in which a point is off."""
    off = {}
    for name in sorted(os.listdir(path)):
        if not name.endswith(".wrong.tsv"):
            continue
        seed = int(name[5:].split(".")[0])
        with open(os.path.join(path, name)) as f:
            f.readline()
            for line in f:
                w = line.rstrip("\n").split("\t")
                if "point_off" in w[2].split("+"):
                    off.setdefault((seed, int(w[0])), set()).add(w[1])
    return off


def report(title, off):
    """Print the attribution of one run; return its models off at defaults."""
    default = {k for k, sets in off.items() if "default" in sets}
    print(
        "%s: %d models with a point off at the default options"
        % (title, len(default))
    )
    kept = Counter()
    groups = Counter()
    for k in default:
        removing = []
        for family in FAMILIES:
            if "off_" + family in off[k]:
                kept[family] += 1
            else:
                removing.append(family)
        groups[", ".join(removing) or "none"] += 1
    print(
        "  still off with the family switched off: "
        + ", ".join("%s %d" % (f, kept[f]) for f in FAMILIES)
    )
    print("  by the families without which the point is not off:")
    for names, n in groups.most_common():
        print("    %d: %s" % (n, names))
    return default


def main():
    """Print the report and return the exit code."""
    new = points_off(sys.argv[1])
    new_default = report("new", new)
    if len(sys.argv) > 2:
        base = points_off(sys.argv[2])
        base_default = report("base", base)
        only_new = sorted(new_default - base_default)
        print(
            "off in the new run and not in the base: %d; off in the base and "
            "not in the new run: %d"
            % (len(only_new), len(base_default - new_default))
        )
        for seed, index in only_new[:40]:
            print(
                "  seed %d model %d: off in %s"
                % (seed, index, ", ".join(sorted(new[(seed, index)])))
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
