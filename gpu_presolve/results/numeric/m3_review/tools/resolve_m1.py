# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolves the conflicts of merge_m1.sh in the scratch merge of M1 and M3 (attack/merge).

Usage: resolve_m1.py <merge/gpu_presolve>

Per file the conflicts in order, each by a rule: "union" (the lines of M3, then those of M1),
"m3", "m1", or a function of the two blocks.
"""

import sys
from pathlib import Path


def options(m3, m1):
    """The option of M3, then the options of M1 with the end of the struct and its comment."""
    keep = [
        line
        for line in m3
        if "implied_band" in line or line.startswith("  //")
    ]
    return keep + [""] + m1


def in_range(m3, m1):
    """Both conditions of choices_in_range."""
    return [m3[0], m3[1].rstrip(";") + " &&"] + m1


def usage(m3, m1):
    """Both usage strings."""
    return [m3[0].replace(']";', '] "')] + m1


def names(m3, m1):
    """The name tables of M1 and the one of M3."""
    return m1 + [line for line in m3 if "implied_band_names" in line]


def named(m3, m1):
    """Both lists of named flags."""
    return [
        m1[0],
        m1[1].replace(");", ") ||"),
        '               flag("--implied-band");',
    ]


def written(m3, m1):
    """The option of M3 in write_options, then what M1 has there."""
    return m3 + m1


RULES = {
    "include/gprs/presolve.hpp": [options, in_range],
    "src/implied.hpp": ["union"],
    "tools/option_flags.hpp": ["union", usage, names, named, "union", written],
    "tools/gprs_numeric.cpp": ["union", "union", "m3"],
    "tools/gprs_fuzz.cpp": ["union", "union"],
    "tools/switch_values.hpp": ["union"],
}


def resolve(path, rules):
    """Rewrite the file without its conflict markers."""
    out, m3, m1, state, k = [], [], [], 0, 0
    for line in path.read_text().split("\n"):
        if line.startswith("<<<<<<< "):
            state, m3, m1 = 1, [], []
        elif line.startswith("=======") and state == 1:
            state = 2
        elif line.startswith(">>>>>>> ") and state == 2:
            rule = rules[k]
            k += 1
            if rule == "union":
                out += m3 + m1
            elif rule == "m3":
                out += m3
            elif rule == "m1":
                out += m1
            else:
                out += rule(m3, m1)
            state = 0
        elif state == 1:
            m3.append(line)
        elif state == 2:
            m1.append(line)
        else:
            out.append(line)
    assert k == len(rules), "%s: %d conflicts, %d rules" % (
        path,
        k,
        len(rules),
    )
    path.write_text("\n".join(out))


def main():
    """Resolve every file of RULES."""
    root = Path(sys.argv[1])
    for name, rules in RULES.items():
        resolve(root / name, rules)
        print("%s: %d conflicts resolved" % (name, len(rules)))


if __name__ == "__main__":
    main()
