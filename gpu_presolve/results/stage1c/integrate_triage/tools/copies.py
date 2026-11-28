# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the copies of the campaign's tables in the identity tool.

Usage: copies.py <gprs_fuzz.cpp> <gprs_ident.cpp>

The functions of the campaign tool that the identity tool holds as copies are
compared text for text, comments and blank lines left out. From the merge of
the three works of milestone M2 (s1c_m2_merge3), unchanged.
"""

import re
import sys

NAMES = [
    ("std::vector<profile_t> profiles()", "profiles"),
    ("case_t add_singletons(", "add_singletons"),
    ("generator_options_t with_columns(", "with_columns"),
    ("generator_options_t with_probing(", "with_probing"),
    ("options_t variant(", "variant"),
]


def body(text, head):
    """The function that starts with head, up to the closing brace at column 0."""
    start = text.index("\n" + head) + 1
    end = text.index("\n}\n", start) + 3
    lines = []
    for line in text[start:end].split("\n"):
        line = re.sub(r"\s*//.*$", "", line).rstrip()
        if line:
            lines.append(line)
    return lines


fuzz, ident = open(sys.argv[1]).read(), open(sys.argv[2]).read()
bad = 0
for head, name in NAMES:
    a, b = body(fuzz, head), body(ident, head)
    same = a == b
    bad += not same
    print(
        "%-16s %3d lines in the campaign tool, %3d in the identity tool: %s"
        % (name, len(a), len(b), "equal" if same else "DIFFERENT")
    )
    if not same:
        import difflib

        for d in difflib.unified_diff(a, b, lineterm="", n=0):
            print("   ", d)
sys.exit(1 if bad else 0)
