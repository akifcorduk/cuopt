#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tables.py <scratch>: the copies of the campaign's tables in tools/gprs_ident.cpp against
tools/gprs_fuzz.cpp of the merged tree, and each parent's tables against the merged ones.

A function is cut from its signature line to the first line that is "}" in column 0. The copies
are compared after two normalisations that the identity tool needs to compile against an older
tree: the qualifier gprs_tools:: is dropped and set_<option>(o, <v>, 0) is read as
o.<option> = <v>. Comment lines are dropped.
"""

import re
import sys

S = sys.argv[1]


def text(engine, rel):
    return open("%s/export/%s/gpu_presolve/%s" % (S, engine, rel)).read()


def cut(src, signature):
    i = src.find(signature)
    if i < 0:
        return None
    j = src.find("\n}\n", i)
    body = src[i : j + 3]
    out = []
    for line in body.split("\n"):
        if line.strip().startswith("//"):
            continue
        line = line.replace("gprs_tools::", "")
        line = re.sub(r"set_(\w+)\(o, ([^,]+), 0\);", r"o.\1 = \2;", line)
        out.append(line)
    return "\n".join(out)


def table(src, start):
    i = src.find(start)
    if i < 0:
        return None
    j = src.find("\n};\n", i)
    return src[i : j + 4]


functions = [
    "std::vector<profile_t> profiles()",
    "case_t add_singletons(",
    "generator_options_t with_columns(",
    "generator_options_t with_probing(",
    "options_t variant(uint64_t seed)",
]
fuzz = text("merged", "tools/gprs_fuzz.cpp")
ident = text("merged", "tools/gprs_ident.cpp")
print("merged gprs_ident.cpp against merged gprs_fuzz.cpp:")
for f in functions:
    a, b = cut(fuzz, f), cut(ident, f)
    print(
        "  %-45s %s (%d lines)"
        % (
            f,
            "equal" if a == b and a is not None else "DIFFER",
            0 if a is None else a.count("\n"),
        )
    )
    if a != b and a and b:
        la, lb = a.split("\n"), b.split("\n")
        for x, y in zip(la, lb):
            if x != y:
                print("      fuzz : " + x)
                print("      ident: " + y)
# The loop that makes the model of a seed, in both tools.
for name, src in (("fuzz", fuzz), ("ident", ident)):
    for line in src.split("\n"):
        if (
            "scale_pair_case(seed)" in line
            or "scale_chain_case(seed" in line
            or "oracle::generate(seed" in line
            or "add_singletons(c, seed" in line
            or "with_probing(generator" in line
            or "with_columns(profile.options)" in line
        ):
            print("  %-5s | %s" % (name, line.strip()))

print("each parent against the merged gprs_fuzz.cpp:")
for engine in ["sw", "sp", "pr"]:
    src = text(engine, "tools/gprs_fuzz.cpp")
    for f in functions:
        a, b = cut(src, f), cut(fuzz, f)
        if a is None:
            print("  %s %-45s not in the parent" % (engine, f))
            continue
        if a == b:
            print("  %s %-45s equal" % (engine, f))
            continue
        la, lb = a.split("\n"), b.split("\n")
        # A prefix: the lines of the parent in order inside the merged function.
        k = 0
        for line in lb:
            if k < len(la) and line == la[k]:
                k += 1
        extra = [x for x in lb if x not in la]
        print(
            "  %s %-45s %s; merged has %d more lines"
            % (
                engine,
                f,
                "parent lines kept in order"
                if k == len(la)
                else "PARENT LINE %d MISSING: %s" % (k, la[k]),
                len(lb) - len(la),
            )
        )
    sv = table(src, "const switch_value_t switch_values[] = {")
    mv = table(fuzz, "const switch_value_t switch_values[] = {")
    if sv is not None:
        print(
            "  %s switch_values: %s"
            % (
                engine,
                "equal"
                if sv == mv
                else ("prefix" if mv.startswith(sv[:-4]) else "DIFFER"),
            )
        )
    # Profile names in order.
    names = re.findall(
        r'list\.push_back\(\{("?[\w_]+"?),', cut(src, functions[0])
    )
    mnames = re.findall(
        r'list\.push_back\(\{("?[\w_]+"?),', cut(fuzz, functions[0])
    )
    print(
        "  %s profiles %d, a prefix of the merged %d: %s"
        % (engine, len(names), len(mnames), names == mnames[: len(names)])
    )
print(
    "merged profiles:",
    " ".join(
        re.findall(
            r'list\.push_back\(\{("?[\w_]+"?),', cut(fuzz, functions[0])
        )
    ),
)
print(
    "merged switch_values entries:",
    len(
        re.findall(
            r'^  \{"',
            table(fuzz, "const switch_value_t switch_values[] = {"),
            re.M,
        )
    ),
)
