#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ident_stream.py <label> <out file> -- <command a> -- <command b>

Runs two identity tools (gprs_ident ... --verbose) side by side and compares their lines as
they come, model by model, without storing them. A line is
  <p> <profile> <seed> in <model hash> opt <mask> <sub mask> p<primal> | <status> <hash> fp ..
  rounds .. explicit .. rebuilds .. stack <hash> records .. dual .. red <rows> <cols> <nnz> |
  columns <8 values> | sub <findings per reduction> | [start] [family 0] ... [family 9]
with [calls work first_work findings records rows cols nnz] per family.
Every differing line is put into one class by the first of: input (the model or the options
differ: the two tools did not run the same thing), status, reduced model, record stack, flags
(fixed point, rounds, explicit rounds, rebuilds, dual findings), column statistics, findings
(findings, records or removals of a family, or the findings of a reduction), calls (the calls of
families only), work (work and first work only). For the classes calls and work the families
are listed. Writes the totals per profile and class, and up to 40 example lines per class.
"""

import collections
import subprocess
import sys

FAMILIES = [
    "start",
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "simple_probing",
    "singleton_cols",
    "dual_cols",
    "parallel_cols",
]


def split(line):
    head, sep, rest = line.partition(" | ")
    parts = rest.split(" | ")
    # parts: result, columns, sub, families
    fam = parts[3].strip().strip("[]").split("] [") if len(parts) > 3 else []
    return (
        head,
        parts[0].split(),
        parts[1].split() if len(parts) > 1 else [],
        parts[2].split() if len(parts) > 2 else [],
        [f.split() for f in fam],
    )


def classify(a, b):
    ha, ra, ca, sa, fa = split(a)
    hb, rb, cb, sb, fb = split(b)
    if ha != hb:
        return "input", ""
    # result: status hash fp N rounds N explicit N rebuilds N stack H records N dual N red r c n
    if ra[0] != rb[0]:
        return "status", ra[0] + ">" + rb[0]
    if ra[1] != rb[1] or ra[-3:] != rb[-3:]:
        return "reduced model", ""
    ia = ra.index("stack")
    if ra[ia + 1] != rb[ia + 1] or ra[ia + 3] != rb[ia + 3]:
        return "record stack", ""
    if ra != rb:
        return "flags", ""
    if ca != cb:
        return "column statistics", ""
    if sa != sb:
        return "findings", "sub"
    found = [FAMILIES[k] for k in range(len(fa)) if fa[k][3:] != fb[k][3:]]
    if found:
        return "findings", ",".join(found)
    calls = [FAMILIES[k] for k in range(len(fa)) if fa[k][0] != fb[k][0]]
    work = [FAMILIES[k] for k in range(len(fa)) if fa[k][1:3] != fb[k][1:3]]
    if calls:
        return "calls", ",".join(calls) + (
            "" if not work else " +work " + ",".join(work)
        )
    return "work", ",".join(work)


def main():
    label, out = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    assert rest[0] == "--"
    k = rest.index("--", 1)
    cmd_a, cmd_b = rest[1:k], rest[k + 1 :]
    pa = subprocess.Popen(
        cmd_a,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1 << 20,
    )
    pb = subprocess.Popen(
        cmd_b,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1 << 20,
    )
    lines = differ = 0
    by_class = collections.Counter()
    by_profile = collections.defaultdict(collections.Counter)
    detail = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    profile_lines = collections.Counter()
    while True:
        a = pa.stdout.readline()
        b = pb.stdout.readline()
        if not a and not b:
            break
        if not a or not b:
            by_class["one tool ended early"] += 1
            differ += 1
            break
        lines += 1
        profile = a.split(" ", 3)[1]
        profile_lines[profile] += 1
        if a == b:
            continue
        differ += 1
        c, d = classify(a.rstrip("\n"), b.rstrip("\n"))
        by_class[c] += 1
        by_profile[profile][c] += 1
        detail[c][d] += 1
        if len(examples[c]) < 40:
            examples[c].append((a.rstrip("\n"), b.rstrip("\n")))
    ea, eb = pa.stderr.read().strip(), pb.stderr.read().strip()
    ra, rb = pa.wait(), pb.wait()
    with open(out, "w") as f:
        f.write(
            "%s\na: %s\nb: %s\n" % (label, " ".join(cmd_a), " ".join(cmd_b))
        )
        f.write(
            "exit codes %d %d; stderr a: %s | b: %s\n"
            % (ra, rb, ea.replace("\n", " / "), eb.replace("\n", " / "))
        )
        f.write("lines %d differing %d\n" % (lines, differ))
        for c, n in by_class.most_common():
            f.write("  class %-18s %d\n" % (c, n))
            for d, m in detail[c].most_common(12):
                if d:
                    f.write("      %-60s %d\n" % (d, m))
        for p in profile_lines:
            f.write(
                "  profile %-20s lines %d differing %s\n"
                % (
                    p,
                    profile_lines[p],
                    dict(by_profile[p]) if by_profile[p] else 0,
                )
            )
        for c in examples:
            f.write("examples of class %s\n" % c)
            for a, b in examples[c][:40]:
                f.write("  a %s\n  b %s\n" % (a, b))
    print(
        "%s: lines %d differing %d %s | exit %d %d | %s | %s"
        % (
            label,
            lines,
            differ,
            dict(by_class),
            ra,
            rb,
            ea.replace("\n", " / ")[:160],
            eb.replace("\n", " / ")[:160],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
