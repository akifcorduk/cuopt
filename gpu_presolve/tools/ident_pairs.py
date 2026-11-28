# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two builds of tools/gprs_ident.cpp on random models, line by line.

Usage: ident_pairs.py <tag> <out dir> <first seed> <seeds per profile>
                      <ident a> <args a> <ident b> <args b>
                      [--modes default,primal]
                      [--kinds plain,singletons,columns,probing]

tools/run_ident.sh says whether two builds of the engine are one. This tool
says how they differ when they are not meant to be one: an engine with a
later rule switched off and its options at the values of the behaviour
before, against the engine before. <ident a> and <ident b> are two builds
of gprs_ident (run_ident.sh leaves them as <out dir>/ident_a and ident_b);
<args a> and <args b> are one string each with the --off and --set
arguments of that side, which may be empty.

Both tools run the random models of the campaign side by side (--verbose),
one pair of processes per kind and mode, and every pair of lines is
compared as it comes. A pair that differs is counted under the first of
these that applies:
  other model      the two tools did not run the same model (a defect of
                   the comparison, not of an engine)
  status           the status
  reduced model    the hash of the reduced model
  stack            the hash of the record stack
  result           fixed-point flag, rounds, rebuilds, records, dual
                   findings, sizes, column statistics, findings of a
                   reduction
  statistics       calls, findings, records or removals of a family
  work, parallel rows only
                   work and first work of the family parallel_rows and
                   nothing else
  work only        work and first work of families and nothing else
The option masks of the two sides are not compared: one side may have a
family switched off that the other does not have.

Appends to <out dir>/<tag>.txt one line per kind and mode (lines, lines
that differ by class, and by profile those that differ in more than work
units) and a line of totals; writes the first 400 pairs per kind and mode
that differ in more than work units to <out dir>/<tag>.diff.
"""

import subprocess
import sys

FLAGS = {
    "plain": [],
    "singletons": ["--singletons"],
    "columns": ["--columns"],
    "probing": ["--probing"],
}
# The statistics of a line: the start step, then the families in the order
# of namespace rule.
PARALLEL_ROWS = 5
CLASSES = [
    "other model",
    "status",
    "reduced model",
    "stack",
    "result",
    "statistics",
    "work, parallel rows only",
    "work only",
]
STORED = 400


def statistics(part):
    """Return the statistics of the start step and of every family."""
    return [t.split() for t in part.strip("[] ").split("] [")]


def classify(line_a, line_b):
    """Return the class of the difference, or None, with profile and seed."""
    parts_a = line_a.rstrip("\n").split(" | ")
    parts_b = line_b.rstrip("\n").split(" | ")
    # <index> <profile> <seed> in <hash> opt <mask> <sub mask> p<mode>
    head_a, head_b = parts_a[0].split(), parts_b[0].split()
    profile, seed = head_a[1], head_a[2]
    if head_a[:5] != head_b[:5] or head_a[7] != head_b[7]:
        return "other model", profile, seed
    result_a, result_b = parts_a[1].split(), parts_b[1].split()
    if result_a[0] != result_b[0]:
        return "status", profile, seed
    if result_a[1] != result_b[1]:
        return "reduced model", profile, seed
    stack_a = result_a[result_a.index("stack") + 1]
    stack_b = result_b[result_b.index("stack") + 1]
    if stack_a != stack_b:
        return "stack", profile, seed
    if parts_a[1:4] != parts_b[1:4]:
        return "result", profile, seed
    stats_a, stats_b = statistics(parts_a[4]), statistics(parts_b[4])
    if len(stats_a) != len(stats_b):
        return "statistics", profile, seed
    families = set()
    work_only = True
    for k, (a, b) in enumerate(zip(stats_a, stats_b)):
        if a == b:
            continue
        families.add(k)
        # calls, work, first work, findings, records, three removals
        if a[0] != b[0] or a[3:] != b[3:]:
            work_only = False
    if not families:
        return None, profile, seed
    if not work_only:
        return "statistics", profile, seed
    if families == {PARALLEL_ROWS}:
        return "work, parallel rows only", profile, seed
    return "work only", profile, seed


def ordered(counts):
    """Return the counts in the order of CLASSES."""
    return {k: counts[k] for k in CLASSES if k in counts}


def main():
    """Run the comparison and return the exit code."""
    if len(sys.argv) < 9:
        sys.exit(__doc__)
    tag, out, first, count, tool_a, args_a, tool_b, args_b = sys.argv[1:9]
    modes, kinds = ["default", "primal"], list(FLAGS)
    if "--modes" in sys.argv:
        modes = sys.argv[sys.argv.index("--modes") + 1].split(",")
    if "--kinds" in sys.argv:
        kinds = sys.argv[sys.argv.index("--kinds") + 1].split(",")
    total = differing = 0
    bad = False
    grand = {}
    with (
        open("%s/%s.txt" % (out, tag), "a") as summary,
        open("%s/%s.diff" % (out, tag), "w") as diff,
    ):
        summary.write(
            "%s: a = %s [%s] | b = %s [%s] | first seed %s, %s seeds per"
            " profile\n" % (tag, tool_a, args_a, tool_b, args_b, first, count)
        )
        for mode in modes:
            for kind in kinds:
                common = ["random", first, count, mode, "--verbose"]
                common += FLAGS[kind]
                a = subprocess.Popen(
                    [tool_a] + common + args_a.split(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                b = subprocess.Popen(
                    [tool_b] + common + args_b.split(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                lines = differ = stored = 0
                classes, profiles = {}, {}
                for line_a, line_b in zip(a.stdout, b.stdout):
                    lines += 1
                    if line_a == line_b:
                        continue
                    what, profile, seed = classify(line_a, line_b)
                    if what is None:
                        continue
                    differ += 1
                    classes[what] = classes.get(what, 0) + 1
                    grand[what] = grand.get(what, 0) + 1
                    if what.startswith("work"):
                        continue
                    profiles[profile] = profiles.get(profile, 0) + 1
                    if stored < STORED:
                        stored += 1
                        diff.write(
                            "%s %s %s %s: %s\n  a %s  b %s"
                            % (mode, kind, profile, seed, what, line_a, line_b)
                        )
                unread = len(a.stdout.read()) + len(b.stdout.read())
                codes = (a.wait(), b.wait())
                bad = bad or unread != 0 or codes != (0, 0) or lines == 0
                bad = bad or "other model" in classes
                total += lines
                differing += differ
                summary.write(
                    "%s %s %s: lines %d differing %d %s | beyond work units,"
                    " by profile %s | exit codes %d %d, unread %d\n"
                    % (
                        tag,
                        mode,
                        kind,
                        lines,
                        differ,
                        ordered(classes),
                        profiles,
                        codes[0],
                        codes[1],
                        unread,
                    )
                )
                summary.flush()
        summary.write(
            "%s total: lines %d differing %d %s\n"
            % (tag, total, differing, ordered(grand))
        )
    print(
        "%s: lines %d differing %d %s"
        % (tag, total, differing, ordered(grand))
    )
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
