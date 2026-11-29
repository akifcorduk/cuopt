#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stored failing seeds of the profiles scale_chain and scale_pair.

  stored_seeds.py [--skip <text>] <results dir> [<catalogue file or dir> ...]

Reads every text file below the directories given and lists the lines that
name a seed of one of the two profiles as a failure of a campaign tool:
  FAIL | ACCEPTED | SIDES | SECOND | STRUCTURE-ONLY | MISSED | MISSED-RELAXED
      profile <profile> seed <seed> ...     (gprs_fuzz)
  LIST <profile> <seed> ...                 (gprs_fuzz with GPRS_FUZZ_LIST)
and every other line that names one of the two profiles next to a number of
nine or more digits (a seed in a note), without the chunk lines of gprs_ident
and the tally lines of a campaign summary, which are counted. Output: one
line per directory, verdict and profile with the count of lines, of distinct
seeds and the smallest and largest seed; the other lines in full; and, for
the question whether the model of a failing seed exists as a file, every
file that names one of the failing seeds outside a failure line, with the
seeds it names (in its name or in its text).

The failure lines are also counted by what they name behind the variant: the
presolve that was judged and the values that were pinned or drawn.

--skip leaves out every file whose path holds the text (the directory of this
script's own output, which names the seeds again).

A campaign prints a failure line for the first failures of a process only, so
the script also reads the tallies of the verdicts that judge the two profiles
(sides and accepted of gprs_fuzz, and the same lines of a campaign summary):
per directory the tally lines and those with a failure count above zero.
"""

import os
import re
import sys

PROFILES = ("scale_chain", "scale_pair")
VERDICT = re.compile(
    r"\b(FAIL|ACCEPTED|SIDES|SECOND|STRUCTURE-ONLY|MISSED-RELAXED|MISSED) profile "
    r"(scale_chain|scale_pair) seed (\d+) variant \d+([^:]*)"
)
LISTED = re.compile(r"\bLIST (scale_chain|scale_pair) (\d+)")
NUMBER = re.compile(r"\b\d{9,}\b")
CHUNK = re.compile(r"^\d+ scale_(chain|pair) \d+ [0-9a-f]{16}$")
TALLY = re.compile(r"(side points \(profiles|accepted points \(profile)")
# The tallies of the verdicts sides and accepted, with their failure counts.
COUNTS = [
    re.compile(r"\bsides results \d+ points \d+ failed (\d+)"),
    re.compile(
        r"\baccepted models \d+ infeasible (\d+) exact \d+ rejected (\d+)"
    ),
    re.compile(
        r"side points \(profiles .* results with a point that failed (\d+)"
    ),
    re.compile(
        r"accepted points \(profile .* reported infeasible (\d+) .* rejected by the reduced "
        r"model (\d+)"
    ),
]


def files_below(top):
    if os.path.isfile(top):
        yield top
        return
    for folder, _, names in os.walk(top):
        for name in sorted(names):
            yield os.path.join(folder, name)


def main():
    tops = sys.argv[1:]
    skip = None
    if len(tops) >= 2 and tops[0] == "--skip":
        skip = tops[1]
        tops = tops[2:]
    if not tops:
        sys.exit(__doc__)
    groups = {}
    # By what a failure line names behind the variant (the presolve and the pinned or drawn
    # values): lines.
    ways = {}
    notes = []
    seeds = set()
    scanned = 0
    chunk_lines = 0
    tally_lines = 0
    # By file: the long numbers outside failure lines, and those of its name.
    mentions = {}
    # By directory: tally lines, and those with a failure.
    tallies = {}
    for top in tops:
        for path in files_below(top):
            if skip and skip in path:
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    lines = f.read().split("\n")
            except (UnicodeDecodeError, OSError):
                continue
            scanned += 1
            named = set(int(n) for n in NUMBER.findall(os.path.basename(path)))
            for number, line in enumerate(lines, 1):
                for pattern in COUNTS:
                    match = pattern.search(line)
                    if match:
                        tally = tallies.setdefault(
                            os.path.dirname(path), [0, 0]
                        )
                        tally[0] += 1
                        tally[1] += any(
                            int(group) > 0 for group in match.groups()
                        )
                if "scale_chain" not in line and "scale_pair" not in line:
                    named.update(int(n) for n in NUMBER.findall(line))
                    continue
                found = False
                for match in VERDICT.finditer(line):
                    key = (
                        os.path.dirname(path),
                        match.group(1),
                        match.group(2),
                    )
                    groups.setdefault(key, []).append(int(match.group(3)))
                    how = (
                        match.group(4).strip(" ,")
                        or "the options of the seed alone"
                    )
                    ways[how] = ways.get(how, 0) + 1
                    seeds.add(int(match.group(3)))
                    found = True
                for match in LISTED.finditer(line):
                    key = (os.path.dirname(path), "LIST", match.group(1))
                    groups.setdefault(key, []).append(int(match.group(2)))
                    seeds.add(int(match.group(2)))
                    found = True
                if found:
                    continue
                named.update(int(n) for n in NUMBER.findall(line))
                if CHUNK.match(line.strip()):
                    chunk_lines += 1
                elif TALLY.search(line):
                    tally_lines += 1
                elif NUMBER.search(line):
                    notes.append(
                        "%s:%d: %s" % (path, number, line.strip()[:300])
                    )
            if named:
                mentions[path] = named
    print("files read: %d" % scanned)
    print()
    print("failure lines by directory, verdict and profile:")
    total = 0
    for key in sorted(groups):
        values = groups[key]
        total += len(values)
        print(
            "  %s  %s %s: %d lines, %d seeds, %d to %d"
            % (
                key[0],
                key[1],
                key[2],
                len(values),
                len(set(values)),
                min(values),
                max(values),
            )
        )
    print("  in all: %d lines, %d distinct seeds" % (total, len(seeds)))
    by_profile = {}
    for key, values in groups.items():
        by_profile.setdefault(key[2], set()).update(values)
    for profile in PROFILES:
        print(
            "  %s: %d distinct seeds"
            % (profile, len(by_profile.get(profile, ())))
        )
    print("  by presolve and values that the line names:")
    for how in sorted(ways):
        print("    %d lines: %s" % (ways[how], how))
    print()
    print(
        "other lines that name a profile next to a long number (%d; left out: %d chunk lines of "
        "gprs_ident, %d tally lines of campaign summaries):"
        % (len(notes), chunk_lines, tally_lines)
    )
    for note in notes:
        print("  " + note)
    print()
    print("files that name a failing seed outside a failure line:")
    count = 0
    for path in sorted(mentions):
        both = sorted(mentions[path] & seeds)
        if both:
            count += 1
            print("  %s: %s" % (path, " ".join(str(seed) for seed in both)))
    print("  in all: %d files" % count)
    print()
    print(
        "tallies of the verdicts sides and accepted, by directory: tally lines, and those "
        "with a failure count above zero:"
    )
    lines = sum(tally[0] for tally in tallies.values())
    for folder in sorted(tallies):
        print(
            "  %-64s %4d %4d%s"
            % (
                folder,
                tallies[folder][0],
                tallies[folder][1],
                "  FAILURES" if tallies[folder][1] > 0 else "",
            )
        )
    print(
        "  in all: %d tally lines in %d directories, %d of them with a failure, in %d directories"
        % (
            lines,
            len(tallies),
            sum(tally[1] for tally in tallies.values()),
            sum(1 for tally in tallies.values() if tally[1] > 0),
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
