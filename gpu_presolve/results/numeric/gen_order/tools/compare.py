#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare two output directories of tools/generator_check.sh.

  compare.py <name a> <dir a> <name b> <dir b>

Prints, for the chunk hashes of gprs_ident (ident_chunks.txt: one line per
first seed, mode, set, profile and 1,000 seeds), the lines of both, the lines
that are equal and the lines that differ by profile; for the outputs of
gprs_fuzz (fuzz/<set>.txt and <set>.exit), per set whether the SHA-256 of the
two files are equal and, where they are not, the number of lines of each and
of lines that differ at the same position. The SHA-256 are computed here, on
the files as they are. Exit code 0 when everything is equal, 1 otherwise.
"""

import hashlib
import os
import sys


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def chunks(path):
    lines = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            # <first seed>.<mode>.<set> <index> <profile> <chunk first seed> <hash>
            words = line.split()
            if len(words) == 5:
                lines[tuple(words[:4])] = words[4]
    return lines


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    name_a, dir_a, name_b, dir_b = sys.argv[1:]
    a = chunks(os.path.join(dir_a, "ident_chunks.txt"))
    b = chunks(os.path.join(dir_b, "ident_chunks.txt"))
    keys = sorted(set(a) | set(b))
    equal = sum(1 for key in keys if a.get(key) == b.get(key))
    by_profile = {}
    runs = set()
    for key in keys:
        if a.get(key) != b.get(key):
            by_profile[key[2]] = by_profile.get(key[2], 0) + 1
            runs.add(key[0])
    print("%s against %s" % (name_a, name_b))
    print(
        "  gprs_ident: %d and %d chunk lines (1,000 models each), %d equal, %d differ"
        % (len(a), len(b), equal, len(keys) - equal)
    )
    for profile in sorted(by_profile):
        print(
            "    differ in profile %s: %d lines"
            % (profile, by_profile[profile])
        )
    if runs:
        print(
            "    in %d of %d runs (first seed, mode, set)"
            % (len(runs), len(set(k[0] for k in keys)))
        )
    print(
        "    SHA-256 of ident_chunks.txt: %s"
        % (
            "equal"
            if sha256(os.path.join(dir_a, "ident_chunks.txt"))
            == sha256(os.path.join(dir_b, "ident_chunks.txt"))
            else "not equal"
        )
    )
    differ = len(keys) - equal
    names = sorted(
        set(os.listdir(os.path.join(dir_a, "fuzz")))
        | set(os.listdir(os.path.join(dir_b, "fuzz")))
    )
    same_files = 0
    for name in names:
        path_a = os.path.join(dir_a, "fuzz", name)
        path_b = os.path.join(dir_b, "fuzz", name)
        if not os.path.exists(path_a) or not os.path.exists(path_b):
            print("  gprs_fuzz %s: in one directory only" % name)
            differ += 1
            continue
        if sha256(path_a) == sha256(path_b):
            same_files += 1
            continue
        differ += 1
        with open(path_a, encoding="utf-8") as f:
            lines_a = f.read().split("\n")
        with open(path_b, encoding="utf-8") as f:
            lines_b = f.read().split("\n")
        other = sum(1 for x, y in zip(lines_a, lines_b) if x != y)
        other += abs(len(lines_a) - len(lines_b))
        print(
            "  gprs_fuzz %s: SHA-256 not equal; %d and %d lines, %d differ"
            % (name, len(lines_a), len(lines_b), other)
        )
    print(
        "  gprs_fuzz: %d files (the output and the exit code of %d sets), %d with equal SHA-256"
        % (len(names), len(names) // 2, same_files)
    )
    print("  %s" % ("EQUAL" if differ == 0 else "NOT EQUAL"))
    return 0 if differ == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
