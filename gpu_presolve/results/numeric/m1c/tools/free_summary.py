# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The oracle failures of a --free-singletons campaign in both positions.

Usage: free_summary.py <run factor> <run exact> [<classes.tsv>]

The two are directories of part files of tools/run_campaign.sh, written
with GPRS_FUZZ_LIST=1 on the same seeds: the engine with the rounded factor
(--pin subtraction_shift_factor) and with the exact shift. Prints, for each,
the models, those outside the class of the oracle and the failures: in all,
at the default options (the variants 0, 1 and 2 of a seed, which change no
option of the engine but a setting of simple probing) and by kind of
message; then the failures of the exact run that the other run does not
have, and, with the table of classify_failures.py, the failures of the
exact run by class and by profile.
"""

import glob
import os
import sys
from collections import Counter

KINDS = [
    ("presolve returned infeasible", "infeasible for a model with a point"),
    ("the reduced model is infeasible", "reduced model infeasible"),
    ("the reduced optimum", "another optimum"),
    ("feasible point", "a feasible point lost or off"),
    ("the postsolved", "a postsolved point off"),
]


def kind_of(message):
    """Return the kind of an oracle message."""
    for start, name in KINDS:
        if message.startswith(start):
            return name
    return "other: " + message[:40]


def read(directory):
    """Return models, outside-class counts and the failures of a run."""
    models = outside = base_outside = pairs = 0
    failures = {}
    for path in sorted(glob.glob(os.path.join(directory, "part.*.txt"))):
        for line in open(path, errors="replace"):
            w = line.split()
            if not w:
                continue
            if w[0] == "models":
                models += int(w[1])
                outside += int(w[9])
                base_outside += int(w[11])
            elif w[0] == "free_singletons":
                pairs += int(w[2])
            elif w[0] == "LIST":
                failures[(w[1], w[2])] = (
                    int(w[3].rstrip(":")),
                    line.split(": ", 1)[1].strip(),
                )
    return models, outside, base_outside, pairs, failures


def main():
    """Print the summary and return the exit code."""
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    runs = {}
    for name, directory in (("factor", sys.argv[1]), ("exact", sys.argv[2])):
        models, outside, base_outside, pairs, failures = read(directory)
        runs[name] = failures
        defaults = sum(1 for v, _ in failures.values() if v <= 2)
        kinds = Counter(kind_of(m) for _, m in failures.values())
        print(
            "%s: models %d, with a pair %d, outside the class of the oracle: "
            "base model %d, reduced model %d; oracle failures %d (1 in %.0f), "
            "of them at the default options (variants 0 to 2) %d"
            % (
                name,
                models,
                pairs,
                base_outside,
                outside,
                len(failures),
                models / max(1, len(failures)),
                defaults,
            )
        )
        for kind, count in kinds.most_common():
            print("    %-40s %d" % (kind, count))
    new = sorted(set(runs["exact"]) - set(runs["factor"]))
    print(
        "failures of the exact run that the factor run does not have: %d; "
        "failures of the factor run that the exact run does not have: %d"
        % (len(new), len(set(runs["factor"]) - set(runs["exact"])))
    )
    for key in new[:20]:
        print("    %s %s: %s" % (key[0], key[1], runs["exact"][key][1][:100]))
    if len(sys.argv) > 3:
        classes, profiles = Counter(), Counter()
        first = {}
        for line in open(sys.argv[3]):
            w = line.rstrip("\n").split("\t")
            if w[0] == "class":
                continue
            classes[w[0]] += 1
            profiles[w[1]] += 1
            first.setdefault(w[0], "%s %s" % (w[1], w[2]))
        print("the failures of the exact run by class:")
        for name, count in classes.most_common():
            print("    %-16s %6d   first: %s" % (name, count, first[name]))
        print(
            "by profile: "
            + ", ".join("%s %d" % (k, v) for k, v in sorted(profiles.items()))
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
