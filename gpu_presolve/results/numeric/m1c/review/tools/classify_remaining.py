# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Classify failing seeds of a --free-singletons campaign, one seed at a time.

Usage: classify_remaining.py <tree> <gprs_fuzz> <gprs_numeric> <campaign run dir>
                             <out prefix> <sample per class> <seed of the sample>
                             [gprs_fuzz flags of the run]

<campaign run dir>: a directory of part.*.txt files of gprs_fuzz with
GPRS_FUZZ_LIST=1 (campaign_review.sh). For every listed failure the seed is
run again alone (gprs_fuzz <seed> 1 --profile <p> <flags>):
  - with --subtraction-shift factor;
  - with one family off (GPRS_FUZZ_OFF): doubleton, parallel_rows,
    row_rules, tightening, singleton_cols, propagation.
The class of a seed is the first of those families whose switch makes the
oracle pass, in that order, or "none". Then <sample per class> seeds of each
class are judged exactly (tools/numeric/judge.py) on the model of the seed
(gprs_numeric gen) with the options of the seed (the O line "variant", or,
for a run with --switches, JUDGE_KIND=switches@<length of the table>).
Writes <out prefix>.classes.tsv and <out prefix>.judged.tsv and prints the
table. One process at a time.
"""

import os
import random
import subprocess
import sys
from pathlib import Path

FAMILIES = [
    "doubleton",
    "parallel_rows",
    "row_rules",
    "tightening",
    "singleton_cols",
    "propagation",
]


def failures(directory):
    """Return the listed failures of a run as (profile, seed, variant, message)."""
    out = []
    for part in sorted(Path(directory).glob("part.*.txt")):
        for line in open(part, errors="replace"):
            if line.startswith("LIST "):
                w = line.split()
                out.append(
                    (
                        w[1],
                        w[2],
                        w[3].rstrip(":"),
                        line.split(": ", 1)[1].strip(),
                    )
                )
    return out


def fails(fuzz, profile, seed, flags, env=None):
    """Return whether the oracle fails the seed."""
    e = dict(os.environ)
    if env:
        e.update(env)
    out = subprocess.run(
        [fuzz, seed, "1", "--profile", profile] + flags,
        capture_output=True,
        text=True,
        env=e,
    ).stdout
    for line in out.splitlines():
        w = line.split()
        if w and w[0] == "models":
            return int(w[7]) > 0
    return None


def main():
    """Classify and judge."""
    tree, fuzz, numeric, run, prefix = sys.argv[1:6]
    sample, seed = int(sys.argv[6]), int(sys.argv[7])
    flags = sys.argv[8:]
    sys.path.insert(0, tree + "/tools/numeric")
    import exact as X
    import judge as J

    # The options of a seed of a run with --switches are drawn from the table:
    # JUDGE_KIND=switches@<length of the table> in place of "variant".
    kind = os.environ.get("JUDGE_KIND", "variant")
    listed = failures(run)
    classes = {}
    rows = []
    for profile, s, variant, message in listed:
        with_factor = fails(
            fuzz, profile, s, flags + ["--subtraction-shift", "factor"]
        )
        cls = "none"
        for family in FAMILIES:
            if (
                fails(fuzz, profile, s, flags, {"GPRS_FUZZ_OFF": family})
                is False
            ):
                cls = family
                break
        rows.append((profile, s, variant, cls, with_factor, message))
        classes.setdefault(cls, []).append((profile, s, variant, with_factor))
    with open(prefix + ".classes.tsv", "w") as f:
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    print("%d failing seeds" % len(rows))
    rng = random.Random(seed)
    gen_flags = [
        x
        for x in flags
        if x in ("--singletons", "--columns", "--probing", "--free-singletons")
    ]
    judged = open(prefix + ".judged.tsv", "w")
    for cls in sorted(classes, key=lambda c: -len(classes[c])):
        members = classes[cls]
        also_factor = sum(1 for m in members if m[3])
        default_options = sum(1 for m in members if int(m[2]) <= 2)
        picked = rng.sample(members, min(sample, len(members)))
        entries = []
        for profile, s, variant, _ in picked:
            text = subprocess.run(
                [numeric, "gen", "x", profile, s] + gen_flags,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            model = X.load_tagged(text)
            entries.append(
                {
                    "id": "%s %s" % (profile, s),
                    "cls": cls,
                    "note": "",
                    "model": model,
                    "own": ["O seed %s %s" % (kind, s)],
                    "points": [],
                }
            )
        verdicts = {}
        if entries:
            report, _ = J.judge_entries(numeric, entries, "seed")
            for item in report:
                for r in item["results"]:
                    verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
                    why = "; ".join(
                        r.get("wrong_because")
                        or r.get("not_exact_because")
                        or []
                    )
                    judged.write(
                        "%s\t%s\t%s\t%s\t%s\t%s\n"
                        % (
                            cls,
                            item["id"],
                            r["status"],
                            r["verdict"],
                            item["exact"],
                            why,
                        )
                    )
        print(
            "%-15s %6d seeds, %6d of them fail with factor too, %6d at the default "
            "engine options (variants 0 to 2); judged %d: %s"
            % (
                cls,
                len(members),
                also_factor,
                default_options,
                len(entries),
                ", ".join("%s %d" % kv for kv in sorted(verdicts.items())),
            )
        )
    judged.close()


if __name__ == "__main__":
    main()
