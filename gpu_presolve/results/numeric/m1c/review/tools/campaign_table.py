# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the campaign outputs of campaign_review.sh.

Usage: campaign_table.py <out dir of campaign_review.sh> [<name> ...]

For each run of the directory (base, factor, exact, or the names given):
the models, the oracle failures, the structure failures, the second
presolves that changed, the findings per family (the structure failures
also by what the oracle says of the result, and by the part of the check
that fails). Then, for every pair
(first run, other run): the failing seeds (lines LIST of gprs_fuzz, by
profile, seed and variant) that only one of the two has, and the findings
of the other as a share of the first.
"""

import re
import sys
from pathlib import Path


def read(directory):
    """Return the totals and the failing seeds of one run."""
    run = {
        "models": 0,
        "failures": 0,
        "outside": 0,
        "structure_failed": 0,
        "structure_alone": 0,
        "structure_both": 0,
        "structure_undecided": 0,
        "parts": {},
        "second": 0,
        "changed": 0,
        "findings": {},
        "seeds": {},
        "shifted": 0,
        "differ": 0,
        "largest": 0.0,
    }
    for part in sorted(Path(directory).glob("part.*.txt")):
        for line in open(part, errors="replace"):
            w = line.split()
            if not w:
                continue
            if w[0] == "LIST":
                key = (w[1], w[2], w[3].rstrip(":"))
                message = line.split(": ", 1)[1].strip()
                message = re.sub(r"-?\d+(\.\d+)?(e[-+]?\d+)?", "#", message)
                run["seeds"][key] = message
            elif w[0] == "models":
                run["models"] += int(w[1])
                run["failures"] += int(w[7])
                run["outside"] += int(w[11])
                at = w.index("findings")
                for k in range(at + 1, len(w), 2):
                    run["findings"][w[k]] = run["findings"].get(w[k], 0) + int(
                        w[k + 1]
                    )
            elif w[0] == "structure":
                run["structure_failed"] += int(w[4])
                run["structure_alone"] += int(w[w.index("alone") + 1])
                run["structure_both"] += int(w[w.index("both") + 1])
                run["structure_undecided"] += int(w[w.index("undecided") + 1])
            elif w[0] == "part" and len(w) >= 4 and w[2] == "x":
                part = " ".join(w[3:])
                run["parts"][part] = run["parts"].get(part, 0) + int(w[1])
            elif w[0] == "crush":
                run["second"] += int(w[w.index("second") + 1])
                run["changed"] += int(w[w.index("changed") + 1])
            elif w[0] == "subtractions":
                run["shifted"] += int(w[2])
                run["differ"] += int(w[4])
                run["largest"] = max(run["largest"], float(w[10]))
    return run


def main():
    """Print the table."""
    out = Path(sys.argv[1])
    names = sys.argv[2:] or [
        n for n in ("base", "factor", "exact") if (out / n).is_dir()
    ]
    runs = {n: read(out / n) for n in names}
    for n in names:
        r = runs[n]
        print(
            f"{n}: models {r['models']} oracle failures {r['failures']} "
            f"(listed {len(r['seeds'])}) base model outside the oracle class "
            f"{r['outside']} structure failures {r['structure_failed']} "
            f"(alone {r['structure_alone']}, with an oracle failure "
            f"{r['structure_both']}, on a model the oracle cannot decide "
            f"{r['structure_undecided']}; parts {r['parts']}) "
            f"second presolves {r['second']} changed {r['changed']} | "
            f"subtractions shifted {r['shifted']} side differs {r['differ']} "
            f"largest {r['largest']:g}"
        )
    first = names[0]
    a = runs[first]
    for n in names[1:]:
        b = runs[n]
        only_a = sorted(set(a["seeds"]) - set(b["seeds"]))
        only_b = sorted(set(b["seeds"]) - set(a["seeds"]))
        print(
            f"{n} against {first}: fails only in {first} {len(only_a)}, "
            f"only in {n} {len(only_b)}"
        )
        kinds = {}
        for key in only_b:
            kinds[b["seeds"][key]] = kinds.get(b["seeds"][key], 0) + 1
        for message, count in sorted(kinds.items(), key=lambda x: -x[1]):
            print(f"   only in {n}: {count} x {message}")
        for key in only_b[:12]:
            print("   seed", *key)
        shares = []
        for family, count in a["findings"].items():
            other = b["findings"].get(family, 0)
            if count != other:
                share = 100.0 * other / count if count else 0.0
                shares.append(f"{family} {count} -> {other} ({share:.3f}%)")
        print(
            "   findings that differ: "
            + ("; ".join(shares) if shares else "none")
        )
        with open(out / f"only_{n}_not_{first}.txt", "w") as f:
            for key in only_b:
                f.write(" ".join(key) + " | " + b["seeds"][key] + "\n")


if __name__ == "__main__":
    main()
