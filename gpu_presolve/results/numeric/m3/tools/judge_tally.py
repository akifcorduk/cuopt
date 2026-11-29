# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Counts of the exact judgements that judge_failures.sh wrote.

Usage: judge_tally.py <judged file>

A line is "<profile> <seed> <new|today> | class=<...> kind=<...> ...
oracle=<...> ..." (exact_judge.py). Prints, per position, the results by
whether the oracle of the campaign failed and by class and kind, and the
seeds whose class or kind differs between the two positions.
"""

import sys
from collections import Counter


def main():
    """Print the counts."""
    rows = {}
    for line in open(sys.argv[1]):
        head, _, rest = line.partition(" | ")
        profile, seed, side = head.split()
        fields = dict(w.split("=", 1) for w in rest.split() if "=" in w)
        oracle = "passes" if fields.get("oracle") == "ok" else "fails"
        kind = "%s %s" % (fields.get("class"), fields.get("kind"))
        rows.setdefault((profile, seed), {})[side] = (oracle, kind)
    print("%d seeds with an oracle failure in a position" % len(rows))
    for side in ("today", "new"):
        counts = Counter(v[side] for v in rows.values() if side in v)
        fails = sum(
            n for (oracle, _), n in counts.items() if oracle == "fails"
        )
        print("%s: oracle fails %d" % (side, fails))
        for (oracle, kind), n in sorted(counts.items()):
            print("  oracle %s, %s: %d" % (oracle, kind, n))
    moved = Counter()
    listed = []
    for key, v in sorted(rows.items()):
        if "today" in v and "new" in v and v["today"] != v["new"]:
            pair = "%s, %s -> %s, %s" % (v["today"] + v["new"])
            moved[pair] += 1
            listed.append("  %s %s: %s" % (key[0], key[1], pair))
    print(
        "differ between the positions (oracle, class kind): %d" % len(listed)
    )
    for pair, n in sorted(moved.items()):
        print("  %d x oracle %s" % (n, pair.replace("-> ", "-> oracle ")))
    for line in listed[:60]:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
