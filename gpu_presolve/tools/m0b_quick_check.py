# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A first look at the untimed check pass of tools/m0b_time.py (branch m0b/batch-time).

    m0b_quick_check.py <result dir>

Per set: runs and errors per side, whether O gives P's status, sizes and hash
on every instance, and how many hashes of B and T differ from P's.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def key(report):
    """Return status, sizes and hash of a report."""
    r = report["reduced"]
    return (report["status"], r["rows"], r["cols"], r["nnz"], report["hash"])


def main():
    """Print the look."""
    root = Path(sys.argv[1]) / "check"
    for path in sorted(root.glob("*.runs.jsonl")):
        runs = defaultdict(dict)
        errors = defaultdict(list)
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                print("bad line in", path.name)
                continue
            if "report" in r:
                runs[r["instance"]][r["side"]] = r
            else:
                errors[r["side"]].append((r["instance"], r.get("error", "")[-200:]))
        sides = sorted({s for v in runs.values() for s in v} | set(errors))
        print("== %s: %d instances, sides %s" % (path.name, len(runs), " ".join(sides)))
        for side in sides:
            have = [n for n in runs if side in runs[n]]
            seconds = sum(runs[n][side]["report"]["seconds"] for n in have)
            wall = max((runs[n][side]["wall"] for n in have), default=0.0)
            print(
                "   %-5s %3d runs, %d errors, engine seconds %.1f, longest wall %.0f s"
                % (side, len(have), len(errors[side]), seconds, wall)
            )
            for name, text in errors[side]:
                print("      ERROR %s: %s" % (name, text.replace("\n", " | ")))
        for a, b in (("O", "P"), ("B", "O"), ("T", "P"), ("BA", "B"), ("B7", "P"), ("F232", "O")):
            both = [n for n in runs if a in runs[n] and b in runs[n]]
            if not both:
                continue
            differ = [
                n
                for n in both
                if key(runs[n][a]["report"]) != key(runs[n][b]["report"])
            ]
            sizes = [
                n
                for n in differ
                if key(runs[n][a]["report"])[:4] != key(runs[n][b]["report"])[:4]
            ]
            print(
                "   %s against %s: %d instances, %d differ (%d in status or size): %s"
                % (a, b, len(both), len(differ), len(sizes), " ".join(sorted(differ)[:30]))
            )


if __name__ == "__main__":
    main()
