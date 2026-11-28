# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": the base mode against stored runs.

Usage: stored.py <out dir of run_modes.py> <summary.json of run_engine.py> ...

Compares the reduced-model hash of every instance of the base mode (pass 0)
with the stored runs that hold the instance, and names the instances that
no stored run holds.
"""

import json
import sys
from pathlib import Path


def main():
    """Print the comparison."""
    root = Path(sys.argv[1])
    mine = {
        p.stem: json.load(open(p))["hash"]
        for p in (root / "base" / "pass0").glob("*.json")
    }
    seen = {}
    for path in sys.argv[2:]:
        stored = {
            r["name"]: r["hash"] for r in json.load(open(path))["instances"]
        }
        common = [n for n in mine if n in stored]
        print(
            "%s: %d common, %d hashes equal"
            % (path, len(common), sum(mine[n] == stored[n] for n in common))
        )
        for n in common:
            seen[n] = seen.get(n, True) and mine[n] == stored[n]
    print(
        "%d of %d instances have a stored hash, all equal: %s, without one: %s"
        % (
            len(seen),
            len(mine),
            all(seen.values()),
            sorted(set(mine) - set(seen)),
        )
    )


if __name__ == "__main__":
    main()
