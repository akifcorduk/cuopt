# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": reduced-model hashes of two modes.

Usage: pairs.py <out dir of run_modes.py> <mode a>:<mode b> ...

Prints, per pair, the number of instances that both modes ran in pass 0 and
the names whose reduced-model hash differs.
"""

import json
import sys
from pathlib import Path


def hashes(root, mode):
    """Return {instance: hash} of pass 0 of the mode."""
    return {
        p.stem: json.load(open(p))["hash"]
        for p in (root / mode / "pass0").glob("*.json")
    }


def main():
    """Print the pairs."""
    root = Path(sys.argv[1])
    for pair in sys.argv[2:]:
        a, b = pair.split(":")
        ha, hb = hashes(root, a), hashes(root, b)
        common = sorted(set(ha) & set(hb))
        differ = [n for n in common if ha[n] != hb[n]]
        print(
            "%s against %s: %d instances, %d equal, differ: %s"
            % (a, b, len(common), len(common) - len(differ), differ)
        )


if __name__ == "__main__":
    main()
