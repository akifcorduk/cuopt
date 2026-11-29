# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run tools/numeric/campaign.py with every tally named.

Usage: g3_campaign.py <tools/numeric directory> <arguments of campaign.py>

campaign.py of the engine before the milestones M1 and M3 has no name for
one outcome: the probe of an infeasible reduced model that the exact solver
neither solves nor finds infeasible (unbounded, or the node limit). Its
tally then has the key None and the totals of the seed cannot be written:
json.dump with sorted keys ends with a TypeError after the whole seed is
judged (seed 3102, 100,000 models, all option sets). The milestones M1 and
M3 each repair that line of campaign.py in their own way; this step leaves
the file to them and names the key here, "handed_probe_not_solved" as M3
does, on the item that campaign.run_seed returns. Nothing else differs:
the verdicts, the wrong results and the other totals are those of
campaign.py.
"""

import os
import sys


def named(value):
    """Return the value with every dict key None named."""
    if isinstance(value, dict):
        return {
            ("handed_probe_not_solved" if k is None else k): named(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [named(v) for v in value]
    return value


def main():
    """Run campaign.main with the wrapped run_seed."""
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    sys.path.insert(0, os.path.abspath(sys.argv[1]))
    import campaign

    run_seed = campaign.run_seed

    def wrapped(*args, **kwargs):
        item, wrong, verdicts = run_seed(*args, **kwargs)
        return named(item), wrong, verdicts

    campaign.run_seed = wrapped
    sys.argv = [os.path.join(sys.argv[1], "campaign.py")] + sys.argv[2:]
    return campaign.main()


if __name__ == "__main__":
    sys.exit(main())
