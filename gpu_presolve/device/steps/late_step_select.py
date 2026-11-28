# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pick the first step and one late step per family of a step index.

Milestone M0 of the Stage 1 GPU plan, task device-steps (scratch). Reads
<instance>.steps.csv of a run with GPRS_STEP_SELECT=none and prints a value
for GPRS_STEP_SELECT: per family the first step of the first call, and one
late step: the step with the longest list after the first call of the
family, or, when the family has one call only, its last step with at least
100 listed rows (its last step otherwise). Steps that end the presolve are
left out.

    late_step_select.py <instance>.steps.csv
"""

import csv
import sys


def main():
    """Print the selection."""
    with open(sys.argv[1], newline="") as f:
        steps = [row for row in csv.DictReader(f) if row["outcome"] == "0"]
    chosen = []
    for family in ("rows", "prop"):
        own = [s for s in steps if s["family"] == family]
        if not own:
            continue
        picks = [own[0]]
        first_call = own[0]["call"]
        later = [s for s in own if s["call"] != first_call]
        if later:
            picks.append(max(later, key=lambda s: int(s["listed"])))
        else:
            rest = [s for s in own[1:] if int(s["listed"]) >= 100]
            if rest:
                picks.append(rest[-1])
            elif len(own) > 1:
                picks.append(own[-1])
        for pick in picks:
            item = "%s:%s:%s" % (family, pick["call"], pick["step"])
            if item not in chosen:
                chosen.append(item)
    print(",".join(chosen) if chosen else "none")


if __name__ == "__main__":
    main()
