# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Table of the campaign runs of the integration, from the outputs of their processes.

Usage: camp_table.py <campaign dir> <tag>...

For each run <campaign dir>/<tag>/part.*.txt: the processes that finished (a
process that an assertion stops prints no totals), the models, and every
verdict of tools/gprs_fuzz.cpp: oracle failures, failures of the structure
check, oracle failures that the structure check missed, second presolves of a
fixed point and those that changed it, side points and accepted points that
failed, and the models that the oracle does not judge. The exit code of
tools/run_campaign.sh was not recorded by the driver (its log line took the
code of another command), so the verdict of a run is taken from here.
"""

import glob
import sys


def main():
    """Print one block per run and the totals."""
    root = sys.argv[1]
    total = {}
    for tag in sys.argv[2:]:
        parts = sorted(glob.glob("%s/%s/part.*.txt" % (root, tag)))
        s = dict.fromkeys(
            [
                "finished",
                "models",
                "oracle",
                "reduced_outside",
                "base_outside",
                "structure_failed",
                "structure_alone",
                "missed",
                "missed_no_model",
                "second",
                "second_changed",
                "side_results",
                "side_failed",
                "accepted",
                "accepted_infeasible",
                "accepted_rejected",
                "listed",
                "skew_models",
                "skew_rows",
                "skew_cols",
            ],
            0,
        )
        for path in parts:
            for line in open(path, errors="replace"):
                w = line.split()
                if not w:
                    continue
                if w[0] == "models":
                    s["models"] += int(w[1])
                    s["oracle"] += int(w[7])
                    s["reduced_outside"] += int(w[9])
                    s["base_outside"] += int(w[11])
                elif w[0] == "structure":
                    s["finished"] += 1
                    s["structure_failed"] += int(w[4])
                    s["structure_alone"] += int(w[6])
                    s["missed"] += int(w[8])
                    s["missed_no_model"] += int(w[10])
                elif w[0] == "crush":
                    s["second"] += int(w[12])
                    s["second_changed"] += int(w[14])
                elif w[0] == "sides":
                    s["side_results"] += int(w[2])
                    s["side_failed"] += int(w[6])
                elif w[0] == "accepted":
                    s["accepted"] += int(w[2])
                    s["accepted_infeasible"] += int(w[4])
                    s["accepted_rejected"] += int(w[8])
                elif w[0] == "LIST":
                    s["listed"] += 1
                elif w[0] == "skew":
                    s["skew_models"] += int(w[2])
                    s["skew_rows"] += int(w[4])
                    s["skew_cols"] += int(w[6])
        print(
            "%s: processes finished %d of %d, models %d, oracle failures %d "
            "(listed %d), structure check failed %d (alone %d), oracle "
            "failures that the structure check missed %d with a reduced "
            "model and %d without, second presolves %d changed %d, side "
            "results %d failed %d, accepted presolves %d infeasible %d "
            "rejected %d, not judged: reduced model outside the class %d, "
            "base model outside %d"
            % (
                tag,
                s["finished"],
                len(parts),
                s["models"],
                s["oracle"],
                s["listed"],
                s["structure_failed"],
                s["structure_alone"],
                s["missed"],
                s["missed_no_model"],
                s["second"],
                s["second_changed"],
                s["side_results"],
                s["side_failed"],
                s["accepted"],
                s["accepted_infeasible"],
                s["accepted_rejected"],
                s["reduced_outside"],
                s["base_outside"],
            )
            + (
                ", skew: models %d rows %d singleton columns %d"
                % (s["skew_models"], s["skew_rows"], s["skew_cols"])
                if s["skew_models"]
                else ""
            )
        )
        for k, v in s.items():
            total[k] = total.get(k, 0) + v
    print(
        "total of %d runs: models %d, oracle failures %d, structure failures "
        "%d, second presolves %d changed %d, side results failed %d, accepted "
        "infeasible %d rejected %d, processes finished %d"
        % (
            len(sys.argv) - 2,
            total["models"],
            total["oracle"],
            total["structure_failed"],
            total["second"],
            total["second_changed"],
            total["side_failed"],
            total["accepted_infeasible"],
            total["accepted_rejected"],
            total["finished"],
        )
    )


main()
