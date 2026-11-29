# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Jobs for pool.sh: every option set at the defaults and with each value pinned, same seeds.

  python3 make_skew_jobs.py <gprs_fuzz> <out dir> <first seed> <seeds per profile>
                            <set>... -- <value>...

A set is a name and the options of gprs_fuzz, as "name:--skew --columns". The run at the
defaults and the runs with a pinned value of one set share the seeds, so that the failure lines
(GPRS_FUZZ_LIST=1) can be compared seed by seed: a failure that the run at the defaults has as
well is not the value's. Set k starts at <first seed> + k * 1e9.
"""

import sys

fuzz, out, first, count = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    sys.argv[4],
)
rest = sys.argv[5:]
sets, values = rest[: rest.index("--")], rest[rest.index("--") + 1 :]
for k, item in enumerate(sets):
    name, options = item.split(":", 1)
    seed = first + k * 1000000000
    for value in ["default"] + values:
        pin = "" if value == "default" else " --pin " + value
        print(
            "%s/%s/%s.txt|GPRS_FUZZ_LIST=1 %s %d %s %s%s"
            % (out, name, value, fuzz, seed, count, options, pin)
        )
