# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""dump_model.py <seed> <family> <out file>: the model of tools/interplay.py for a seed, in the
format of the probe of the parallel-row attack (hex doubles).
"""

import sys

import interplay_lib as I


def tok(v, sign):
    if v is None:
        return "inf" if sign > 0 else "-inf"
    return float(v).hex()


m = I.build(int(sys.argv[1]), sys.argv[2])
lines = ["%d %d" % (len(m["cols"]), len(m["rows"]))]
for lo, hi, is_int, cost in m["cols"]:
    lines.append(
        "%s %s %d %s"
        % (tok(lo, -1), tok(hi, 1), 1 if is_int else 0, float(cost).hex())
    )
for entries, lo, hi in m["rows"]:
    lines.append(
        "%s %s %d %s"
        % (
            tok(lo, -1),
            tok(hi, 1),
            len(entries),
            " ".join(
                "%d %s" % (j, float(a).hex())
                for j, a in sorted(entries.items())
            ),
        )
    )
open(sys.argv[3], "w").write("\n".join(lines) + "\n")
I.spx.show(m)
