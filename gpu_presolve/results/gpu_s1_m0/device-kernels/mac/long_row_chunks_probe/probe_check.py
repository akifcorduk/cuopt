# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Count the rows whose activities the probe GPRS_PROBE_LONG_ROW_CHUNKS changes.

Runs probe_check with the switch off and on over the dumps that have rows above
8,192 entries and counts the rows whose activity words, and whose activities
hi + lo, differ.
"""

import json
import os
import subprocess
import sys

S = (
    "/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/"
    "c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad"
)
D = S + "/gpu_s1_m0/device-kernels"
rows = [json.loads(line) for line in open(sys.argv[1])]
total = {"instances": 0, "rows": 0, "bits_differ": 0, "value_differ": 0}
for r in rows:
    if r["row_classes"][7][0] == 0:
        continue
    name = r["instance"].replace(".csr", "")
    path = S + "/csr_dumps_bench/" + name + ".csr"
    env = dict(os.environ)
    env.pop("GPRS_PROBE_LONG_ROW_CHUNKS", None)
    off = subprocess.run(
        [D + "/probe_check", path], capture_output=True, text=True, env=env
    )
    env["GPRS_PROBE_LONG_ROW_CHUNKS"] = "1"
    on = subprocess.run(
        [D + "/probe_check", path], capture_output=True, text=True, env=env
    )
    a, b = off.stdout.splitlines(), on.stdout.splitlines()
    assert len(a) == len(b) == r["row_classes"][7][0], (name, len(a), len(b))
    bits = sum(1 for x, y in zip(a, b) if x.split()[2:6] != y.split()[2:6])
    value = sum(1 for x, y in zip(a, b) if x.split()[6:] != y.split()[6:])
    print(
        "%-22s long rows %5d  activity words differ %5d  hi + lo differ %5d"
        % (name, len(a), bits, value)
    )
    total["instances"] += 1
    total["rows"] += len(a)
    total["bits_differ"] += bits
    total["value_differ"] += value
print(total)
