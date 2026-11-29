#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reduce the per-step result files of the task device-steps to two CSV files.

usage: reduce_device_steps.py <dir with the json files of step_bench> <out dir>

Input: gpu_presolve/results/gpu_s1_m0/device-steps/json of branch m0/device-steps
(commit b6907c1ac16577bcc50eebb70f30696fecd54f15). Machine of every second in them:
node viking-cr-194 (container 60e1dd75aaed), one H200.

Output:
  device_steps_reduced.csv  one line per step file: the integers the driver knows before
                            the step, the host seconds and the device seconds per form
  device_handover.csv       one line per instance that carries the hand-over block
"""

import csv
import glob
import json
import os
import sys

FORMS = ["rows_cols", "rows_sweep", "prop_cols", "prop_sweep", "prop_rows"]
PARTS = ["reset", "select", "find", "sort", "apply", "readback", "fold"]


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    steps = []
    hand = []
    for fn in sorted(glob.glob(os.path.join(src, "*.json"))):
        d = json.load(open(fn))
        row = {
            "instance": d["instance"],
            "family": d["family"],
            "call": d["call"],
            "step": d["step"],
            "host": d["host"],
            "load": d["load"].split()[0],
            "rows": d["nrows"],
            "cols": d["ncols"],
            "slots": d["slots"],
            "live_nnz": d["live_nnz"],
            "live_rows": d["live_rows"],
            "live_cols": d["live_cols"],
            "state_bytes": d["state_bytes"],
            "listed": d["listed"],
            "listed_live": d["listed_live"],
            "listed_entries": d["listed_entries"],
            "findings": d["host_result"]["findings"],
            "records": d["host_result"]["records"],
            "work_today": d["host_result"]["work_today"],
            "host_s": d["host_seconds"]["find_apply"]["smallest"],
            "host_median_s": d["host_seconds"]["find_apply"]["median"],
            "host_call_s": d["host_seconds"]["call"]["smallest"],
            "host_reps": d["host_seconds"]["find_apply"]["n"],
        }
        for f in d["forms"]:
            name = f["form"]
            if name not in FORMS:
                continue
            st = f["status"]
            row["step_work"] = st.get("work", "")
            row["touched_entries"] = st.get(
                "touched_entries", row.get("touched_entries", "")
            )
            row[name + "_s"] = f["seconds"]["step"]["smallest"]
            row[name + "_median_s"] = f["seconds"]["step"]["median"]
            row[name + "_launches"] = f["seconds"].get("launches", "")
            row[name + "_readbacks"] = f["seconds"].get("readbacks", "")
            if "fold" in f["seconds"]:
                row["fold_s"] = f["seconds"]["fold"]["smallest"]
            for p in PARTS:
                row[name + "_part_" + p] = (
                    f["seconds"].get("parts", {}).get(p, "")
                )
        steps.append(row)
        if "handover" in d:
            h = d["handover"]
            m = d.get("mocks") or {}
            hand.append(
                {
                    "instance": d["instance"],
                    "host": d["host"],
                    "load": d["load"].split()[0],
                    "rows": d["nrows"],
                    "cols": d["ncols"],
                    "slots": d["slots"],
                    "bytes": h["bytes"],
                    "down_pageable_s": h["down_pageable"][0],
                    "up_pageable_s": h["up_pageable"][0],
                    "down_pinned_s": h["down_pinned"][0],
                    "up_pinned_s": h["up_pinned"][0],
                    "down_pageable_create_s": h["down_pageable_create"][0],
                    "down_pinned_create_s": h["down_pinned_create"][0],
                    "launch_sync_s": (m.get("launch_sync") or [""])[0],
                    "launch_readback_s": (m.get("launch_readback") or [""])[0],
                    "step_launches_s": (m.get("step_launches") or [""])[0],
                }
            )
    keys = []
    for r in steps:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(
        os.path.join(out, "device_steps_reduced.csv"), "w", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(steps)
    with open(os.path.join(out, "device_handover.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hand[0].keys()))
        w.writeheader()
        w.writerows(hand)
    print("%d step files, %d hand-over blocks" % (len(steps), len(hand)))


if __name__ == "__main__":
    main()
