# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Prints one CSV line per result JSON of the slot b run (instance, side, and the seconds the deck uses).
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
print(
    "instance,side,seconds,state,state_host,state_device,state_upload,state_download,filters_seconds,filters_sort,filters_device,filters_download,filters_apply,built_by,filter_source,malloc_huge,nnz,status,reduced_nnz"
)
for f in sorted(root.glob("pass*/nine/*.json")):
    name, side = f.name[:-5].rsplit(".", 1)
    r = json.load(open(f))
    o, fl, sb = r["seconds_outside_rules"], r["filters"], r["state_build"]
    print(
        ",".join(
            str(x)
            for x in (
                name,
                side,
                r["seconds"],
                o["state"],
                o["state_host"],
                o["state_device"],
                o["state_upload"],
                o["state_download"],
                fl["seconds"],
                fl["sort_seconds"],
                fl["device_seconds"],
                fl["download_seconds"],
                fl["apply_seconds"],
                sb["built_by"],
                fl["source"],
                r.get("malloc_huge_pages"),
                r.get("model", {}).get("nnz", ""),
                r["status"],
                r["reduced"]["nnz"],
            )
        )
    )
