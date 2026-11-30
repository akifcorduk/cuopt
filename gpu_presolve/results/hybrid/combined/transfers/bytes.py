# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Bytes moved between host and device, and the seconds of those moves, for the full hybrid.
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
names240 = None
for s in ("nine", "bench", "dev"):
    tot = dict(
        up_b=0,
        up_s=0.0,
        dn_b=0,
        dn_s=0.0,
        st_b=0,
        st_s=0.0,
        fl_b=0,
        fl_s=0.0,
        n=0,
        nnz=0,
        ctx=0.0,
    )
    big = dict(tot)
    for f in sorted((root / "pass2" / s).glob("*.rounds.json")):
        r = json.load(open(f))
        d, sb, fl, so = (
            r.get("device_rounds") or {},
            r.get("state_build") or {},
            r.get("filters") or {},
            r.get("seconds_outside_rules") or {},
        )
        for t in (tot, big) if r["original"]["nnz"] >= 1000000 else (tot,):
            t["n"] += 1
            t["nnz"] += r["original"]["nnz"]
            t["up_b"] += d.get("bytes_uploaded", 0) or 0
            t["up_s"] += d.get("upload", 0) or 0
            t["dn_b"] += d.get("bytes_downloaded", 0) or 0
            t["dn_s"] += d.get("download", 0) or 0
            t["st_b"] += (sb.get("bytes_downloaded", 0) or 0) + (
                sb.get("bytes_uploaded", 0) or 0
            )
            t["st_s"] += (so.get("state_download", 0) or 0) + (
                so.get("state_upload", 0) or 0
            )
            t["fl_b"] += fl.get("bytes_downloaded", 0) or 0
            t["fl_s"] += fl.get("download_seconds", 0) or 0
            t["ctx"] += (sb.get("device") or {}).get("context_seconds", 0) or 0
    for label, t in (("all", tot), ("from 1e6 nnz", big)):

        def g(b, s_):
            return "%7.2f GiB %6.3f s %5.1f GiB/s" % (
                b / 2**30,
                s_,
                b / 2**30 / s_ if s_ > 0 else 0,
            )

        print(
            "%-5s %-12s n=%3d nnz=%5.0fM | phase up %s | phase down %s | state %s | filters %s | context %.2f s"
            % (
                s,
                label,
                t["n"],
                t["nnz"] / 1e6,
                g(t["up_b"], t["up_s"]),
                g(t["dn_b"], t["dn_s"]),
                g(t["st_b"], t["st_s"]),
                g(t["fl_b"], t["fl_s"]),
                t["ctx"],
            )
        )
