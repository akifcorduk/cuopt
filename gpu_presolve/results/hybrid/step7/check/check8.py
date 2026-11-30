# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split of the nine (transfers, state build, rules) for a stored run and an own rerun."""

import glob
import json
import os

DEPS = "/home/scratch.acoerduek_sw/gpu_presolve_deps"


def total(d):
    """Helper of the check: total."""
    r = d.get("device_rounds") or {}
    return r["seconds"] + r["engine_seconds"] if r.get("ran") else d["seconds"]


def best(root, side):
    """Helper of the check: best."""
    out = {}
    for f in glob.glob("%s/pass*/nine/*.%s.json" % (root, side)):
        inst = os.path.basename(f)[:-5].rsplit(".", 1)[0]
        d = json.load(open(f))
        if inst not in out or total(d) < total(out[inst]):
            out[inst] = d
    return list(out.values())


NOT_DEVICE = ("parallel_rows", "simple_probing", "dual_cols", "parallel_cols")
for tag, root in (
    ("spr0417", DEPS + "/results/hybrid/step7/time_spr0417_2"),
    ("ipp0050", DEPS + "/results/hybrid/step7_check/time_ipp0050"),
):
    print("==", tag)
    for side in ("a", "e0", "e2"):
        it = best(root, side)
        if not it:
            continue

        def o(k, it=it):
            """Sum one field over the runs."""
            return sum(d["seconds_outside_rules"].get(k, 0.0) for d in it)

        def r(k, it=it):
            """Sum one field over the runs."""
            return sum((d.get("device_rounds") or {}).get(k, 0.0) for d in it)

        def f(k, it=it):
            """Sum one field over the runs."""
            return sum((d.get("filters") or {}).get(k, 0.0) for d in it)

        def t(k, it=it):
            """Sum one field over the runs."""
            return sum(
                (d.get("transfer") or {}).get(k, 0.0)
                for d in it
                if isinstance(
                    (d.get("transfer") or {}).get(k, 0.0), (int, float)
                )
            )

        fam = sum(
            v["seconds"]
            for d in it
            for k, v in d["rules"].items()
            if k not in NOT_DEVICE
        )
        rest = sum(
            v["seconds"]
            for d in it
            for k, v in d["rules"].items()
            if k in NOT_DEVICE
        )
        print(
            "  %-3s total %.3f | phase %.3f (upload %.3f download %.3f compose %.3f) | state %.3f (download %.3f host %.3f device %.3f) | filter download %.3f apply %.3f | start %.3f | rules: device families %.3f, others %.3f | finish %.3f storage %.3f"
            % (
                side,
                sum(total(d) for d in it),
                r("seconds"),
                r("upload"),
                r("download"),
                r("compose"),
                o("state"),
                o("state_download"),
                o("state_host"),
                o("state_device"),
                f("download_seconds"),
                f("apply_seconds"),
                o("start"),
                fam,
                rest,
                o("finish"),
                o("storage"),
            )
        )
        if side == "e2":
            tr = it[0].get("transfer") or {}
            print(
                "      transfer keys:",
                sorted(
                    k for k, v in tr.items() if isinstance(v, (int, float))
                )[:40],
            )
            print(
                "      "
                + " ".join(
                    "%s %.3f" % (k, t(k))
                    for k in sorted(tr)
                    if isinstance(tr[k], float)
                )[:900]
            )
            print(
                "      gpu/link:",
                (it[0].get("state_build") or {}).get("device", {}).get("gpu"),
                "| thp:",
                tr.get("system_huge_pages", tr.get("thp")),
            )
    print("  rules keys:", sorted(best(root, "a")[0]["rules"].keys()))
