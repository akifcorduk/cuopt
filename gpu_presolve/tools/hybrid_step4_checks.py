# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summary of the checks of hybrid step 4 (results of check/run_check.py).

Usage: hybrid_step4_checks.py <check dir>

<check dir> holds one directory per set (large, dev, all, solver_dev) with
the reports of gprs_check_device. Per set: the instances, the checks that
passed and failed, the failed checks by instance, and what the device phase
did in the presolve that the report is of (kept or why it was dropped).
"""

import json
import sys
from collections import Counter
from pathlib import Path


def main():
    """Print the summary."""
    root = Path(sys.argv[1])
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        reports = []
        for path in sorted(directory.glob("*.json")):
            if path.name == "summary.json" or path.name.endswith(".run.json"):
                continue
            try:
                with open(path) as f:
                    report = json.load(f)
            except ValueError:
                continue
            if "checks" in report:
                reports.append((path.stem, report))
        phase = Counter()
        status = Counter()
        checks = Counter()
        failed = []
        removed = [0, 0, 0]
        for name, report in reports:
            d = report.get("device_rounds") or {}
            state = d.get("dropped", "no phase")
            phase["kept" if state == "none" else state] += 1
            if state == "none":
                removed[0] += d.get("rows_removed", 0)
                removed[1] += d.get("cols_removed", 0)
                removed[2] += d.get("nnz_removed", 0)
            status[report.get("presolve_status")] += 1
            for check, value in report["checks"].items():
                checks[value] += 1
                if value == "FAIL":
                    failed.append("%s: %s" % (name, check))
        print(
            "%s: %d reports; presolve status %s; device phase %s (removed in "
            "the kept ones: %d rows, %d columns, %d nonzeros); checks %s; "
            "failed: %s"
            % (
                directory.name,
                len(reports),
                dict(status),
                dict(phase),
                removed[0],
                removed[1],
                removed[2],
                dict(checks),
                "; ".join(failed) or "none",
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
