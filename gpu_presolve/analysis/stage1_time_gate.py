# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply the time rule of Stage 1 to runs of both sides on one machine.

Usage: stage1_time_gate.py <name>
Reads results/stage1/timing/<name>, written by
baseline/stage1_timing_runs.sh: passes ref_dev_<k>, engine_dev_<k>,
ref_large_<k>, engine_large_<k> (k = 1, 2, 3), the reference and the engine
in turn; or by baseline/bench240_timing_runs.sh on the 240 benchmark
instances: ref_all_<k>, engine_all_<k>. Per instance the time of a side is
the minimum over its passes.

Time rule (amendment A13 of DESIGN.md, the owner's rule of 2026-11-28),
split by the nonzeros of the model at the line of 1e6:

  large (1e6 nonzeros and more): the engine has to beat the reference. Read
  here as: the sum of the engine's times over the class is below the sum of
  the reference's, with every instance on which the engine is slower listed.
  This is the gate. The other half of "beat", at least the reference's
  reductions, is not judged here (analysis/compare_runs.py does that).

  small (below 1e6): t <= 1.2 * t(reference) + 0.02 s is reported per
  instance and counted; it is no gate.

An instance with fewer than three passes on a side is flagged, and so is a
pass whose reduced model differs from the other passes. Exit code 1 when
the large class is not faster in the sum or one of its instances has no
time on a side.
"""

import json
import statistics
import sys
from pathlib import Path

TIMING = (
    Path(__file__).resolve().parent.parent / "results" / "stage1" / "timing"
)
PASSES = (1, 2, 3)
LARGE = 1000000


def instances(path):
    """Return the summary of a pass and its instances by name."""
    if not path.is_file():
        return None, {}
    with open(path) as f:
        summary = json.load(f)
    return summary, {r["name"]: r for r in summary["instances"]}


def collect(directory, side, seconds_key):
    """Return per instance the times and records of a side over all passes."""
    times = {}
    records = {}
    summaries = []
    for where in ("dev", "large", "all"):
        for k in PASSES:
            path = directory / ("%s_%s_%d" % (side, where, k)) / "summary.json"
            summary, rows = instances(path)
            if summary is None:
                continue
            summaries.append((path.parent.name, summary))
            for name, row in rows.items():
                seconds = row.get(seconds_key)
                if seconds is None:
                    continue
                times.setdefault(name, []).append(seconds)
                records.setdefault(name, []).append(row)
    return times, records, summaries


def main():
    """Print the time rule per instance and the sums."""
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    directory = TIMING / sys.argv[1]
    ref, ref_rows, ref_summaries = collect(
        directory, "ref", "presolve_core_seconds"
    )
    eng, eng_rows, eng_summaries = collect(directory, "engine", "seconds")
    if not ref or not eng:
        sys.exit("no passes of both sides in %s" % directory)

    names = sorted(
        set(ref) | set(eng),
        key=lambda n: (ref_rows.get(n) or eng_rows[n])[0]["nnz"],
    )
    print(
        "%-3s %-28s %10s | %9s %9s %8s %7s | %s"
        % ("", "instance", "nnz", "ref s", "engine s", "limit", "ratio", "")
    )
    missing = []
    above = []
    slower = []
    by_band = {}
    sums = {"large": [0.0, 0.0, 0], "small": [0.0, 0.0, 0]}
    for n in names:
        row = (ref_rows.get(n) or eng_rows[n])[0]
        band = row["band"]
        size = "large" if row["nnz"] >= LARGE else "small"
        flags = []
        if n not in ref or n not in eng:
            flags.append("no time on a side")
            if size == "large":
                missing.append(n)
            print("%-3s %-28s %10d | %s" % (band, n, row["nnz"], flags[0]))
            continue
        t_ref = min(ref[n])
        t_eng = min(eng[n])
        limit = 1.2 * t_ref + 0.02
        if len(ref[n]) < len(PASSES) or len(eng[n]) < len(PASSES):
            flags.append(
                "passes: ref %d, engine %d" % (len(ref[n]), len(eng[n]))
            )
        if len({r.get("hash") for r in eng_rows[n]}) > 1:
            flags.append("engine results differ between passes")
        if size == "large":
            if t_eng >= t_ref:
                flags.append("SLOWER THAN THE REFERENCE")
                slower.append(n)
        elif t_eng > limit:
            flags.append("above the limit")
            above.append(n)
        sums[size][0] += t_ref
        sums[size][1] += t_eng
        sums[size][2] += 1
        by_band.setdefault(band, []).append((t_ref, t_eng))
        print(
            "%-3s %-28s %10d | %9.3f %9.3f %8.3f %7.2f | %s"
            % (
                band,
                n,
                row["nnz"],
                t_ref,
                t_eng,
                limit,
                t_ref / t_eng if t_eng > 0 else float("inf"),
                "; ".join(flags),
            )
        )

    print()
    print(
        "%-4s %3s %10s %10s %8s" % ("band", "n", "ref med", "eng med", "ratio")
    )
    for band in sorted(by_band):
        pairs = by_band[band]
        med_ref = statistics.median(p[0] for p in pairs)
        med_eng = statistics.median(p[1] for p in pairs)
        print(
            "%-4s %3d %10.3f %10.3f %8.2f"
            % (band, len(pairs), med_ref, med_eng, med_ref / med_eng)
        )
    for size in ("large", "small"):
        t_ref, t_eng, count = sums[size]
        print(
            "%s (%s 1e6 nonzeros), %d instances: sum of the minima reference "
            "%.1f s, engine %.1f s, ratio %s"
            % (
                size,
                "from" if size == "large" else "below",
                count,
                t_ref,
                t_eng,
                "%.2f" % (t_ref / t_eng) if t_eng > 0 else "-",
            )
        )
    large_ref, large_eng, large_count = sums["large"]
    failed = bool(missing) or (large_count > 0 and large_eng >= large_ref)
    print(
        "time rule, large: %s. %d of %d instances slower than the reference%s"
        % (
            "FAIL" if failed else "pass",
            len(slower),
            large_count,
            "; no time on a side: %d" % len(missing) if missing else "",
        )
    )
    if slower:
        print("  slower: %s" % ", ".join(slower))
    print(
        "time rule, small (reported, no gate): %d of %d instances above "
        "1.2 * t + 0.02 s" % (len(above), sums["small"][2])
    )
    for label, summary in eng_summaries:
        identity = summary.get("identity") or {}
        print(
            "%s: host %s, load %s, tool checksum %s, source checksum %s"
            % (
                label,
                summary.get("host"),
                "%.1f" % summary["load_average"][0]
                if summary.get("load_average")
                else "?",
                str(identity.get("tool_checksum"))[:12],
                str(identity.get("source_checksum"))[:12],
            )
        )
    for label, summary in ref_summaries:
        print("%s: tool %s" % (label, summary.get("tool")))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
