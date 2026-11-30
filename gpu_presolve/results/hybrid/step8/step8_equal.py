# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the sides of the equality pass of hybrid step 8.

Usage: step8_equal.py <out dir of hybrid_step4_run.py>

off (the new build without the sub-step) against base: status, reduced
sizes, hash and exit code must be equal. on (with the sub-step) against
base: per set how many instances have the same hash, the same sizes,
fewer and more nonzeros, the sums, and every instance whose nonzeros
differ by more than 0.5%. on_again, on_staged and on_1_thread against on:
status, sizes, hash and exit code (determinism and the transfer modes).
"""

import json
import pathlib
import sys

SETS = ("nine", "dev", "bench")


def key(report):
    """Return what must be equal between two runs of one instance."""
    return (
        report.get("status"),
        json.dumps(report.get("reduced"), sort_keys=True),
        report.get("hash"),
        report.get("exit_code"),
    )


def sizes(report):
    """Return rows, columns and nonzeros of the reduced model (0 without one)."""
    reduced = report.get("reduced") or {}
    return tuple(reduced.get(k) or 0 for k in ("rows", "cols", "nnz"))


def compare(runs, side, base):
    """Print how many runs of `side` equal those of `base`, and the others."""
    for set_name in SETS:
        same = total = 0
        for (s, name, sd), report in sorted(runs.items()):
            if s != set_name or sd != side:
                continue
            total += 1
            other = runs.get((s, name, base))
            if other is not None and key(report) == key(other):
                same += 1
            else:
                print("DIFF", side, s, name, key(report), other and key(other))
        if total:
            print(
                "EQUAL %-12s %-5s %3d of %3d against %s (status, reduced sizes, hash, "
                "exit code)" % (side, set_name, same, total, base)
            )


def main():
    root = pathlib.Path(sys.argv[1])
    runs = {}
    for path in sorted(root.glob("pass1/*/*.json")):
        name, side = path.name[:-5].rsplit(".", 1)
        runs[(path.parent.name, name, side)] = json.load(open(path))
    sides = sorted({side for (_, _, side) in runs})
    print("sides: %s; runs %d" % (", ".join(sides), len(runs)))
    hashed = sum(
        1
        for r in runs.values()
        if r.get("hash") not in (None, "0000000000000000")
    )
    print("runs with a hash %d" % hashed)
    if "off" in sides:
        compare(runs, "off", "base")
    for side in ("on_again", "on_staged", "on_1_thread"):
        if side in sides:
            compare(runs, side, "on")
    if "on" not in sides:
        return
    print("\n== the sub-step on against the base")
    for set_name in SETS:
        names = sorted(
            n for (s, n, sd) in runs if s == set_name and sd == "on"
        )
        if not names:
            continue
        same_hash = same_size = fewer = more = other_status = 0
        sum_base = [0, 0, 0]
        sum_on = [0, 0, 0]
        kept = records = with_records = candidates = unlike = 0
        merges_base = merges_on = sub_base = sub_on = 0
        far = []
        for n in names:
            on = runs[(set_name, n, "on")]
            base = runs.get((set_name, n, "base"))
            d = on.get("device_rounds") or {}
            kept += bool(d.get("kept"))
            if d.get("kept"):
                records += d.get("parallel_records", 0)
                with_records += d.get("parallel_records", 0) > 0
            candidates += d.get("parallel_candidates", 0)
            unlike += d.get("parallel_unlike", 0)
            merges_on += (on.get("parallel_rows") or {}).get("merges", 0)
            sub_on += (on.get("parallel_rows") or {}).get("subtractions", 0)
            if base is None:
                continue
            merges_base += (base.get("parallel_rows") or {}).get("merges", 0)
            sub_base += (base.get("parallel_rows") or {}).get(
                "subtractions", 0
            )
            if on.get("status") != base.get("status"):
                other_status += 1
                print(
                    "STATUS", set_name, n, on.get("status"), base.get("status")
                )
                continue
            a, b = sizes(on), sizes(base)
            for k in range(3):
                sum_on[k] += a[k]
                sum_base[k] += b[k]
            same_hash += on.get("hash") == base.get("hash")
            same_size += a == b
            fewer += a[2] < b[2]
            more += a[2] > b[2]
            if b[2] and abs(a[2] - b[2]) > 0.005 * b[2]:
                far.append((n, a, b, d))
        print(
            "%-5s %3d instances: same hash %d, same sizes %d, fewer nonzeros %d, more "
            "nonzeros %d, other status %d"
            % (
                set_name,
                len(names),
                same_hash,
                same_size,
                fewer,
                more,
                other_status,
            )
        )
        print(
            "      base rows %d cols %d nnz %d | on rows %d cols %d nnz %d (nnz %+d, "
            "%+.4f%%)"
            % (
                sum_base[0],
                sum_base[1],
                sum_base[2],
                sum_on[0],
                sum_on[1],
                sum_on[2],
                sum_on[2] - sum_base[2],
                100.0 * (sum_on[2] - sum_base[2]) / sum_base[2]
                if sum_base[2]
                else 0.0,
            )
        )
        print(
            "      phase kept %d; rows merged by the sub-step %d on %d instances; rows with "
            "the key of a row before them %d (over the calls), of them no multiples %d"
            % (kept, records, with_records, candidates, unlike)
        )
        print(
            "      host rule: merges base %d, on %d; subtractions base %d, on %d"
            % (merges_base, merges_on, sub_base, sub_on)
        )
        for n, a, b, d in far:
            print(
                "      ABOVE 0.5%%: %s on %s base %s (nnz %+.2f%%), sub-step rows %d"
                % (
                    n,
                    a,
                    b,
                    100.0 * (a[2] - b[2]) / b[2],
                    d.get("parallel_records", 0),
                )
            )


main()
