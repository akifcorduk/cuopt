# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the run reports of identity_review.sh field by field.

Usage: identity_table.py <out dir of identity_review.sh>

For each of the four sets (240 and 17, default and primal-only): the factor
position and the exact position against the engine before the step. Every
field of a report is compared except the times, the instance path and the
fields that only the new engine writes (named). Then the figures of gate G2
for the exact position: status, sizes, fixed points, the sum of the reduced
nonzeros, and the subtractions with the sides that differ.
"""

import json
import sys
from pathlib import Path

SKIP = {"seconds", "seconds_outside_rules", "instance", "explicit.seconds"}
NEW_ONLY = {
    "parallel_rows.shifted",
    "parallel_rows.side_differs",
    "parallel_rows.side_differs_at_zero",
    "parallel_rows.max_side_difference",
    "options.subtraction_shift",
}


def flat(value, prefix=""):
    """Return the leaves of a report as a dict of dotted names."""
    out = {}
    if isinstance(value, dict):
        for key, inner in value.items():
            out.update(flat(inner, prefix + key + "."))
    else:
        out[prefix[:-1]] = value
    return out


def timed(name):
    """Return whether a field is a time."""
    return (
        name in SKIP
        or "seconds" in name
        or name.startswith("seconds_outside_rules")
    )


def load(directory):
    """Return the reports of a run by instance name."""
    runs = {}
    for path in sorted(Path(directory).glob("*.rep0.json")):
        if path.name.endswith(".run.json"):
            continue
        runs[path.name[: -len(".rep0.json")]] = flat(json.load(open(path)))
    return runs


def compare(a, b, ignore):
    """Return the fields that differ between two runs, by instance."""
    differ = {}
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            differ[name] = ["in one run only"]
            continue
        fields = []
        for key in sorted(set(a[name]) | set(b[name])):
            if timed(key) or key in ignore:
                continue
            if a[name].get(key) != b[name].get(key):
                fields.append(key)
        if fields:
            differ[name] = fields
    return differ


def main():
    """Print the tables."""
    out = Path(sys.argv[1])
    for which in ("240", "17"):
        for mode in ("default", "primal"):
            base = load(out / f"base_{which}_{mode}")
            print(f"== the {which}, {mode}: {len(base)} instances")
            for side in ("factor", "exact"):
                new = load(out / f"{side}_{which}_{mode}")
                differ = compare(base, new, NEW_ONLY)
                hashes = sum(
                    base[n].get("hash") != new[n].get("hash")
                    for n in base
                    if n in new
                )
                print(
                    f"{side} against base: {len(new)} instances, "
                    f"{len(differ)} differ in a field, {hashes} in the hash"
                )
                for name, fields in differ.items():
                    print(f"  {name}: {', '.join(fields[:8])}")
            exact = load(out / f"exact_{which}_{mode}")
            factor = load(out / f"factor_{which}_{mode}")
            between = compare(factor, exact, {"options.subtraction_shift"})
            print(
                f"exact against factor: {len(between)} differ in a field "
                "(the counters of the sides included)"
            )
            for name, fields in between.items():
                print(f"  {name}: {', '.join(fields[:8])}")

            def total(runs, key):
                return sum(r.get(key, 0) or 0 for r in runs.values())

            status = sum(base[n]["status"] != exact[n]["status"] for n in base)
            sizes = sum(
                any(
                    base[n].get(k) != exact[n].get(k)
                    for k in ("reduced.rows", "reduced.cols", "reduced.nnz")
                )
                for n in base
            )
            print(
                f"exact: status differs on {status}, sizes on {sizes}; "
                f"reduced nonzeros base {total(base, 'reduced.nnz')} "
                f"exact {total(exact, 'reduced.nnz')}; fixed points base "
                f"{total(base, 'fixed_point')} exact "
                f"{total(exact, 'fixed_point')} of {len(base)}"
            )
            with_sub = [
                n for n in exact if exact[n]["parallel_rows.subtractions"]
            ]
            print(
                f"subtractions: {total(exact, 'parallel_rows.subtractions')}"
                f" on {len(with_sub)} instances, moved a side "
                f"{total(exact, 'parallel_rows.shifted')}, side differs "
                f"{total(exact, 'parallel_rows.side_differs')}, largest "
                "difference "
                f"{max(r['parallel_rows.max_side_difference'] for r in exact.values())}"
            )
            for n in with_sub:
                print(
                    f"  {n}: {exact[n]['parallel_rows.subtractions']} / "
                    f"{exact[n]['parallel_rows.shifted']} / "
                    f"{exact[n]['parallel_rows.side_differs']}"
                )


if __name__ == "__main__":
    main()
