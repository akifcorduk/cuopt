# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The side shifts of the subtractions on a set of instances, in a table.

Usage: shift_table.py <run base> <run factor> <run exact> <out.tsv>

The three are runs of tools/run_engine.py (a directory with summary.json):
the engine before step M1c, the branch with subtraction_shift factor and
the branch with exact. Writes one line per instance with a subtraction:
the subtractions made, those that moved a side, those whose side is another
double with exact than with factor, those of them with a side of exactly
zero, the largest difference, and whether the hash, the sizes, the status
or the fixed-point flag of the exact run differ from the base. Prints the
totals of the set and every instance whose hash, sizes, status or
fixed-point flag differ.
"""

import json
import sys
from pathlib import Path


def load(path):
    """Return the instances of a run by name."""
    path = Path(path)
    if path.is_dir():
        path = path / "summary.json"
    with open(path) as f:
        return {row["name"]: row for row in json.load(f)["instances"]}


def main():
    """Write the table and return the exit code."""
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    base, factor, exact = (load(p) for p in sys.argv[1:4])
    names = sorted(set(base) & set(factor) & set(exact))
    lines = [
        "instance\tsubtractions\tmoved a side\tside differs\tof them at zero"
        "\tlargest difference\thash\tsizes\tstatus\tfixed point"
        "\tfactor hash against base"
    ]
    totals = dict(sub=0, shifted=0, differ=0, zero=0, worst=0.0, with_sub=0)
    totals.update(with_differ=0, hash=0, sizes=0, status=0, fp=0, g1=0)
    nnz_base = nnz_exact = 0
    fixed = [0, 0]
    changed = []
    for name in names:
        b, f, e = base[name], factor[name], exact[name]
        pr = e.get("parallel_rows", {})
        sub = pr.get("subtractions", 0)
        differ = pr.get("side_differs", 0)
        same = {
            "hash": b["hash"] == e["hash"],
            "sizes": b["reduced"] == e["reduced"],
            "status": b["status"] == e["status"],
            "fp": b.get("fixed_point") == e.get("fixed_point"),
        }
        g1 = b["hash"] == f["hash"] and b["status"] == f["status"]
        nnz_base += b["reduced"]["nnz"]
        nnz_exact += e["reduced"]["nnz"]
        fixed[0] += bool(b.get("fixed_point"))
        fixed[1] += bool(e.get("fixed_point"))
        totals["sub"] += sub
        totals["shifted"] += pr.get("shifted", 0)
        totals["differ"] += differ
        totals["zero"] += pr.get("side_differs_at_zero", 0)
        totals["worst"] = max(
            totals["worst"], pr.get("max_side_difference", 0.0)
        )
        totals["with_sub"] += sub > 0
        totals["with_differ"] += differ > 0
        totals["g1"] += not g1
        for key in same:
            totals[key] += not same[key]
        if not all(same.values()):
            changed.append(
                "%s: subtractions %d, moved a side %d, side differs %d, largest "
                "difference %.6g; %s; reduced %s against %s"
                % (
                    name,
                    sub,
                    pr.get("shifted", 0),
                    differ,
                    pr.get("max_side_difference", 0.0),
                    ", ".join(
                        "%s %s" % (k, "equal" if v else "DIFFERS")
                        for k, v in same.items()
                    ),
                    e["reduced"],
                    b["reduced"],
                )
            )
        if sub > 0 or not all(same.values()) or not g1:
            lines.append(
                "\t".join(
                    [
                        name,
                        str(sub),
                        str(pr.get("shifted", 0)),
                        str(differ),
                        str(pr.get("side_differs_at_zero", 0)),
                        "%.6g" % pr.get("max_side_difference", 0.0),
                    ]
                    + ["equal" if same[k] else "differs" for k in same]
                    + ["equal" if g1 else "differs"]
                )
            )
    with open(sys.argv[4], "w") as f:
        f.write("\n".join(lines) + "\n")
    print(
        "%d instances; with a subtraction %d; subtractions %d, of them moved a "
        "side %d, with a side that differs between the positions %d (in %d "
        "instances), of them at zero %d, largest difference %.6g"
        % (
            len(names),
            totals["with_sub"],
            totals["sub"],
            totals["shifted"],
            totals["differ"],
            totals["with_differ"],
            totals["zero"],
            totals["worst"],
        )
    )
    print(
        "exact against base: hash differs on %d, sizes on %d, status on %d, "
        "fixed-point flag on %d; factor against base: hash or status differs "
        "on %d"
        % (
            totals["hash"],
            totals["sizes"],
            totals["status"],
            totals["fp"],
            totals["g1"],
        )
    )
    print(
        "reduced nonzeros: base %d, exact %d (difference %d); fixed points: "
        "base %d, exact %d of %d"
        % (
            nnz_base,
            nnz_exact,
            nnz_exact - nnz_base,
            fixed[0],
            fixed[1],
            len(names),
        )
    )
    for line in changed:
        print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
