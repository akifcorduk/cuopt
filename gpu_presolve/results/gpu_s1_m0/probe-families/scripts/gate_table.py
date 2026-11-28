# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gate table of the probes: one line per comparison of compare_modes.py.

Usage: gate_table.py <runs dir> [--sets b240,l17] [--out FILE]

Reads cmp_<set>_<kind>_<label>_vs_<base>.json and, where they exist, the
strength notes strength_<set>_<kind>_<label>[_vs_<base>].jsonl. Per
comparison: the hashes that differ, the geometric mean of rows, columns and
nonzeros (new over base), the largest ratio of one instance, the instances
above 1.005, the larger and the smaller instances, rounds, fixed-point flags,
work, stopped and limited calls, the verdicts of the strength notes, and the
plan's gate for a default: each geometric mean at most 1.001 and no instance
above 1.005 (an instance above it has to be explained).
Then the instances whose hash differs, with their strength note.
"""

import argparse
import json
import sys
from pathlib import Path

COUNTS = (
    "cols_only_a",
    "cols_only_b",
    "rows_only_a",
    "rows_only_b",
    "type_differs",
    "rows_scaled",
    "rows_other_coefficients",
    "rows_other_columns",
    "coefficients_smaller_in_a",
    "coefficients_smaller_in_b",
    "entries_only_a",
    "entries_only_b",
)
TALLIES = (
    "col_lower",
    "col_upper",
    "cost",
    "row_lower",
    "row_upper",
    "scaled_row_lower",
    "scaled_row_upper",
    "offset",
)


def short(note):
    """Return the differences of one strength note as text."""
    parts = ["%s %d" % (k, note[k]) for k in COUNTS if note.get(k)]
    for key in TALLIES:
        tally = note.get(key)
        if not tally:
            continue
        if tally["tighter_a"] or tally["tighter_b"]:
            parts.append(
                "%s base tighter %d, new tighter %d (largest %s)"
                % (
                    key,
                    tally["tighter_a"],
                    tally["tighter_b"],
                    tally["largest_material"],
                )
            )
        elif tally["rounding"]:
            parts.append(
                "%s rounding %d (largest %.2g)"
                % (key, tally["rounding"], tally["largest_rounding"])
            )
    return "; ".join(parts)


def notes_of(runs, name, kind, label, base):
    """Return the strength notes of a comparison by instance."""
    against = "" if base == "base" else "_vs_" + base
    path = runs / ("strength_%s_%s_%s%s.jsonl" % (name, kind, label, against))
    notes = {}
    if path.is_file():
        with open(path) as f:
            for line in f:
                note = json.loads(line)
                notes[note["n"]] = note
    return notes


def main():
    """Print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs")
    parser.add_argument("--sets", default="b240,l17")
    parser.add_argument("--out")
    args = parser.parse_args()
    runs = Path(args.runs)
    out = open(args.out, "w") if args.out else sys.stdout
    details = []
    for name in args.sets.split(","):
        for kind in ("default", "primal"):
            files = sorted(runs.glob("cmp_%s_%s_*_vs_*.json" % (name, kind)))
            if not files:
                continue
            print("== %s, %s" % (name, kind), file=out)
            print(
                "%-34s %4s %5s  %-29s %8s %6s %5s %5s  %-9s %-11s %7s  %s"
                % (
                    "probe against base",
                    "n",
                    "hash",
                    "geomean rows cols nnz",
                    "largest",
                    ">1.005",
                    "more",
                    "less",
                    "rounds",
                    "fixed point",
                    "work",
                    "gate",
                ),
                file=out,
            )
            for path in files:
                with open(path) as f:
                    c = json.load(f)
                stem = path.stem[len("cmp_%s_%s_" % (name, kind)) :]
                label, base = stem.split("_vs_")
                geo = c["geomean_new_over_base"]
                largest = 1.0
                for _, old, new in c["larger"]:
                    for k in range(3):
                        largest = max(largest, max(new[k], 1) / max(old[k], 1))
                fp = c["fixed_point"]
                passes = (
                    max(geo.values()) <= 1.001
                    and not c["above_1.005"]
                    and not c["errors"]
                )
                print(
                    "%-34s %4d %5d  %.6f %.6f %.6f  %8.5f %6d %5d %5d  %4d>%-4d %3d -%d +%d    %6.4f  %s"
                    % (
                        "%s / %s" % (label, base),
                        c["instances"],
                        len(c["hash_differs"]),
                        geo["rows"],
                        geo["cols"],
                        geo["nnz"],
                        largest,
                        len(c["above_1.005"]),
                        len(c["larger"]),
                        len(c["smaller"]),
                        c["rounds"][0],
                        c["rounds"][1],
                        fp["both"],
                        len(fp["base_only"]),
                        len(fp["new_only"]),
                        c["work"][1] / max(c["work"][0], 1),
                        "passes" if passes else "FAILS",
                    ),
                    file=out,
                )
                notes = notes_of(runs, name, kind, label, base)
                lines = []
                if c["errors"]:
                    lines.append("   errors: %s" % c["errors"])
                if c["status_differs"]:
                    lines.append("   status differs: %s" % c["status_differs"])
                lines.append(
                    "   stopped calls %s -> %s; limited calls %s -> %s"
                    % (
                        c["stopped"][0] or "none",
                        c["stopped"][1] or "none",
                        c["limited"][0] or "none",
                        c["limited"][1] or "none",
                    )
                )
                if fp["base_only"] or fp["new_only"]:
                    lines.append(
                        "   fixed point: base only %s, new only %s"
                        % (fp["base_only"] or "none", fp["new_only"] or "none")
                    )
                for d in c["differing"]:
                    note = notes.get(d["n"])
                    text = ""
                    if note and "error" in note:
                        text = "strength tool: " + note["error"]
                    elif note:
                        text = "%s: %s" % (note["verdict"], short(note))
                    lines.append(
                        "   %s %s -> %s, rounds %d -> %d. %s"
                        % (
                            d["n"],
                            d["base"],
                            d["new"],
                            d["rounds"][0],
                            d["rounds"][1],
                            text,
                        )
                    )
                details.append(
                    (
                        "%s, %s: %s against %s" % (name, kind, label, base),
                        lines,
                    )
                )
            print("", file=out)
    print(
        "Columns: n instances; hash = reduced-model hashes that differ; largest = "
        "largest new / base of one instance in rows, columns or nonzeros; more / less = "
        "instances larger / smaller in a measure; rounds base>new; fixed point = both, "
        "-base only, +new only; work new / base. In a strength note 'base' is the first "
        "run of the comparison and 'new' the second.",
        file=out,
    )
    print("", file=out)
    for title, lines in details:
        print("-- %s" % title, file=out)
        for line in lines:
            print(line, file=out)


if __name__ == "__main__":
    main()
