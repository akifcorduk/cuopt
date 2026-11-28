# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strength notes for the instances whose hash differs between two modes.

Usage: strength_notes.py --tool GPRS_STRENGTH --runs DIR --label L --mode N
                         --bench DIR --local DIR [--base-label B] [--base-mode M]
                         [--sets b240,l17] [--dumps-of SET=DIR,...] [--jobs J]

Reads the comparisons that mac_runs.sh wrote (cmp_<set>_<kind>_<L>_vs_<B>.json),
runs gprs_strength on every instance whose hash differs, in default and in
primal-only mode, writes one line of JSON per instance to
strength_<set>_<kind>_<L>.jsonl (strength_<set>_<kind>_<L>_vs_<B>.jsonl for a
base other than "base") and prints one short line per instance: the sizes of
both reduced models, the verdict of the tool and what differs.
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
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
    """Return the differences of one note as a compact dictionary."""
    if note["verdict"] == "identical":
        return {}
    out = {k: note[k] for k in COUNTS if note[k]}
    for key in TALLIES:
        tally = note[key]
        if tally["rounding"] or tally["tighter_a"] or tally["tighter_b"]:
            out[key] = {
                k: tally[k]
                for k in (
                    "rounding",
                    "tighter_a",
                    "tighter_b",
                    "largest_rounding",
                    "largest_material",
                )
                if tally[k]
            }
    return out


def note_of(args, dump, mode, base_mode, primal):
    """Run the tool on one dump and return its line."""
    command = [
        args.tool,
        str(dump),
        "--mode",
        str(mode),
        "--base",
        str(base_mode),
    ]
    if primal:
        command.append("--primal-only")
    done = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if done.returncode != 0:
        text = "exit code %s %s" % (
            done.returncode,
            done.stderr.decode()[-200:],
        )
        return {"n": dump.stem, "verdict": "error", "error": text}
    return json.loads(done.stdout.decode())


def main():
    """Write and print the notes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--mode", type=int, required=True)
    parser.add_argument("--bench", default="")
    parser.add_argument("--local", default="")
    parser.add_argument(
        "--dumps-of",
        default="",
        help="set=directory[,set=directory]: the dumps of other sets",
    )
    parser.add_argument("--base-label", default="base")
    parser.add_argument("--base-mode", type=int, default=0)
    parser.add_argument("--sets", default="b240,l17")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    runs = Path(args.runs)
    directories = {"b240": args.bench, "l17": args.local}
    for pair in args.dumps_of.split(","):
        if pair:
            directories[pair.split("=")[0]] = pair.split("=")[1]
    for name in args.sets.split(","):
        dumps = Path(directories[name])
        for kind in ("default", "primal"):
            cmp_file = runs / (
                "cmp_%s_%s_%s_vs_%s.json"
                % (name, kind, args.label, args.base_label)
            )
            if not cmp_file.is_file():
                continue
            with open(cmp_file) as f:
                differing = json.load(f)["hash_differs"]
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                notes = list(
                    pool.map(
                        lambda n: note_of(
                            args,
                            dumps / (n + ".csr"),
                            args.mode,
                            args.base_mode,
                            kind == "primal",
                        ),
                        differing,
                    )
                )
            against = (
                "" if args.base_label == "base" else "_vs_" + args.base_label
            )
            out = runs / (
                "strength_%s_%s_%s%s.jsonl" % (name, kind, args.label, against)
            )
            with open(out, "w") as f:
                for note in notes:
                    f.write(json.dumps(note, separators=(",", ":")) + "\n")
            print(
                "== %s, %s, %s: %d instances with another hash (a = %s, b = %s)"
                % (
                    args.label,
                    name,
                    kind,
                    len(notes),
                    args.base_label,
                    args.label,
                )
            )
            for note in notes:
                print(
                    "   %s %s -> %s %s %s"
                    % (
                        note["n"],
                        note.get("a"),
                        note.get("b"),
                        note["verdict"],
                        short(note) if "error" not in note else note["error"],
                    )
                )


if __name__ == "__main__":
    main()
