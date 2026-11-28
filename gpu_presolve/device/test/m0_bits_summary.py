# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of one result directory of m0_bits_node.sh.

  python3 m0_bits_summary.py <result directory> [--json <file>]

Reads the JSON files of the builds of the bit test, the JSON lines of the
atomics, link-order, contraction and reduction checks, and prints one table
per part. With --json the same figures are written as one file.
"""

import argparse
import json
from pathlib import Path

VARIANTS = (
    "value_bits_test",
    "value_bits_test_fmad",
    "value_bits_test_debug",
    "value_bits_test_sm_70",
    "value_bits_test_wrong_fold",
    "value_bits_test_cuopt_today",
    "value_bits_test_cuopt_fmad_off",
    "value_bits_test_seed2",
)


def lines(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]


def bit_tests(root, out):
    runs = {}
    for name in VARIANTS:
        path = root / f"{name}.json"
        if path.exists():
            runs[name] = json.loads(path.read_text())
    out["bit_test"] = {}
    for name, run in runs.items():
        total = run["total"]
        differing = [
            {
                "case": c["case"],
                "header_function": c["header_function"],
                "informative": c["informative"],
                "special": c["special"]["value_inputs"],
                "random": c["random"]["value_inputs"],
            }
            for c in run["cases"]
            if c["special"]["value_inputs"] + c["random"]["value_inputs"] > 0
        ]
        exit_file = root / f"{name}.exit"
        out["bit_test"][name] = {
            "host": run["host"],
            "device": run["device"],
            "gpu": run["gpu"],
            "seed": run["seed"],
            "exit": int(exit_file.read_text()) if exit_file.exists() else None,
            "result": run["result"],
            "self_test": run["self_test"],
            "self_test_time": run.get("self_test_time"),
            "cases": total["cases"],
            "inputs": total["inputs"],
            "value_inputs": total["value_inputs"],
            "cases_with_value": total["cases_with_value"],
            "header_cases_with_value": total["header_cases_with_value"],
            "nan_only_inputs": total["nan_inputs"],
            "informative_value_inputs": total["informative_value_inputs"],
            "cases_that_differ": differing,
            "fold": {
                k: v
                for k, v in run["fold"].items()
                if not isinstance(v, list) or k == "modes"
            },
            "fold_by_length": run["fold"].get("by_length"),
            "fold_by_planted_infinite_terms": run["fold"].get(
                "by_planted_infinite_terms"
            ),
        }
        print(f"== {name}: exit {out['bit_test'][name]['exit']}")
        print(f"   host   {run['host']}")
        print(f"   device {run['device']}")
        print(
            f"   {total['cases']} cases, {total['inputs']} inputs, "
            f"{total['value_inputs']} with other bits in "
            f"{total['cases_with_value']} cases "
            f"({total['header_cases_with_value']} header functions), "
            f"{total['nan_inputs']} NaN bits only, "
            f"{total['informative_value_inputs']} informative"
        )
        for d in differing:
            print(
                f"   {d['case']:<20} special {d['special']:>8} "
                f"random {d['random']:>8}"
                f"{'  (informative)' if d['informative'] else ''}"
            )
        fold = run["fold"]
        if "rows" in fold:
            print(
                f"   fold: {fold['rows']} rows, {fold['entries']} entries, "
                f"differ: host function {fold['host_function_differs']}, "
                f"one thread {fold['device_one_thread_differs']}, "
                f"thread group {fold['device_thread_group_differs']}"
            )

    # The results of each side in two builds on the same inputs: all words, and
    # with every NaN counted as one value.
    base = runs.get("value_bits_test")
    out["checksums_against_value_bits_test"] = {}
    for name, run in runs.items():
        if base is None or name == "value_bits_test":
            continue
        if run["seed"] != base["seed"]:
            continue

        def other(key):
            return [
                c["case"]
                for c, b in zip(run["cases"], base["cases"])
                if key in c["special"]
                and (
                    c["special"][key] != b["special"][key]
                    or c["random"][key] != b["random"][key]
                )
            ]

        entry = {
            "host": run["host"],
            "host_of_value_bits_test": base["host"],
            "device": run["device"],
            "device_of_value_bits_test": base["device"],
        }
        for key in (
            "host_checksum",
            "host_checksum_one_nan",
            "device_checksum",
            "device_checksum_one_nan",
        ):
            entry[f"cases_with_other_{key}"] = other(key)
        out["checksums_against_value_bits_test"][name] = entry
        print(f"== {name} against value_bits_test, cases with other results:")
        for key in (
            "host_checksum",
            "host_checksum_one_nan",
            "device_checksum",
            "device_checksum_one_nan",
        ):
            print(f"   {key:<24} {entry[f'cases_with_other_{key}']}")


def atomics(root, out):
    out["atomics"] = {}
    for path in sorted(root.glob("atomics_*.jsonl")):
        rows = lines(path)
        compiled = [r for r in rows if r["check"] == "atomic_compile"]
        ran = [r for r in rows if r["check"] == "atomic_run"]
        types, ops = [], []
        for r in compiled:
            if r["type"] not in types:
                types.append(r["type"])
            if r["op"] not in ops:
                ops.append(r["op"])
        table = {
            t: [r["op"] for r in compiled if r["type"] == t and r["compiles"]]
            for t in types
        }
        out["atomics"][path.stem] = {
            "compiles": table,
            "runs": len(ran),
            "runs_equal_to_host": sum(
                1 for r in ran if r.get("cells_that_differ") == 0
            ),
            "runs_not_equal": [
                f"{r['type']} {r['op']}"
                for r in ran
                if r.get("cells_that_differ") != 0
            ],
        }
        print(f"== {path.stem}")
        head = " ".join(f"{o.replace('atomic', ''):<5}" for o in ops)
        print(f"   {'type':<20} {head}")
        for t in types:
            row = " ".join(
                f"{'yes' if o in table[t] else '-':<5}" for o in ops
            )
            print(f"   {t:<20} {row}")
        print(
            f"   runs {len(ran)}, equal to the host loop "
            f"{out['atomics'][path.stem]['runs_equal_to_host']}"
        )


def others(root, out):
    out["odr"] = lines(root / "odr.jsonl")
    for r in out["odr"]:
        print(
            f"== link order {r['link_order']}: bits {r['engine_bits']}, "
            f"as stored {r['as_stored']}"
        )
    out["contract"] = lines(root / "contract.jsonl")
    for r in out["contract"]:
        print(
            f"== contract {r['compiler']:<5} {r['label']:<55} "
            f"accepted {r['accepted']!s:<5} host fused "
            f"{r['host_fused_instructions']:>2}  "
            f"{r.get('device_ptx', '')}"
        )
    out["self_test_host"] = lines(root / "self_test_host.jsonl")
    for r in out["self_test_host"]:
        print(
            f"== host self-test, {r['label']:<45} built {r['built']!s:<5} "
            f"failed mask {r['failed']}"
        )
    out["cuopt_flags_compile"] = lines(root / "cuopt_flags.jsonl")
    for r in out["cuopt_flags_compile"]:
        print(
            f"== cuOpt options, {r['label']:<50} compiles "
            f"{r['compiles']!s:<5} {r['error']}"
        )
    out["reduce"] = {}
    for path in sorted(root.glob("reduce_run_*.jsonl")):
        rows = lines(path)
        out["reduce"][path.stem] = rows
        for r in rows:
            if "call" not in r:
                continue
            if "run_1" in r:
                print(
                    f"== {path.stem} {r['call']:<32} n {r['n']:>10} "
                    f"host {r['host_loop']} run 1 {r['run_1']} "
                    f"run 2 {r['run_2']}"
                )
            else:
                print(
                    f"== {path.stem} {r['call']:<32} n {r['n']:>10} "
                    f"rows of {r['row_length']:>5}: {r['rows']:>9} rows, "
                    f"{r['rows_differ_between_runs']} differ between runs, "
                    f"{r['rows_differ_from_host_loop']} from the host loop"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--json")
    args = parser.parse_args()
    root = Path(args.root)
    out = {}
    info = root / "info.txt"
    if info.exists():
        out["info"] = info.read_text().splitlines()
    bit_tests(root, out)
    atomics(root, out)
    others(root, out)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
