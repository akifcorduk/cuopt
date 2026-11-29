# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hand-made models of the gate of milestone M2 of the GPU plan, as dumps.

    m2_handmade.py --out <directory> [--list <file>] [--unit-test-tool <state_build_test>]
                   [--no-unit] [--check-tool <gprs_presolve>]

Two groups (M2 spec, section 6.1; open decision 9.3):

  numeric  the text models under tools/numeric/models (catalogue, critics, tests), read as
           tools/gprs_numeric.cpp reads them: M, C and R lines, every number the double that
           strtod gives, the entries of a row in the order of the file.
  unit     the models of the device unit test device/test/state_build_test.cpp. With
           --unit-test-tool the test writes them (state_build_test --dump-models <directory>)
           and every dump it wrote is taken. Without the tool they are made here, by a port of
           the generators of the test as it is at commit 68e68fe5e (the same generator of
           random numbers, so the same bits); the port has to follow the test until the option
           exists and is then the fallback of a machine without CUDA.

Every model becomes <directory>/<name>.csr in the format of include/gprs/io.hpp ("GPRSCSR1").
A dump holds well-formed models only (the contract of model_t, src/state_build.cpp), so a
model that is not well-formed is left out and named with its reason. The list (default
testbed/handmade_m2.json) holds the models as status entries, because a hand-made model may end
infeasible, which run_engine.py counts as a failure on a main set; the gate commands take
--set status for it.

--check-tool runs the tool on every dump that was written: it must read each (exit code 0).

Prints the number of models written per group, the models left out, and with --check-tool the
statuses. Exit code 1 when a dump cannot be written or the check tool refuses one.
"""

import argparse
import copy
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS = PROJECT_DIR / "tools" / "numeric" / "models"
MAGIC = b"GPRSCSR1"
INF = math.inf


def new_model(nrows=0, ncols=0):
    """Return an empty model in the fields of model_t."""
    return {
        "nrows": nrows,
        "ncols": ncols,
        "row_start": [0],
        "col_index": [],
        "value": [],
        "row_lower": [],
        "row_upper": [],
        "col_lower": [],
        "col_upper": [],
        "cost": [],
        "col_type": [],
        "objective_offset": 0.0,
    }


def not_well_formed(m):
    """Return why a model is not well_formed (src/state_build.cpp), or None when it is."""
    nrows, ncols = m["nrows"], m["ncols"]
    if nrows < 0 or ncols < 0:
        return "negative size"
    sizes = (
        len(m["row_start"]) == nrows + 1
        and len(m["row_lower"]) == nrows
        and len(m["row_upper"]) == nrows
        and len(m["col_lower"]) == ncols
        and len(m["col_upper"]) == ncols
        and len(m["cost"]) == ncols
        and len(m["col_type"]) == ncols
        and len(m["col_index"]) == len(m["value"])
    )
    if not sizes:
        return "the sizes of the arrays do not fit the header"
    start, index, value = m["row_start"], m["col_index"], m["value"]
    if start[0] != 0 or start[nrows] != len(value):
        return "row starts do not span the entries"
    for i in range(nrows):
        if start[i] > start[i + 1]:
            return "row starts decrease"
    for i in range(nrows):
        for e in range(start[i], start[i + 1]):
            j = index[e]
            if j < 0 or j >= ncols:
                return "row %d: column %d out of range" % (i, j)
            if e > start[i] and index[e - 1] >= j:
                return "row %d: columns not increasing (%d after %d)" % (
                    i,
                    j,
                    index[e - 1],
                )
            if not math.isfinite(value[e]) or value[e] == 0.0:
                return "row %d: coefficient %r" % (i, value[e])
        lower, upper = m["row_lower"][i], m["row_upper"][i]
        if (
            math.isnan(lower)
            or math.isnan(upper)
            or lower == INF
            or upper == -INF
        ):
            return "row %d: sides %r, %r" % (i, lower, upper)
    for j in range(ncols):
        lower, upper = m["col_lower"][j], m["col_upper"][j]
        if (
            math.isnan(lower)
            or math.isnan(upper)
            or lower == INF
            or upper == -INF
        ):
            return "column %d: bounds %r, %r" % (j, lower, upper)
        if (
            not math.isfinite(m["cost"][j])
            or m["col_type"][j] > 1
            or m["col_type"][j] < 0
        ):
            return "column %d: cost %r, type %r" % (
                j,
                m["cost"][j],
                m["col_type"][j],
            )
    if not math.isfinite(m["objective_offset"]):
        return "objective offset %r" % m["objective_offset"]
    return None


def write_dump(path, m):
    """Write a well-formed model as a dump (little endian, the layout of io.hpp)."""
    parts = [
        MAGIC,
        struct.pack("<qqq", m["nrows"], m["ncols"], len(m["value"])),
    ]
    for code, values in (
        ("q", m["row_start"]),
        ("i", m["col_index"]),
        ("d", m["value"]),
        ("d", m["row_lower"]),
        ("d", m["row_upper"]),
        ("d", m["col_lower"]),
        ("d", m["col_upper"]),
        ("d", m["cost"]),
        ("B", m["col_type"]),
        ("d", [m["objective_offset"]]),
    ):
        block = array(code, values)
        if sys.byteorder != "little":
            block.byteswap()
        parts.append(block.tobytes())
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(b"".join(parts))
    tmp.replace(path)


def read_dump(path):
    """Return the model of a dump; ValueError when the file is not a dump of its header's size."""
    data = Path(path).read_bytes()
    if data[:8] != MAGIC or len(data) < 32:
        raise ValueError("not a GPRSCSR1 dump")
    nrows, ncols, nnz = struct.unpack_from("<qqq", data, 8)
    m = new_model(nrows, ncols)
    at = 32
    for code, key, count in (
        ("q", "row_start", nrows + 1),
        ("i", "col_index", nnz),
        ("d", "value", nnz),
        ("d", "row_lower", nrows),
        ("d", "row_upper", nrows),
        ("d", "col_lower", ncols),
        ("d", "col_upper", ncols),
        ("d", "cost", ncols),
        ("B", "col_type", ncols),
        ("d", "objective_offset", 1),
    ):
        block = array(code)
        size = block.itemsize * count
        if count < 0 or at + size > len(data):
            raise ValueError("the file is shorter than its header says")
        block.frombytes(data[at : at + size])
        if sys.byteorder != "little":
            block.byteswap()
        m[key] = block.tolist()
        at += size
    if at != len(data):
        raise ValueError("the file is longer than its header says")
    m["objective_offset"] = m["objective_offset"][0]
    return m


# ---- group numeric: the text models ----


def number(text):
    """Return the double that strtod reads from a word of a model file."""
    t = text.strip().lower()
    return float.fromhex(t) if "0x" in t else float(t)


def read_text_model(path):
    """Return the model of a file of M, C and R lines, as gprs_numeric.cpp builds it."""
    m = None
    for line in Path(path).read_text().splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "M":
            if m is not None:
                raise ValueError("more than one model in the file")
            m = new_model(int(w[3]), int(w[2]))
            m["objective_offset"] = number(w[4]) if len(w) > 4 else 0.0
        elif w[0] in ("C", "R") and m is None:
            raise ValueError("a %s line before the M line" % w[0])
        elif w[0] == "C":
            m["col_lower"].append(number(w[1]))
            m["col_upper"].append(number(w[2]))
            m["col_type"].append(int(w[3]))
            m["cost"].append(number(w[4]))
        elif w[0] == "R":
            m["row_lower"].append(number(w[1]))
            m["row_upper"].append(number(w[2]))
            for k in range(int(w[3])):
                m["col_index"].append(int(w[4 + 2 * k]))
                m["value"].append(number(w[5 + 2 * k]))
            m["row_start"].append(len(m["col_index"]))
    if m is None:
        raise ValueError("no M line")
    return m


def numeric_models():
    """Yield (name, source, model or None, error) of every text model, in a fixed order."""
    for group in ("catalogue", "critics", "tests"):
        for path in sorted((MODELS / group).glob("*.txt")):
            if path.name == "index.txt":
                continue
            name = "num_%s_%s" % (
                group,
                re.sub(r"[^A-Za-z0-9_.-]", "_", path.stem),
            )
            source = str(path.relative_to(PROJECT_DIR))
            try:
                yield name, source, read_text_model(path), None
            except (ValueError, IndexError) as error:
                yield name, source, None, "cannot be read: %s" % error


# ---- group unit: the models of device/test/state_build_test.cpp ----

MASK = (1 << 64) - 1
MAGNITUDE = (1.0, 0.5, 3.0, 1e-300, 1e300, 5e-324, sys.float_info.max, 0.1)


class random_t:
    """random_t of the test: a 64-bit linear congruential generator, the top 31 bits."""

    def __init__(self, seed):
        self.state = seed & MASK

    def next(self):
        self.state = (
            self.state * 6364136223846793005 + 1442695040888963407
        ) & MASK
        return self.state >> 33


def some_value(random):
    """some_value of the test: a magnitude, then a sign."""
    a = MAGNITUDE[random.next() % 8]
    return a if random.next() % 2 else -a


def add_row(m, entries):
    """add_row of the test: the four kinds of sides in turn."""
    kind = m["nrows"] % 4
    m["row_lower"].append(-2.0 if kind in (0, 1) else -INF)
    m["row_upper"].append(3.0 if kind in (0, 2) else INF)
    for col, value in entries:
        m["col_index"].append(col)
        m["value"].append(value)
    m["row_start"].append(len(m["col_index"]))
    m["nrows"] += 1


def unit_base(ncols):
    """set_columns of the test: continuous columns in [0, 1] without cost."""
    m = new_model(0, ncols)
    m["col_lower"] = [0.0] * ncols
    m["col_upper"] = [1.0] * ncols
    m["cost"] = [0.0] * ncols
    m["col_type"] = [0] * ncols
    return m


def pattern_model(nrows, ncols, seed, columns_of_row):
    """pattern_model of the test; columns_of_row(i) gives the kept columns in increasing order."""
    random = random_t(seed)
    m = unit_base(ncols)
    for i in range(nrows):
        add_row(m, [(j, some_value(random)) for j in columns_of_row(i)])
    return m


def random_model(nrows, ncols, one_in, seed):
    """random_model of the test: a second generator decides every position in row order."""
    state = (seed ^ 0x9E3779B97F4A7C15) & MASK

    def columns_of_row(_):
        nonlocal state
        kept = []
        for j in range(ncols):
            state = (state * 6364136223846793005 + 1442695040888963407) & MASK
            if (state >> 33) % one_in == 0:
                kept.append(j)
        return kept

    return pattern_model(nrows, ncols, seed, columns_of_row)


def shuffle_rows(m, seed):
    """shuffle_rows of the test."""
    random = random_t(seed)
    start, index, value = m["row_start"], m["col_index"], m["value"]
    for i in range(m["nrows"]):
        for e in range(start[i + 1] - 1, start[i], -1):
            other = start[i] + random.next() % (e - start[i] + 1)
            index[e], index[other] = index[other], index[e]
            value[e], value[other] = value[other], value[e]


def reverse_rows(m):
    """reverse_rows of the test."""
    start = m["row_start"]
    for i in range(m["nrows"]):
        a, b = start[i], start[i + 1]
        m["col_index"][a:b] = m["col_index"][a:b][::-1]
        m["value"][a:b] = m["value"][a:b][::-1]


def duplicate_entries(m):
    """duplicate_entries of the test: every third entry gets the column of the one before."""
    start = m["row_start"]
    for i in range(m["nrows"]):
        for e in range(start[i] + 1, start[i + 1], 3):
            m["col_index"][e] = m["col_index"][e - 1]


def unit_models():
    """Yield (name, title, model) of the models of the test, in its order."""

    def every(ncols):
        return lambda i: range(ncols)

    def empty(nrows, ncols):
        m = unit_base(ncols)
        for _ in range(nrows):
            add_row(m, [])
        return m

    def middle(i):
        return [
            j
            for j in range(6)
            if 0 < i < 5 and 0 < j < 5 and i != 3 and j != 2
        ]

    def runs(i):
        if i % 97:
            return []
        return [
            j for j in range(0, 9000, 113) if (i // 97 + j // 113) % 3 == 0
        ]

    yield "empty_0x0", "no rows, no columns", empty(0, 0)
    yield "empty_3x0", "rows, no columns", empty(3, 0)
    yield "empty_0x3", "columns, no rows", empty(0, 3)
    yield "empty_5x7", "rows and columns, no entry", empty(5, 7)
    yield "one_entry", "one entry", pattern_model(1, 1, 1, every(1))
    yield "dense_row", "one dense row", pattern_model(1, 1000, 2, every(1000))
    yield (
        "dense_column",
        "one dense column",
        pattern_model(1000, 1, 3, every(1)),
    )
    yield "dense_37x41", "dense 37 x 41", pattern_model(37, 41, 4, every(41))
    yield "diagonal", "diagonal", pattern_model(3000, 3000, 5, lambda i: [i])
    yield (
        "border_empty",
        "first and last row and column empty",
        pattern_model(6, 6, 6, middle),
    )
    yield (
        "long_empty_runs",
        "long runs of empty rows and columns",
        pattern_model(9000, 9000, 7, runs),
    )
    yield (
        "last_row_column",
        "only the last row and the last column",
        pattern_model(
            5000, 5000, 8, lambda i: range(5000) if i == 4999 else [4999]
        ),
    )
    yield (
        "first_row_column",
        "only the first row and the first column",
        pattern_model(5000, 5000, 9, lambda i: range(5000) if i == 0 else [0]),
    )
    yield (
        "dense_rows_20000",
        "three dense rows of 20000",
        pattern_model(3, 20000, 10, every(20000)),
    )
    yield (
        "dense_columns_20000",
        "three dense columns of 20000",
        pattern_model(20000, 3, 11, every(3)),
    )
    yield (
        "random_300x300",
        "random 300 x 300, one in 20",
        random_model(300, 300, 20, 12),
    )
    yield (
        "random_4000x4000",
        "random 4000 x 4000, one in 1500",
        random_model(4000, 4000, 1500, 13),
    )
    yield (
        "random_50x20000",
        "random 50 x 20000, one in 20",
        random_model(50, 20000, 20, 14),
    )
    yield (
        "random_20000x50",
        "random 20000 x 50, one in 20",
        random_model(20000, 50, 20, 15),
    )
    yield (
        "random_2000x3000",
        "random 2000 x 3000, one in 40",
        random_model(2000, 3000, 40, 16),
    )
    m = random_model(2000, 3000, 40, 17)
    shuffle_rows(m, 18)
    yield "rows_shuffled", "rows in random order", m
    m = random_model(2000, 3000, 40, 19)
    reverse_rows(m)
    yield "rows_reversed", "rows in decreasing column order", m
    m = random_model(2000, 3000, 40, 20)
    duplicate_entries(m)
    yield "duplicates", "duplicate entries", copy.deepcopy(m)
    shuffle_rows(m, 21)
    yield "duplicates_shuffled", "duplicate entries, rows in random order", m


def unit_models_of_tool(tool):
    """Yield (name, title, model or None, error) of the dumps that the unit test writes."""
    with tempfile.TemporaryDirectory() as tmp:
        done = subprocess.run(
            [tool, "--dump-models", tmp], capture_output=True, text=True
        )
        if done.returncode != 0:
            sys.exit(
                "%s --dump-models ended with exit code %d: %s"
                % (tool, done.returncode, (done.stderr or done.stdout)[-400:])
            )
        dumps = sorted(Path(tmp).glob("*.csr"))
        if not dumps:
            sys.exit("%s --dump-models wrote no dump" % tool)
        for path in dumps:
            name = re.sub(r"[^A-Za-z0-9_.-]", "_", path.stem)
            try:
                yield name, path.stem, read_dump(path), None
            except ValueError as error:
                yield name, path.stem, None, "cannot be read: %s" % error


# ---- the list and the check ----


def entry_of(name, group, source, m):
    """Return the testbed entry of a model."""
    integers = sum(1 for t in m["col_type"] if t == 1)
    return {
        "name": name,
        "role": "status",
        "band": "handmade",
        "rows": m["nrows"],
        "cols": m["ncols"],
        "nnz": len(m["value"]),
        "integers": integers,
        "continuous": m["ncols"] - integers,
        "where": "handmade",
        "group": group,
        "source": source,
        "in_benchmark_set": False,
    }


def check(tool, out, entries):
    """Run the tool on every dump; return the names it did not read and the status counts."""
    refused, statuses = [], {}
    for entry in entries:
        done = subprocess.run(
            [tool, str(out / (entry["name"] + ".csr"))],
            capture_output=True,
            text=True,
        )
        status = None
        if done.returncode == 0:
            try:
                status = json.loads(done.stdout)["status"]
            except (ValueError, KeyError):
                status = None
        if status is None:
            refused.append(
                "%s (exit code %d: %s)"
                % (entry["name"], done.returncode, done.stderr.strip()[-200:])
            )
        else:
            statuses[status] = statuses.get(status, 0) + 1
    return refused, statuses


def main():
    """Write the dumps and the list; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", required=True, help="the directory of the dumps"
    )
    parser.add_argument(
        "--list", default=str(PROJECT_DIR / "testbed" / "handmade_m2.json")
    )
    parser.add_argument(
        "--unit-test-tool", help="state_build_test of the device project"
    )
    parser.add_argument(
        "--no-unit", action="store_true", help="the text models only"
    )
    parser.add_argument(
        "--check-tool", help="gprs_presolve: it must read every dump"
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    models = [("numeric", n, s, m, e) for n, s, m, e in numeric_models()]
    unit_source = "none"
    if args.unit_test_tool:
        unit_source = "%s --dump-models" % Path(args.unit_test_tool).name
        models += [
            (
                "unit",
                "unit_" + n,
                "device/test/state_build_test.cpp: " + t,
                m,
                e,
            )
            for n, t, m, e in unit_models_of_tool(args.unit_test_tool)
        ]
    elif not args.no_unit:
        unit_source = "the port of state_build_test.cpp (commit 68e68fe5e) in m2_handmade.py"
        models += [
            (
                "unit",
                "unit_" + n,
                "device/test/state_build_test.cpp: " + t,
                m,
                None,
            )
            for n, t, m in unit_models()
        ]

    entries, left_out, names = [], [], set()
    for group, name, source, m, error in models:
        if error is None and name in names:
            error = "a second model of this name"
        if error is None:
            error = not_well_formed(m)
            error = error and "not well-formed: " + error
        if error is not None:
            left_out.append(
                {
                    "name": name,
                    "group": group,
                    "source": source,
                    "reason": error,
                }
            )
            continue
        names.add(name)
        write_dump(out / (name + ".csr"), m)
        entries.append(entry_of(name, group, source, m))
    stale = sorted(p.name for p in out.glob("*.csr") if p.stem not in names)

    listing = {
        "source": "tools/m2_handmade.py: the hand-made models of the gate of M2 of the GPU plan "
        "(the text models of tools/numeric/models and the models of the device unit test)",
        "unit_models_from": unit_source,
        "dataset_dir": "",
        "extra_dataset_dirs": [],
        "main": [],
        "status": entries,
        "left_out": left_out,
    }
    tmp = Path(args.list + ".tmp")
    tmp.write_text(json.dumps(listing, indent=1) + "\n")
    tmp.replace(args.list)

    for group in ("numeric", "unit"):
        written = [e for e in entries if e["group"] == group]
        print(
            "%s: %d models written (%d with integer columns), %d left out"
            % (
                group,
                len(written),
                sum(1 for e in written if e["integers"]),
                sum(1 for e in left_out if e["group"] == group),
            )
        )
    for e in left_out:
        print("left out: %s (%s): %s" % (e["name"], e["source"], e["reason"]))
    print("%d dumps in %s, the list is %s" % (len(entries), out, args.list))
    if stale:
        print(
            "dumps in the directory that are not in the list: %s"
            % ", ".join(stale)
        )
    code = 0
    if args.check_tool:
        if (
            shutil.which(args.check_tool) is None
            and not Path(args.check_tool).is_file()
        ):
            sys.exit("no check tool %s" % args.check_tool)
        refused, statuses = check(args.check_tool, out, entries)
        print(
            "%s read %d of %d dumps; statuses: %s"
            % (
                Path(args.check_tool).name,
                len(entries) - len(refused),
                len(entries),
                ", ".join("%s %d" % kv for kv in sorted(statuses.items())),
            )
        )
        for line in refused:
            print("not read: %s" % line)
        code = 1 if refused else 0
    return code


if __name__ == "__main__":
    sys.exit(main())
