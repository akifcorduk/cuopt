# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": what differs between two reduced models.

Usage: reduced_diff.py <gprs_quality> <dump.csr> <work dir> <mode env>...

Runs gprs_quality --dump-reduced on the dump without a switch and with the
given environment (VAR=value ...), reads the two GPRSCSR1 dumps and prints
their sizes and, array by array, how many elements differ in bits, with the
largest absolute and relative difference and the first few places. Arrays
of different length are compared in length only.
"""

import os
import struct
import subprocess
import sys
from array import array
from pathlib import Path


def read_dump(path):
    """Return the arrays of a GPRSCSR1 dump."""
    data = Path(path).read_bytes()
    assert data[:8] == b"GPRSCSR1", path
    nrows, ncols, nnz = struct.unpack_from("<qqq", data, 8)
    at = 32
    out = {"nrows": nrows, "ncols": ncols, "nnz": nnz}
    for name, code, count in (
        ("row_start", "q", nrows + 1),
        ("col_index", "i", nnz),
        ("value", "d", nnz),
        ("row_lower", "d", nrows),
        ("row_upper", "d", nrows),
        ("col_lower", "d", ncols),
        ("col_upper", "d", ncols),
        ("cost", "d", ncols),
        ("col_type", "B", ncols),
    ):
        a = array(code)
        size = a.itemsize * count
        a.frombytes(data[at : at + size])
        at += size
        out[name] = a
    out["objective_offset"] = array("d", struct.unpack_from("<d", data, at))
    return out


def reduce(tool, dump, out, env_add):
    """Write the reduced model of the dump with the given environment."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPRS_")}
    env.update(env_add)
    subprocess.run(
        [tool, dump, "--dump-reduced", str(out)],
        env=env,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    return read_dump(out)


def main():
    """Print the differences of the two reduced models."""
    tool, dump, work = sys.argv[1:4]
    env_add = dict(item.split("=", 1) for item in sys.argv[4:])
    Path(work).mkdir(parents=True, exist_ok=True)
    name = Path(dump).stem
    a = reduce(tool, dump, Path(work) / (name + ".base.csr"), {})
    b = reduce(tool, dump, Path(work) / (name + ".mode.csr"), env_add)
    print(
        "%s with %s: rows %d -> %d, cols %d -> %d, nnz %d -> %d"
        % (name, env_add, a["nrows"], b["nrows"], a["ncols"], b["ncols"], a["nnz"], b["nnz"])
    )
    for key in (
        "row_start",
        "col_index",
        "value",
        "row_lower",
        "row_upper",
        "col_lower",
        "col_upper",
        "cost",
        "col_type",
        "objective_offset",
    ):
        x, y = a[key], b[key]
        if len(x) != len(y):
            print("  %-16s lengths %d and %d" % (key, len(x), len(y)))
            continue
        bx, by = x.tobytes(), y.tobytes()
        if bx == by:
            print("  %-16s equal in bits (%d)" % (key, len(x)))
            continue
        places = [k for k in range(len(x)) if x[k] != y[k]]
        size = x.itemsize
        bits = sum(
            bx[k * size : (k + 1) * size] != by[k * size : (k + 1) * size]
            for k in range(len(x))
        )
        worst_abs, worst_rel = 0.0, 0.0
        if x.typecode == "d":
            for k in places:
                if abs(x[k]) == float("inf") or abs(y[k]) == float("inf"):
                    worst_abs = float("inf")
                    worst_rel = float("inf")
                    continue
                d = abs(x[k] - y[k])
                worst_abs = max(worst_abs, d)
                scale = max(abs(x[k]), abs(y[k]))
                worst_rel = max(worst_rel, d / scale if scale else 0.0)
        print(
            "  %-16s %d of %d differ in bits (%d in value), largest difference %.3g, "
            "relative %.3g; first: %s"
            % (
                key,
                bits,
                len(x),
                len(places),
                worst_abs,
                worst_rel,
                ", ".join("[%d] %r | %r" % (k, x[k], y[k]) for k in places[:4]),
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
