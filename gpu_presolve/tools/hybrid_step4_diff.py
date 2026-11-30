# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two GPRSCSR1 dumps array by array.

Usage: hybrid_step4_diff.py <a.csr> <b.csr>

Per array: the number of elements whose bits differ, the largest absolute
and relative difference of the values, and the first differing elements.
For two reduced models of one instance (gprs_presolve --dump-reduced).
"""

import struct
import sys
from array import array


def read(path):
    """Return the arrays of a dump by name."""
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == b"GPRSCSR1", path
    nrows, ncols, nnz = struct.unpack_from("<qqq", data, 8)
    at = 32
    out = {"sizes": [nrows, ncols, nnz]}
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
        ("objective_offset", "d", 1),
    ):
        values = array(code)
        size = values.itemsize * count
        values.frombytes(data[at : at + size])
        at += size
        out[name] = values
    return out


def main():
    """Print the differences."""
    a, b = read(sys.argv[1]), read(sys.argv[2])
    print("sizes: %s against %s" % (a["sizes"], b["sizes"]))
    for name in a:
        if name == "sizes":
            continue
        x, y = a[name], b[name]
        if len(x) != len(y):
            print("%s: lengths %d against %d" % (name, len(x), len(y)))
            continue
        if x.tobytes() == y.tobytes():
            print("%s: equal (%d)" % (name, len(x)))
            continue
        differ = [k for k in range(len(x)) if x[k] != y[k]]
        # A double that differs only in the sign of a zero, or two NaN.
        bits = 0
        if x.typecode == "d":
            bits = sum(
                1
                for k in range(len(x))
                if struct.pack("<d", x[k]) != struct.pack("<d", y[k])
            )
        if not differ and not bits:
            print("%s: equal (%d)" % (name, len(x)))
            continue
        largest = max((abs(x[k] - y[k]) for k in differ), default=0.0)
        relative = max(
            (
                abs(x[k] - y[k]) / max(abs(x[k]), abs(y[k]), 1e-300)
                for k in differ
                if abs(x[k]) != float("inf") and abs(y[k]) != float("inf")
            ),
            default=0.0,
        )
        print(
            "%s: %d of %d values differ (%d bit patterns), largest difference "
            "%.3g, largest relative %.3g; first: %s"
            % (
                name,
                len(differ),
                len(x),
                bits,
                largest,
                relative,
                ", ".join(
                    "[%d] %r against %r" % (k, x[k], y[k]) for k in differ[:6]
                ),
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
