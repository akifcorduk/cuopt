# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import array
import struct
import sys

D = "/home/scratch.acoerduek_sw/gpu_presolve_deps/"
for spec in sys.argv[1:]:
    folder, name = spec.split(":")
    path = D + folder + "/" + name + ".csr"
    with open(path, "rb") as f:
        head = f.read(32)
        nrows, ncols, nnz = struct.unpack("<qqq", head[8:32])
        f.seek(32 + (nrows + 1) * 8 + nnz * 4 + nnz * 8)
        lo = array.array("d")
        lo.frombytes(f.read(nrows * 8))
        up = array.array("d")
        up.frombytes(f.read(nrows * 8))
    inf = float("inf")
    ranged = sum(1 for a, b in zip(lo, up) if a > -inf and b < inf and a < b)
    eq = sum(1 for a, b in zip(lo, up) if a == b)
    print(
        "%-22s rows %9d: equations %9d, ranged %8d, one-sided %9d"
        % (name, nrows, eq, ranged, nrows - eq - ranged)
    )
