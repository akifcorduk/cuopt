import struct, sys, difflib
from array import array

def read(path):
    data = open(path, "rb").read()
    assert data[:8] == b"GPRSCSR1"
    nrows, ncols, nnz = struct.unpack_from("<qqq", data, 8)
    at = 32
    out = {"nrows": nrows, "ncols": ncols, "nnz": nnz}
    for name, code, count in (("row_start", "q", nrows + 1), ("col_index", "i", nnz), ("value", "d", nnz),
                              ("row_lower", "d", nrows), ("row_upper", "d", nrows), ("col_lower", "d", ncols),
                              ("col_upper", "d", ncols), ("cost", "d", ncols), ("col_type", "B", ncols),
                              ("objective_offset", "d", 1)):
        v = array(code); size = v.itemsize * count
        v.frombytes(data[at:at + size]); at += size
        out[name] = v
    return out

def rows_of(m):
    rs = m["row_start"]
    return [list(zip(m["col_index"][rs[i]:rs[i+1]], m["value"][rs[i]:rs[i+1]])) for i in range(m["nrows"])]

def cols_of(m, rows):
    cols = [[] for _ in range(m["ncols"])]
    for i, r in enumerate(rows):
        for j, a in r: cols[j].append((i, a))
    return cols
