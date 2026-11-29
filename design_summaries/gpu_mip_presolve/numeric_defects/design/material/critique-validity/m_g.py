"""Verdicts: every row within the tolerance at one point, an exact step puts all of it into one row."""
inf = float("inf")
MODELS = {}
def add(name, note, cols, rows):
    MODELS[name] = {"note": note, "cols": cols, "rows": rows}
add("VS1_three_rows_spread", "x = 1.0000006; y = 0.9999994; x - y = 0 (x = 1.0000002, y = 0.9999998: rows off by 4e-7, 4e-7, 4e-7)",
    [(0, 10, 0, 1), (0, 10, 0, 1)],
    [(1.0000006, 1.0000006, {0: 1}), (0.9999994, 0.9999994, {1: 1}), (0, 0, {0: 1, 1: -1})])
add("VS2_alias_then_row", "x - y = 0; x + z = 2.0000006; y + z = 1.9999994; z in [0, 5]",
    [(0, 10, 0, 1), (0, 10, 0, 1), (0, 5, 0, 0)],
    [(0, 0, {0: 1, 1: -1}), (2.0000006, 2.0000006, {0: 1, 2: 1}), (1.9999994, 1.9999994, {1: 1, 2: 1})])
add("VS3_int", "2 x + y = 7.0000006; y = 0.9999994 (row); x integer: x = 3, y = 1 has the rows off by 6e-7 and 6e-7",
    [(0, 10, 1, 1), (0, 10, 0, 1)],
    [(7.0000006, 7.0000006, {0: 2, 1: 1}), (0.9999994, 0.9999994, {1: 1})])
