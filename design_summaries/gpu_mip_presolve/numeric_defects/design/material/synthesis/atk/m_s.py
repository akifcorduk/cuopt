"""Models rerun by the synthesis step (checks of critique claims)."""
inf = float("inf")
MODELS = {}
def add(name, note, cols, rows, **kw):
    d = {"note": note, "cols": cols, "rows": rows}
    d.update(kw)
    MODELS[name] = d
# validity critique, campaign seed 24 #2600 (the ledger's zone)
add("ZONE_24_2600", "x0 int [-1,0], x1 int [0,5], x2 int [0,1]; 11000.0000009 <= 1e4 x2 + 1e4 x1 - 1000 x0; 1e-4 x2 <= 0",
    [(-1, 0, 1, 0), (0, 5, 1, 0), (0, 1, 1, 0)],
    [(11000.0000009, inf, {2: 1e4, 1: 1e4, 0: -1000}), (-inf, 0, {2: 1e-4})])
# validity critique, campaign seed 24 #3557 (exact prototype rounds a side on a row with large rounding)
add("RHO_24_3557", "1e6 x0 = 1000000000.0000012, x0 integer (infeasible by 1.19e-6)",
    [(0, 2000, 1, 1)], [(1000000000.0000012, 1000000000.0000012, {0: 1e6})])
