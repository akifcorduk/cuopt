"""Third batch: minimal forms of what the campaign found."""
inf = float("inf")
MODELS = {}
def add(name, note, cols, rows):
    MODELS[name] = {"note": note, "cols": cols, "rows": rows}
# band of the implied-bound test on a root whose bounds came through an alias of scale 1e7
add("UB1_band_times_alias_scale", "1000 p + 1e-4 c = 6e-7 (c = 6e-3 - 1e7 p), c in [-1, 0]; p + w + v = 1e-7, w, v in [0, 5e-8]",
    [(0, 1000, 0, 0), (-1, 0, 0, 0), (0, 5e-8, 0, -1), (0, 5e-8, 0, -1)],
    [(6e-7, 6e-7, {0: 1000, 1: 1e-4}), (1e-7, 1e-7, {0: 1, 2: 1, 3: 1})])
add("UB2_band_times_alias_scale_1e3", "p - 1e-3 c = 0 (c = 1e3 p), c in [0.2, 1000]; p + w + v = 1, w, v in [0, 0.5]",
    [(-10, 10, 0, 0), (0.2, 1000, 0, 0), (0, 0.5, 0, -1), (0, 0.5, 0, -1)],
    [(0, 0, {0: 1, 1: -1e-3}), (1, 1, {0: 1, 2: 1, 3: 1})])
# a redundant row that leans on a bound, then the rounding of an integer root in an alias transfer
add("S1r_redundant_gain_then_int_root", "x2 + 1e4 x0 >= 20000 - 1.2e-6 (redundant for x0 >= 2); -1000 x1 + 2 x0 = 3.9999996, x1 integer",
    [(2, 1002, 0, 0), (0, 1, 1, 0), (0, 1, 0, 0)],
    [(19999.9999988, inf, {2: 1, 0: 1e4}), (3.9999996, 3.9999996, {1: -1000, 0: 2})])
add("S1r2_redundant_gain2", "2 x1 + 2 x0 - 0.001 x2 <= 2004.0000004 (redundant), x1 - 3 p = 1000.0000009 - ... gain 2",
    [(0, 2, 1, -1), (0, 1000, 0, 0), (0, 10, 1, 0)],
    [(2000333.3333336334, 2000333.3333336334, {0: 1e6, 2: 1, 1: 1.0 / 3.0}), (-inf, 2004.0000004, {2: -0.001, 0: 2, 1: 2})])
