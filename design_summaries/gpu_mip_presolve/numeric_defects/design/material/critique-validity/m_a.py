"""First batch of own attack models (critique-validity)."""
inf = float("inf")
u52 = 2.0 ** -52
MODELS = {}
def add(name, note, cols, rows, **kw):
    d = {"note": note, "cols": cols, "rows": rows}
    d.update(kw)
    MODELS[name] = d

# ---- S: a bound that stands for a row with a large coefficient, then a take in column units
add("S1_gain_then_int_root", "1e4 c >= 20000.004; c - p = 0; p integer root",
    [(0, 10, 1, 1), (0, 10, 0, 0)],
    [(20000.004, inf, {1: 1e4}), (0, 0, {1: 1, 0: -1})])
add("S1b_gain_then_cont_root_cross", "1e4 c >= 20000.004; c - p = 0; p <= 2.0000001 continuous",
    [(0, 2.0000001, 0, 1), (0, 10, 0, 0)],
    [(20000.004, inf, {1: 1e4}), (0, 0, {1: 1, 0: -1})])
add("S1c_gain_then_int_root_scale", "1e4 c >= 20000.004; c - 0.5 p = 0; p integer root (scale 0.5)",
    [(0, 20, 1, 1), (0, 10, 0, 0)],
    [(20000.004, inf, {1: 1e4}), (0, 0, {1: 1, 0: -0.5})])
# transfer rounding of a continuous root next to a large offset, times the gain of the bound
o = 100000000.0 / 3.0 * 0.999
add("S4_gain_then_transfer_rounding", "1e6 c >= 2000000.4; c - p = %r; min p" % o,
    [(-1e9, 1e9, 0, 1), (0, 10, 0, 0)],
    [(2000000.4, inf, {1: 1e6}), (o, o, {1: 1, 0: -1})])
o2 = 1e7 / 7.0
add("S4b_gain_then_transfer_rounding", "1e6 c >= 2000000.4; c - p = %r; min p" % o2,
    [(-1e9, 1e9, 0, 1), (0, 10, 0, 0)],
    [(2000000.4, inf, {1: 1e6}), (o2, o2, {1: 1, 0: -1})])

# ---- T: start-step crossing, then an integer alias edge that rounds its side
add("T1_start_cross_then_int_alias", "1000 x - 1000 y in [1000+1.7e-6, 1000+9e-7], x, y integer",
    [(0, 10, 1, 1), (0, 10, 1, 0)],
    [(1000.0000017, 1000.0000009, {0: 1000, 1: -1000})])
add("T1b_parallel_cross_then_int_alias", "1000 x - 1000 y <= 1000+9e-7 and >= 1000+1.7e-6",
    [(0, 10, 1, 1), (0, 10, 1, 0)],
    [(-inf, 1000.0000009, {0: 1000, 1: -1000}), (1000.0000017, inf, {0: 1000, 1: -1000})])
add("T2_int_alias_side_alone", "1000 x - 1000 y = 1000 + 9e-7 (one take of 9e-7)",
    [(0, 10, 1, 1), (0, 10, 1, 0)],
    [(1000.0000009, 1000.0000009, {0: 1000, 1: -1000})])

# ---- P: propagation, crossing in column units
add("P1_X3", "0.001 x + y <= -5e-7, x integer",
    [(0, 5, 1, 1), (0, 1, 0, 1)], [(-inf, -5e-7, {0: 0.001, 1: 1})])
add("P2_half", "0.5 x + y <= -6e-7, x integer",
    [(0, 5, 1, 1), (0, 1, 0, 1)], [(-inf, -6e-7, {0: 0.5, 1: 1})])
add("P3_half_cont", "0.5 x + y <= -6e-7, x continuous",
    [(0, 5, 0, 1), (0, 1, 0, 1)], [(-inf, -6e-7, {0: 0.5, 1: 1})])

# ---- VD: a verdict from a bound that stands for a row with a small coefficient
add("VD1_small_row_bound_then_cross", "1e-3 x >= 1e-3; x <= 0.9995 (row); x = 0.9995 is 5e-7 off",
    [(0, 10, 0, 1)], [(1e-3, inf, {0: 1e-3}), (-inf, 0.9995, {0: 1})])
add("VD1b_other_order", "x <= 0.9995 (row); 1e-3 x >= 1e-3",
    [(0, 10, 0, 1)], [(-inf, 0.9995, {0: 1}), (1e-3, inf, {0: 1e-3})])
add("VD2_two_cols", "1e-3 x >= 1e-3; x + y <= 0.9995, y >= 0",
    [(0, 10, 0, 1), (0, 1, 0, 1)], [(1e-3, inf, {0: 1e-3}), (-inf, 0.9995, {0: 1, 1: 1})])

# ---- LD: a real coefficient of a few rounding units next to a long range
add("LD1_drop_7units_reach1e9", "c - p = 0; -p + (1 + 7*2^-52) c + z <= 5; p, c in [0, 1e9]",
    [(0, 1e9, 0, -1), (0, 1e9, 0, 0), (0, 10, 0, -1)],
    [(0, 0, {1: 1, 0: -1}), (-inf, 5, {0: -1, 1: 1 + 7 * u52, 2: 1})])
add("LD1b_drop_2units_reach1e9", "the same with 2 units",
    [(0, 1e9, 0, -1), (0, 1e9, 0, 0), (0, 10, 0, -1)],
    [(0, 0, {1: 1, 0: -1}), (-inf, 5, {0: -1, 1: 1 + 2 * u52, 2: 1})])
add("LD2_three_drops_reach1e8", "three pairs, 7, 14 and 28 units, ranges 1e8",
    [(0, 1e8, 0, -1), (0, 1e8, 0, 0), (0, 1e8, 0, -1), (0, 1e8, 0, 0), (0, 1e8, 0, -1), (0, 1e8, 0, 0), (0, 10, 0, -1)],
    [(0, 0, {1: 1, 0: -1}), (0, 0, {3: 1, 2: -1}), (0, 0, {5: 1, 4: -1}),
     (-inf, 5, {0: -1, 1: 1 + 7 * u52, 2: -1, 3: 1 + 14 * u52, 4: -1, 5: 1 + 28 * u52, 6: 1})])
add("LD3_drop_1e-13_reach1e7", "c - p = 0; -p + (1 + 2^-43) c + z <= 5; ranges 1e7 (1.1e-6 in the row)",
    [(0, 1e7, 0, -1), (0, 1e7, 0, 0), (0, 10, 0, -1)],
    [(0, 0, {1: 1, 0: -1}), (-inf, 5, {0: -1, 1: 1 + 2.0 ** -43, 2: 1})])
