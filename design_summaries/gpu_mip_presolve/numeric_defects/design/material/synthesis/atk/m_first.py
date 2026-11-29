inf = float("inf")
MODELS = {
 # catalogue B2 as a check of the harness
 "chk_B2": {"cols": [(0, 10, 1, 1)], "rows": [(20000.004, inf, {0: 1e4})]},
 # V1: singleton row with a big coefficient gives a bound of a continuous column; an alias moves
 # the bound to an integer root, whose rounding is in the units of the column.
 "V1_bound_then_int_root": {
   "note": "1e4 c >= 20000.004; c - p = 0; c continuous, p integer",
   "cols": [(0, 10, 0, 0), (0, 10, 1, 1)],
   "rows": [(20000.004, inf, {0: 1e4}), (0, 0, {0: 1, 1: -1})]},
}
