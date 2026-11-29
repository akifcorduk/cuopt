inf = float("inf")
MODELS = {}
def add(name, note, cols, rows):
    MODELS[name] = {"note": note, "cols": cols, "rows": rows}
# start-step closure (6e-7) then the integer alias edge rounds its side (3.5e-7): 9.5e-7 in all; with tightening off
add("T3_start_cross_int_alias", "1000 x - 1000 y in [1000+9.5e-7, 1000+3.5e-7], x, y integer (x = y + 1 is 9.5e-7 off)",
    [(0, 10, 1, 1), (0, 10, 1, 0)], [(1000.00000095, 1000.00000035, {0: 1000, 1: -1000})])
add("T4_start_cross_int_alias_over", "1000 x - 1000 y in [1000+1.5e-6, 1000+9e-7] (x = y + 1 is 1.5e-6 off; relaxed infeasible)",
    [(0, 10, 1, 1), (0, 10, 1, 0)], [(1000.0000015, 1000.0000009, {0: 1000, 1: -1000})])
