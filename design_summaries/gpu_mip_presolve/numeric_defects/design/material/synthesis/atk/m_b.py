"""Second batch: chains, a hidden integer reader, the rounding of a moved coefficient, cross models."""
import sys
BASE = "/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_design"
inf = float("inf")
u52 = 2.0 ** -52
MODELS = {}
def add(name, note, cols, rows, **kw):
    d = {"note": note, "cols": cols, "rows": rows}
    d.update(kw)
    MODELS[name] = d

# a_sub68 with the integer reader behind a continuous alias (z - t = 0)
for name, order in (("UC3a_hidden_reader", (0, 1, 2, 3)), ("UC3b_hidden_reader_alias_first", (2, 3, 0, 1))):
    x0, x1, z, t = order
    cols = [None] * 4
    cols[x0] = (-2e7, 2e7, 1, 0)
    cols[x1] = (-1e7, 1e7, 1, 0.001)
    cols[z] = (0, 300, 0, 0)
    cols[t] = (0, 300, 1, -1)
    add(name, "x0 + x1 = 3; x0 + (1 + 34*2^-52) x1 + 0.002 z <= 3.39999996; z - t = 0, t integer",
        cols,
        [(3, 3, {x0: 1, x1: 1}), (-inf, 3.39999996, {x0: 1, x1: 1 + 34 * u52, z: 0.002}), (0, 0, {z: 1, t: -1})])
# the catalogue model itself, as the reference
add("UC3ref_a_sub68", "a_sub68 of the catalogue",
    [(-2e7, 2e7, 1, 0), (-1e7, 1e7, 1, 0.001), (0, 300, 1, -1)],
    [(3, 3, {0: 1, 1: 1}), (-inf, 3.39999996, {0: 1, 1: 1 + 34 * u52, 2: 0.002})])

# the rounding of a moved coefficient that does not cancel: 3 c - p = 0, 7 c + 2^-13 t <= S
S = -7e7 + 200 * 2.0 ** -13
add("IBPR_product_rounding", "3 c - p = 0; 7 c + 2^-13 t <= -7e7 + 200*2^-13; p integer in [-3e7, 3e7]; t <= 200 exactly",
    [(-3e7, 3e7, 1, 0), (-1e7, 1e7, 0, 0), (0, 300, 1, -1)],
    [(0, 0, {1: 3, 0: -1}), (-inf, S, {1: 7, 2: 2.0 ** -13})])

# a chain of six free singleton columns, each bound inside the band of the implied-bound test
d = 1.9e-7
cols = [(-inf, 4 - 6 * d, 0, 0), (6 + 5 * d, inf, 0, 0), (-inf, 3 - 4 * d, 0, 0), (7 + 3 * d, inf, 0, 0),
        (-inf, 2 - 2 * d, 0, 0), (8 + d, inf, 0, 0), (0, 1, 0, -1)]
vcost = [1, -1, 1, -1, 1, -1]
rows = []
for k in range(6):
    cols.append((0, 1, 0, vcost[k]))
    rows.append((10, 10, {k: 1, k + 1: 1, 7 + k: 1}))
add("BCH6_band_chain_of_six", "x_k + x_{k+1} + v_k = 10, k = 1..6; each bound of x_k is 1.9e-7 inside the implied one",
    cols, rows)
d = 1.9e-7
cols = [(-inf, 2 - 2 * d, 0, 0), (8 + d, inf, 0, 0), (0, 1, 0, -1)]
rows = []
for k in range(2):
    cols.append((0, 1, 0, vcost[4 + k]))
    rows.append((10, 10, {k: 1, k + 1: 1, 3 + k: 1}))
add("BCH2_band_chain_of_two", "the same with two levels (3.8e-7)", cols, rows)

sys.path.insert(0, BASE + "/repro/tools")
import exact as X
def from_file(name, note, path, loader):
    m = loader(path)
    MODELS[name] = {"note": note, "cols": [(c[0], c[1], c[2], c[3]) for c in m["cols"]],
                    "rows": [(r[1], r[2], r[0]) for r in m["rows"]]}
from_file("XU_band_bound", "design-units: band_bound.txt", BASE + "/design-units/models/band_bound.txt", X.load_rows_first)
from_file("XU_band_bound_b", "design-units: band_bound_b.txt", BASE + "/design-units/models/band_bound_b.txt", X.load_rows_first)
from_file("XU_int_hole", "design-units: int_hole.txt", BASE + "/design-units/models/int_hole.txt", X.load_rows_first)
# ledger's own models
add("XL1_band_after_singleton", "design-ledger L1",
    [(0.0, 1 - 1.5e-7, 0, -1.0), (0.0, 1.0, 1, 0.0), (0.0, 1.0, 1, 0.0)],
    [(-inf, 1e4 * (1 - 1.5e-7), {0: 1e4}), (1.0, 1.0, {0: 1.0, 1: 0.5, 2: 0.5})])
add("XL2_band_after_redundant", "design-ledger L2",
    [(0.0, 1 - 1.5e-7, 0, -1.0), (0.0, 1.0, 1, 0.0), (0.0, 1.0, 1, 0.0), (0.0, 1.0, 1, 0.0)],
    [(-inf, 1e4 * (1 - 1.5e-7) + 1.0, {0: 1e4, 3: 1.0}), (1.0, 1.0, {0: 1.0, 1: 0.5, 2: 0.5}), (-inf, 2.0, {3: 1.0, 1: 1.0})])
add("XL3_tightening_side_and_drift", "inventory X2 / ledger L3",
    [(0.0, 100.0, 1, 1.0), (0.0, 100.0, 1, 1.0)],
    [(100.00000095, inf, {0: 1 - 9e-10, 1: 2.0}), (-inf, 150.0, {0: 1.0, 1: 2.0})])
add("XL5_start_cross_plus_redundancy", "design-ledger L5",
    [(0.0, 1.0, 0, 1.0), (0.0, 1.0, 0, 1.0)], [(2.0000008, 2.0, {0: 1.0, 1: 1.0})])
