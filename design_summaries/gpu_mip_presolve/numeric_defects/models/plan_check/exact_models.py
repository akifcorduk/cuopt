# Verifier (validity): small models in exact arithmetic for batch steps of the plan.
from fractions import Fraction as F
from itertools import product
import math

print("== 1. Single-lock alias (R8): one column aliased by two lock rows in one step ==")
# cols: x (0), p1 (1), p2 (2), all binary. min p1 + p2. rows: x - p1 >= 0 ; x + p2 <= 1.
def feas(x, p1, p2): return x - p1 >= 0 and x + p2 <= 1
orig = min(p1 + p2 for x, p1, p2 in product((0, 1), repeat=3) if feas(x, p1, p2))
# R8 on the step-start state: row 1 gives x = p1 (lock down, cost 0), row 2 gives x = 1 - p2 (lock up, cost 0)
seq = min(p1 + p2 for x, p1, p2 in product((0, 1), repeat=3) if feas(x, p1, p2) and x == p1)
both = [p1 + p2 for x, p1, p2 in product((0, 1), repeat=3) if feas(x, p1, p2) and x == p1 and x == 1 - p2]
print(" original optimum", orig, "| one alias (sequential design)", seq, "| both aliases (batch through the forest)", min(both))
# premises of R8 for both rows on the start state
# row 1 as x - p1 >= 0: m' = -1, M' = 1, L' = 0; binary p1 (a' = -1): release m' + |a'p| >= L'; force: p1 = 1 -> x >= 1
print(" row 1 release", -1 + 1 >= 0, "force", True, "locks of x down:", 1, "| row 2 as -x - p2 >= -1: release", -2 + 1 >= -1, "force", True, "locks of x up:", 1)

print("== 2. Implied equation (A): two columns point at two rows in one step ==")
# min -x1 - x2 ; r1: x1 - 2 x2 <= 0 ; r2: x2 - 2 x1 <= 0 ; x >= 0, no upper bounds.
# original: ray (1,1): r1: 1-2 <= 0, r2: 1-2 <= 0, cost -2 per unit -> unbounded
ray = (F(1), F(1))
print(" ray (1,1) feasible:", ray[0] - 2 * ray[1] <= 0 and ray[1] - 2 * ray[0] <= 0, "cost along ray", -ray[0] - ray[1])
# up locks: x1: r1 only (a=1 > 0, finite upper); r2 holds x1 with a=-2 and a finite upper side: a down lock.
# both rows as equations: x1 = 2 x2 and x2 = 2 x1 -> x1 = 4 x1 -> x1 = 0
print(" both equations: x1 = 2 x2, x2 = 2 x1 -> only (0,0), objective 0: the unbounded model is reported bounded")
print(" one equation (sequential): x1 = 2 x2, x2 <= 4 x2: ray (2,1) feasible:", F(2) - 2 * F(1) == 0 and F(1) - 2 * F(2) <= 0, "-> still unbounded; x2 then has 2 up locks")

print("== 3. Merge of parallel columns (R9): bounds of a class of three by minimum and maximum ==")
# max x0 + x1 + x2, x in [0,1]^3, one row x0 + x1 + x2 <= 3 (parallel, equal costs, sigma = 1)
print(" exact merged column z = x0 + x1 + x2 in [0, 3], optimum 3")
pair = [(0 + min(1 * 0, 1 * 1), 1 + max(1 * 0, 1 * 1)) for _ in range(2)]
print(" pairwise merged bounds", pair, "-> combined by min and max: [", min(p[0] for p in pair), ",", max(p[1] for p in pair), "] optimum 2")
print(" literal 'minimum and maximum of the scaled bounds': [", min(0, 0, 0), ",", max(1, 1, 1), "] optimum 1")

print("== 4. Parallel rows: two equations subtracted from one target in one step ==")
# rows: T: x + y + s1 <= 4 ; E1: x + y + s2 = 3 ; E2: x + y + s3 = 2 ; all >= 0
x, y = F(1), F(0); s2, s3 = 3 - x - y, 2 - x - y; s1 = 4 - x - y
print(" point feasible:", x + y + s1 <= 4 and x + y + s2 == 3 and x + y + s3 == 2)
print(" T - E1:        s1 - s2 <= 1 :", s1 - s2 <= 1)
print(" T - E1 - E2 with the core dropped: s1 - s2 - s3 <= -1 :", s1 - s2 - s3 <= -1, "(value", s1 - s2 - s3, ")")

print("== 5. Bound transfer to an integer root: rounding after the reduction ==")
feas_tol = F(1, 10**6)
def rounded(lower, scale):  # transfer_bounds for an integer root
    slack = feas_tol / max(1, abs(scale))
    return math.ceil(lower - slack)
c1 = (F(20000005, 10**7), F(1))       # child 1: x = 1 * r, lower 2.0000005
c2 = (F(20000004, 10**7), F(1000))    # child 2: x = 1000 r, lower 2000.0004 -> r >= 2.0000004
per_candidate = max(rounded(*c1), rounded(*c2))
winner = max((c1, c2), key=lambda c: c[0])
print(" rounded per candidate, then max:", per_candidate, "| max of the values, then rounded with the winner's slack:", rounded(*winner),
      "| ... with the plain tolerance:", math.ceil(winner[0] - feas_tol))
print(" at r = 2 child 2 is", 1000 * 2, "below its lower bound 2000.0004 by", float(F(20000004, 10**4) - 2000))

print("== 6. Free singleton columns: cost of a shared column from two pivot rows ==")
big = 1e308
print(" each alone finite:", math.isfinite(0.0 + big), math.isfinite(0.0 + big), "| folded sum finite:", math.isfinite(big + big))

print("== 7. Crossing rule when the upper candidate lies below the existing lower bound ==")
# x in [0,1]; an earlier step deleted the redundant row 1e4 x >= 0. A candidate x <= -5e-7 arrives.
l, U = F(0), F(-5, 10**7)
print(" crossing", float(l - U), "<= tolerance; value by tighten_upper of today: ", float(l), "row 1e4 x >= 0 violation", float(max(0, -10**4 * l)))
print(" value 'the upper candidate':", float(U), "row 1e4 x >= 0 violation", float(max(0, -10**4 * U)))

print("== 8. Alias transfer at a crossing (batch): root takes the upper candidate ==")
# r in [-1,1], c1 in [5e-3,1], c2 in [-1,0]; rows 1e4 r - c1 = 0 ; r - c2 = 0
L, Uc = F(5, 10**3) / 10**4, F(0)
print(" transferred lower", float(L), "upper", float(Uc), "crossing", float(L - Uc))
r = Uc; c1 = max(F(5, 10**3), 10**4 * r); c2 = min(F(0), r)
print(" root at the upper candidate:", float(r), "c1 at its image moved into its bounds:", float(c1), "row 1 violation", float(abs(10**4 * r - c1)))
