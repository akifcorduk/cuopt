Part 3 of the attack on the triage of the campaign seeds: other paths to a lost optimum,
without the parallel rows. Engines: fa8430e24 (M1), ff6af6000 (start), 6cfddea0e (head), each
from a git archive export, default options unless said; exact checks with ../tools.

1. A coefficient that should cancel stays after a doubleton substitution: THREE LOSSES.

   1a. models/two_stage_b.txt, clean data, default options, all three engines:
         row 0:  x0 - 49 x1 = 0
         row 1:  x0 - x2 = 0
         row 2:  (-1 - 2^-17) x0 + 49 x1 + 2^-17 x2 - 2 x3 + 2 x4 = -2
         x0 integer in [-3, 0] with cost 1, x1 continuous in [-1, 1], x2 integer in [-3, 0],
         x3 and x4 binary.
       The coefficients of x0 in row 2 cancel in the model: x0 is free in [-3, 0], x3 = 1,
       x4 = 0, optimum -3. The substitution x1 = fl(1/49) x0 leaves -2^-17 - 2^-53 on x0
       (49 * fl(1/49) is 1 - 2^-53), which is far from zero; the substitution x2 = x0 then
       leaves -2^-53 = -1.1e-16, and the cancellation test compares that with tol.cancellation
       times the two terms of this last step, 2^-17 each: 1.1e-16 > 1.5e-17, the coefficient
       stays. Row 2 is -1.1e-16 x0 - 2 x3 + 2 x4 = -2 and forcing at x0 = 0: the engine fixes
       x0 = 0. Oracle: "the reduced optimum is 0., the base optimum -3." Exact trace:
       two_stage_b_exact_trace.txt (4 feasible assignments before the doubleton step, 1 after).
       models/two_stage_a.txt is the same with three continuous columns (-5 against 0; outside
       the class of the oracle, exact check only). No skew, no huge bound, no parallel rows.
       In the engine since M1 at least. Cause: the cancellation test is relative to the last
       two terms; a coefficient that was built in two steps, the first of which nearly
       cancels, keeps the rounding of the first step. A forcing row then reads 1e-16 as exact.

       models/decimal_c.txt, the same in decimals, default options, head engine:
         x0 - x1 = 0,  x0 - x2 = 0,  -1.00001 x0 + x1 + 0.00001 x2 - 2 x3 + 2 x4 = -2,
         x0, x1, x2 integer in [-3, 0], cost 1 on x0.
       As doubles the three coefficients of x0 add up to -6.55e-17 and not to zero, so the
       model, read exactly, has x0 = 0; read as the decimals it was written in, or within any
       tolerance, x0 is free and the optimum is -3. The engine keeps -6.55e-17 x0 (3.3e-12 of
       the last two terms), the forcing row fixes x0 = 0, and the oracle fails the result:
       "the reduced optimum is 0., the base optimum -3." (decimal_c_exact_trace.txt). Here the
       engine is right for the doubles and wrong for the model; which of the two it answers
       for is the owner's decision; the oracle, which reads rows of data that are no integers
       within 1e-9, answers for the model.

   1b. models/skew_seed_9000001738_parallel_equations.txt (campaign with --skew, part 5;
       variant 8, small budgets), head engine:
         row 0: 3 x0 + 3 x1 = 5;  row 1: 3 x0 + 3 (1 + 3 * 2^-38) x1 = 5;
         row 2: -3 x0 - 3 (1 + 2 * 2^-38) x1 >= -5;  x0 >= 0 continuous with cost -3, x1 binary.
       The model has the point x1 = 0, x0 = 5/3 exactly (optimum -8). The substitution
       x0 = fl(5/3) - x1 leaves 3.3e-11 x1 in row 1 and -2.2e-11 x1 in row 2, and sides that
       are one rounding of 5 off (2.2e-16). In row 2 bound propagation divides the one by the
       other: x1 <= -1e-5, an integer bound of -1, infeasible. Exact trace:
       skew_seed_9000001738_exact_trace.txt.
       The row rules would delete such a row as redundant within the tolerance; with their
       budget spent, or when the row holds other entries, bound propagation reads it first.
       The campaign of part 5 has such results with default options as well.

   1c. ../part2/models/a_sub68.txt, all three engines, default options: x0 + x1 = 3 and
       x0 + (1 + 68 * 2^-53) x1 + 0.002 t <= 3.39999996 with x1 integer in [-1e7, 1e7].
       The substitution x1 = 3 - x0 leaves -7.5e-15 on x0 and deletes it as cancelled
       (tol.cancellation, 1e-12 of the two terms). Over the range of x0 that term is 7.5e-8,
       which is 3.8e-5 in the units of t: t <= 199 where the model allows 200 (rationals).
       The cancellation test knows neither the range of the column nor who reads the row.

2. The alias of simple probing from a bound that carries an outward move (engine of
   97e798e44, trace build from an archive export): no loss found; probe_m2f.txt.
   models/probe2.txt is the model of the test parallel_skewed_rows_keep_the_optimum (first
   row times 3/2) with a binary in place of x0. The engine of 97e798e44 loses its optimum
   (0 against -2), by the parallel rows at step 22, as ff6af6000 does: that tree has no
   limit. Simple probing has no finding on it. 6cfddea0e keeps the optimum.
   models/probe1.txt is a model made for the alias, with an equation that a binary p splits:
         E:  -3 p + 3 x1 + y = 9      R:  -2 p + 3 x1 - 2 x2 + 2 x3 = 7      -3 x1 + 2 w <= -9
         x1 continuous in [-3e19, 2e20], the rest binary, cost -2 on p.
   R gives x1 <= 11/3 + 1.85e-12, E is the equation that p splits, and R is the row in which
   the coefficient of p would cancel. The engine of 97e798e44 keeps the optimum -2; simple
   probing has no finding. Why, from the code (src/rules_simple_probing.cpp):
   a bound that was moved outward gives the other entries of the equation MORE room, so the
   gap of the forcing test is positive by |a| times the move. forcing() takes a positive gap
   with a continuous column only up to the error bound of the activity plus 8 rounding units
   of its terms (after refresh_activity), and slack_fits() then limits gap plus error bound to
   8 rounding units of the term plus probing_slack * tol.zero * tol.feasibility = 1e-15,
   because reach() is never below the coefficient of the column in the probed row. An alias
   written by simple probing is therefore off by about 1e-15 at most, four orders below what a
   single substitution leaves as a coefficient (tol.cancellation). The path of 1a (two steps)
   is open for these aliases as for those of the doubleton equations: the code is shared.

3. Row tightening applied twice: no loss, by argument. Coefficient strengthening reads the
   explicit bounds, writes |a| = d + error bound (rounded up, never below the true d) and
   applies only for |a| > d + error + feasibility, so a second application needs a bound that
   moved by more than the tolerance and is then exact for the new bounds; bounds only tighten,
   so a row that was strengthened on a bound that was moved outward stays valid. The integral
   scaling writes exact integers and is idempotent; its drift over the bounds is limited per
   application (coefficient_rounding_share) and a second drift needs a new coefficient that is
   no integer, which only a substitution gives. Not accounted across applications; no chain
   constructed.

4. Dual fixing at a moved bound: no lost point, by argument. The column has no lock in the
   direction of the move, so every row that still holds it accepts the larger value; the row
   that gave the bound was deleted as redundant within the tolerance and is violated by the
   error bound of its activity (1e-12 in the seeds). The result is a point that the model
   accepts within the tolerance and that is better than the optimum by the cost times the
   move: class (a) of the triage, a relaxation, not a loss.
