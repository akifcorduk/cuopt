Part 2 of the attack on the triage of the campaign seeds (commit 6cfddea0e): the lost optimum.
All runs on this machine (macOS, Apple clang), engines built from git archive exports.

1. The trace, redone
   Tools: ../tools/attack_trace.cpp (the engine with a hook after every step, every double
   printed as a hex float), ../tools/exact_trace.py (rational arithmetic: the integer columns
   are enumerated, the continuous ones eliminated by Fourier-Motzkin). Not the triage's scripts.
   Model: models/lost_model.txt (profile huge_parallel, seed 1000213883241, --columns).
   lost_seed_exact_trace_fa8430e24.txt: the exact optimum and the exact feasible set of the
   stored model after each of the 39 steps of the engine of fa8430e24, and the optimum with
   rows and bounds read within 1e-9.
   lost_seed_models_fa8430e24.txt: the stored models around the decisive steps.
   Result: the exact optimum is -10 after every step up to step 21 and -8 from step 22, the
   call of the parallel rows that merges row 2 into row 0 and closes row 0 to an equation.
   The feasible set is the two points (x0, x1) = (4, 3) and (5, 11/3) up to step 21 and the
   point (4, 3) from step 22. Read within 1e-9 the optimum is -10 until step 29 and -8 from
   step 30, the forcing row. The steps before are exact and follow their rules:
   - step 15 (make_explicit): x1 <= 11/3 + 1.85e-12. The candidate of row 1 is 11/3 with an
     exact residual; candidate_slack moves it outward by 4 rounding units of the bound plus
     the error bound of the minimum activity over |a|, 5 updates * 2^-106 * 9e19 / 3. The
     activity held the term 3 * (-3e19) of x1 itself, and the rest is that sum less the term:
     its error bound has to count the term (the true error of this sum is 0). The guard holds
     (5.5e-12 <= 1e-7 * 3). An outward move keeps every point.
   - step 18 (coefficient strengthening of row 0): M - b = 4/3 + 3.7e-12 with M read from that
     bound; the new row -(4/3 + 3.7e-12) x0 + 2 x1 <= 2/3 - 1.48e-11 gives x1 <= 3 at x0 = 4
     and x1 <= 11/3 + 1.85e-12, the bound, at x0 = 5: the same set, by rules.hpp (c).
   Engines: fa8430e24 loses the optimum on lost_model.txt and on lost_head_model.txt (row 0
   times 3/2); ff6af6000 passes the first and loses the second; 6cfddea0e passes both with
   the limit at 0, 64 and 4000 units and loses the second at 30000 units and without a limit
   (the pair is skewed by 25,000 units).

2. (a) A pair below 64 rounding units that loses an optimum
   models/a_side60.txt: x0 binary, t integer in [0, 402653194] with cost -1,
     row 0:  1 <= x0 + 2^-10 t
     row 1:       x0 + 2^-10 (1 - 60 * 2^-53) t <= 393216 - 45 * 2^-34
   Row 1 allows t = 402653184 = 3 * 2^27 at x0 = 0 exactly. The two rows are of one size and
   skewed by 60 units; the drift over the bounds is 2.6e-9, within every share. The merge
   keeps row 0 and gives it the side of row 1: t <= 402653184 - 2.68e-6, and the integer bound
   becomes 402653183. Engine of 6cfddea0e, default options: "the reduced optimum is
   -402653183., the base optimum -402653184." (a_side60_exact_trace_head.txt: the largest
   integer value of t that the stored model allows, per step; the merge is step 7).
   With 64 and 68 units the pair is left (the limit), with 0 and 4 units the optimum is kept.
   With the limit at 0 the model passes. The condition: units * 2^-53 * |bound of an integer
   column| above the feasibility tolerance (1e-6), with a coefficient small enough for the
   drift limit: bounds from 1.4e8 at 64 units, from 2.25e9 at 4 units, from 2.25e6 at 4000.
   models/a_sub60.txt: the same in the subtraction. x0 + x1 = 3, x1 integer in [-1e7, 1e7],
     x0 + (1 + 60 * 2^-53) x1 + 0.002 t <= 3.39999996, t integer in [0, 300] with cost -1.
   t = 200 satisfies the model exactly at x1 = -1e7 (checked in rationals); the engine of
   6cfddea0e subtracts (60 units, drift 6.7e-8) and leaves t <= 199.
   models/a_sub68.txt (68 units): the limit refuses the subtraction, and the doubleton
   substitution then drops the coefficient 7.5e-15 of x1 as cancelled (tol.cancellation is
   1e-12 of the two terms, 9000 units) and t <= 199 all the same: the limit of the parallel
   rows is not the loosest place where a difference of this kind is dropped.
   Not repaired (see the report: one cause, three places, a decision of the owner).

   (b) A pair merged where the kept row stays as it is: no lost point exists. In that case
   merge() calls delete_row for the removed row and push_parallel_row and nothing else
   (src/rules_parallel_rows.cpp, the two set_row_* calls are behind new != kept). The model
   after the step is the model before it without one row. What it gains are points that the
   removed row rejects by at most the drift and the closed crossing, each within its share of
   the tolerance.

   (c) What the limit refuses: count/counts.txt (the engine with counters, ../tools/
   patch_count.py; columns: merge_identical merge_near merge_drift m_le4 m_le64 m_le4000
   m_above merge_made merge_made_near merge_skew_stop sub_near s_le4 s_le64 s_le4000 s_above
   sub_skew_stop sub_made sub_made_near).
   Random models, generator as it is, first seed 12000000000, 200,000 seeds per profile, 15
   profiles, no option / --singletons / --columns: 9,000,000 models per limit, release build.
     limit 0:    16 merges and 14 subtractions stopped; 9 merges and 6 subtractions fewer
                 than without a limit (of 2,854,532 and 70,221)
     limit 64:   0 and 0; the same merges and subtractions as without a limit
     limit 4000: 0 and 0
     no limit:   0 and 0
   Pairs with a skew above 0 that reach the test: 33 merges and 6 subtractions between 4 and
   64 units, none between 64 and 4000, 326,736 merges above 4000 (108,912 in each of the
   three option sets alike, so from the two profiles whose models no option changes; the
   profile scale_chain draws rows that are skewed by 2^-31, of unequal size, which are
   refused before the skew is read; not counted per profile).
   With a limit of 4000 units a pair that is skewed by 3000 loses an optimum on
   models/a_side3000.txt (an integer bound of 1.26e7): "the reduced optimum is -12582911.,
   the base optimum -12582912."; with 64 the pair is left.
   The 240 benchmark dumps and the 17 local dumps, default options: nothing stopped at 0, 64,
   4000 units or without a limit; 441,797 merges and 9,480 subtractions in each; no pair with
   cores that are no exact multiples takes a side or is subtracted; status, sizes and
   reduced-model hash identical on all of them at the four limits.
