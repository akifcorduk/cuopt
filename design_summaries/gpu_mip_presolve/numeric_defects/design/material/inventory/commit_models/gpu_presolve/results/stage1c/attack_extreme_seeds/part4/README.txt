Part 4 of the attack on the triage of the campaign seeds: the three allowances of the oracle
(tests/oracle.cpp of 6cfddea0e: slack_in_objective, offset_rounding, exact_objective).
All runs on this machine, engines and oracles from git archive exports.

(a) Is the engine inside its rule on the seeds
    class_a_moves.txt (../tools/class_a.sh, moves.py): the eight seeds of class (a) on the
    trace build of 6cfddea0e. For every bound of a continuous column that changes, the exact
    bound that its row implies (rationals) and the outward move. The moves are 1.2e-12 to
    5.9e-9 in the units of the column, below the cap of the guard (activity_error_share *
    feasibility = 1e-7), and each is the error bound of the activity as it was when the
    candidate was computed, over |a|, plus rounding (the column "rule allows" uses the
    activity of the step before the bound became explicit; where the record is older the
    number of updates differs, n1: 5 against 3). Move times cost is the loss of each seed:
    1.109e-9, 1.109e-9, 1.233e-9, 1.109e-9 (twice), 1.849e-9, 1.479e-9, 2.219e-9, the
    figures of the triage. Rules read: rules.hpp (b) and candidate_slack (src/implied.hpp)
    for the move, (a) for the row that is then redundant within the tolerance, (f) for the
    dual fixing at the bound.
    class_b_offsets.txt (../tools/class_b.sh): the eleven seeds of class (b) and the far
    point. The offset of the state is the pair that the triage lists; the double of the
    reduced model loses 4 to 12, half a unit in its last place is 2048 to 1.05e6.

(b) Are the allowances tight
    seed_tightness.txt (../tools/seed_tight.sh): wrong engines (../tools/my_mutants.py) on the
    seeds with the oracle of ff6af6000 (old) and of 6cfddea0e (new), release build.
      the engine itself:        old fails the 20 seeds, new passes them
      ax_bound_x2   (a bound moved outward by twice its slack): new PASSES all 8 seeds
      ax_bound_x8, ax_bound_x64:                                new fails all 8
      ax_bound_mirror (moved inward by its slack):              new fails all 8
      ax_offset_ulp (offset one double above):   new fails the 11 seeds of class (b)
      ax_offset_ulp_down (one double below):     old and new PASS the 11 seeds (the results
                    have dual findings, where a crushed point may cost less)
    Campaign of the table of wrong engines (first seed 8000000000, 32,000 seeds per profile,
    no option, --singletons, --columns: 1,440,000 models), oracle failures old -> new:
      ax_bound_x2, x8, x64:      0 -> 0   (no model of the campaign sees them, with either)
      ax_bound_cap2 (outward by 2 * activity_error_share * feasibility): 543 -> 543
      ax_bound_in   (inward by that cap):                                7,959 -> 7,959
      ax_offset_ulp, ax_offset_ulp_down:  0 -> 0 (the second presolve fails 302,342 each)
      ax_cost_1e8_up   (1e-8 added to the offset per fixed cost column): 330,210 -> 325,252
      ax_cost_1e8_down (1e-8 taken from it):                             327,300 -> 322,314
    So: the allowance for the optimum takes four times the move of the engine (the seeds
    have 2.7 to 4), and an engine that moves twice as far passes; twice the cap, a move
    inward and a lost cost of 1e-8 fail in a campaign as before, the last on 1.5 percent
    fewer models; an offset that is one double off is seen by the oracle on the seeds in
    one direction and by no campaign model in either.
    allowance_reach.txt (../tools/allow_stats.cpp): 13 generated profiles, 100,000 seeds
    from 5000000000, three option sets, 3,900,000 models. Against the old tolerance of the
    comparison, 1e-9 * max(1, |optimum|):
      slack_in_objective is above it on 78 of 1,837,437 models with an optimum, never above
      ten times it; the largest is 1.18e-8 (7.4 times the old tolerance). That is the
      largest loss of cost below the optimum that the oracle now accepts in this sample.
      offset_rounding is above it on 713 of 1,920,223 results with a reduced model, all of
      them on base models without an optimum, where it enters the crush test only; the
      largest is 8.39e6. With an optimum the old relative tolerance is always the larger
      one (the optimum is then of the size of the offset).

(c) One-sidedness of the allowance for the optimum
    optimum_kept() adds the slack only for value < optimum; ax_bound_mirror, the restriction
    of exactly the size of the engine's relaxation, fails on all 8 seeds, and ax_bound_in
    fails the same 7,959 campaign models with both oracles. The rounding of the offset is
    allowed both ways, in the reduced optimum and in the crush test; the objective of the
    postsolved optimal point has no allowance upward.

(e) The repair in the engine that the triage names for class (a)
    In candidate_of_finite_rest (src/implied.hpp) the error bound of the rest of a row counts
    the column's own term, which the candidate takes out; summing the rest again when the
    own term is the largest of the activity gives an error bound without it.
    candidate_repair_counts.txt (../tools/patch_cand.py, counters only, no result changed):
    257 dump files (240 benchmark, 17 local; 243 distinct instances), default options:
      188,036,737 candidates whose own term is in the activity; in 73,559,051 of them the own
      term is the largest that the activity held; in NONE of them is the error bound over |a|
      above the rounding of the bound and above tol.zero * tol.feasibility (1e-15, the size
      below which refresh_activity takes an error bound to decide nothing). The path would
      be taken 0 times on these instances and cost nothing.
      (Without that floor, "above four rounding units of the bound" alone holds for 5,161,294
      candidates, 647,907 of continuous columns: a bound of 0 has no rounding. A pass over
      the rows of all of them is 23,586,955 slots, 6.6 percent of the work of bound
      propagation on these dumps, 355,431,428 units. The floor is needed.)
      No dump has a finite bound of size 1e15 or more; the largest are 1e12 (mas74, mas76);
      108 bounds are 1e9 or more, in 4 dumps, 105 of them on integer columns of atlanta-ip
      (../tools/count_bounds.cpp).
    1,500,000 random models (15 profiles, 100,000 seeds from 13000000000, no option):
      7,535,704 candidates, 2,337,245 with the own term largest, 40,845 on the path (29,498
      of continuous columns), 110,178 row slots for them: 0.5 percent of the slots of the
      rows of all candidates (20,733,596).
    Who should carry it: the engine. On the 257 dumps it is free and changes nothing. In the
    generator's class a row holds one line column, so the own term is the only huge term of
    a row and the eight seeds become exact; and the same error bound is where the skew of
    25,000 units of the lost optimum came from (a coefficient strengthened on a bound that
    was moved outward by it). The allowance of the oracle then has nothing left to cover in
    the generator's models; it can stay as a margin for rows with two huge terms, or go, which
    is a campaign on the node to decide. Not built here: the engine is within its rule, and a
    change of bound propagation needs its own identity and campaign runs.

(d) The wrong engines of check/make_mutants.py before and after the oracle change
    wrong_engines_old_new_oracle.txt, wrong_engines_comparison.txt (../tools/run_mutant.sh,
    run_all.sh, compare.py). Each of the 117 wrong engines of 6cfddea0e (generated from the
    clean export; every replacement text matched) and the engine itself was built with the
    release flags and linked twice with the fuzz tool of 6cfddea0e: with the oracle of
    6cfddea0e and with tests/oracle.cpp of ff6af6000. The same engine, the same seeds, two
    oracles: first seed 8000000000, 32,000 seeds per profile, no option, --singletons,
    --columns, 1,440,000 models per engine and oracle. (r_dbl_bounds leaves a function unused
    and was built with -Wno-unused-function.)
      No engine loses a campaign verdict: 99 of the 117 have one with the old oracle and the
      same 99 with the new one. The 18 without one are the same in both (ev_scale, ev_sides,
      fc_guard, fs_drift, fs_guard, fs_limited, fs_shared, pr_equation_free, pr_no_drift,
      pr_share_one, pr_side_blind, pr_sub_no_drift, pr_target_free, pr_tie_index,
      r_alias_drift, zs_guard and the two new ones, ps_takes_skewed and ps_subtracts_skewed).
      The oracle is the only campaign verdict of 11 engines (a_exp_tight, cr_uncounted,
      fs_any_side, fs_not_dual, fs_side, m_coef, m_dualcost, m_infeasible, m_propcut,
      r_explicit, zs_infinite); their counts are the same with both oracles.
      The oracle failures differ for two engines, by one model each: obj_alias_abs 10,203 ->
      10,202 and r_dbl_cost 14,825 -> 14,824. The engine itself: 0 failures with both.
    Not run: the 505 tests against each wrong engine (the triage's table has them); the
    wrong engines in the assertion build.
