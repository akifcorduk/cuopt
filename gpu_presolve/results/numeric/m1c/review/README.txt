results/numeric/m1c/review: the attack on step M1c of the numerical repair (the side shift of a
subtraction of the parallel rows, options_t::subtraction_shift), 2026-11-29.

Reviewed: branch numeric-m1c at 43a45e3db (base d2e49ffc3). Review branch review-numeric-m1c:
four commits on top of it,
  a6bc2af06  the right-hand side of a subtraction as a pair (repair, tests, wrong engines)
  469d15cdd  a target side that is the rounded multiple (model N5, pending test for M4)
  18247db58  the pair only for an equation as the model gave it (repair of a6bc2af06, test)
  04f684a8c  a fixed term in a large side at the default options (model, pending test for M4)
and the commits of this directory (615b22198 and the one with the test of huge coefficients).
The engine sources of all of them are those of 18247db58. Everything ran on the Mac (Apple clang, build_host_local.sh), at most 3 processes.
"Engine before" is d2e49ffc3; "tip" is 43a45e3db; "final" is 18247db58. None of the scripts
of results/numeric/m1c/tools was used; the tools here are the review's own, next to the
project's tools/run_engine.py, tools/run_campaign.sh, tools/numeric/judge.py and campaign.py.

WHAT WAS FOUND
1. The exact position of the tip read the right-hand side of the equation less its fixed terms
   as one double. With a column of equal bounds in both rows (x4 fixed at 0.1) that difference
   is no double, and the target kept its rounding times the factor: the residue of class B13
   through another door, at the default options. Model B13_fixed_column_default_decimal
   (2 rows, 5 columns): the judge says WRONG ("infeasible" for a model with the optimum 0) for
   the tip in 240 of 240 row and column orders and in 11 of 12 option sets, and exact for the
   rounded factor at the defaults: the new default was worse than the engine before on it.
   A family of 4,000 such models (tools/scan_fixcore.py): infeasible at the defaults on 1,672
   with the tip, 2,075 with the rounded factor, 0 with the final engine.
2. The first repair (a6bc2af06: a pair for every equation) was wrong for an equation that a
   merge has written with a fixed term in it: on 3,000,000 models of gprs_fuzz
   --free-singletons nine seeds failed with it and not with the tip (seven "infeasible" for an
   optimal model, three at the default options; with --singletons three more, all WRONG for
   the judge). 18247db58 reads the pair only where row_version of the equation is 0. With it
   the failing seeds of the two runs are those of the tip, seed for seed (8,989 and 8,309).
3. Not closed by any shift, pending for M4 with a model and a test each: the fixed term of
   the target at its own size (N4), a target side that is the rounded multiple (N5; of 6,000
   such models the exact shift reports 2,180 infeasible at the defaults, the rounded factor
   2,526; tools/scan_rounded.py), a fixed term in a large side at the default options (N3;
   seed 8101200088282). The reader in all of them is row tightening in the scaled row.

FILES
identity/identity_43a45e3db.txt, identity_18247db58.txt
    tools/identity_review.sh + identity_table.py: the engine before, the new one with
    --subtraction-shift factor and as it is, on the 240 benchmark dumps and the 17 local dumps,
    default options and --primal-only, every field of the run reports but the times.
exact_sides/sides_43a45e3db_264000.txt, sides_18247db58_264000.txt
    tools/exact_sides.py: 264,000 random models (seed 20261129, 222,742 subtractions, 356,534
    kept sides) under the parallel rows alone with no rebuild between the phases; the kept
    sides recomputed with Python fractions. Columns: see the head line of the table.
exact_sides/sides_18247db58_fixed_default_rebuilds.txt, ..._fixed_rebuild_every_phase.txt
    the family with a fixed column (40,000 models, seed 20261130) with the default rebuild
    fractions and with a rebuild after every phase (the term then enters the side before the
    subtraction: class N3).
exact_sides/boundary_models_18247db58.txt
    tools/boundary_models.py: 20 models at the edges (subnormal sides, an underflowing
    product, sides at and above 1e8, an equation side of 0, one infinite side, a target that
    is an equation, the factors 1, -1 and 2^-40, exponents far apart, 53-bit coefficients),
    each kept side against the rational one rounded once.
scans.txt
    tools/scans.sh: the hand-built families on the tip and on the final engine (a fixed column
    in both rows; large fixed values; a target side that is the rounded multiple).
judge/b13_orders.txt
    the 15 models of class B13 in their row and column orders, twelve option sets, final engine
    in both positions and the tip (tools/perm_models.py, judge_batch.py, tsv_table.py).
judge/attack_families.txt
    numeric_defects/models/m2c2/verify/vattack.py, families A, B, D, E2 with the own seed 4711
    (52,787 models) at the default options, with the parallel rows alone and with the row rules
    and row tightening off; and the models that are not exact, again with the doubleton
    equations off.
judge/catalogue_totals.txt
    the totals of judge.py catalogue on the final engine and on the tip, and the comparison
    with the stored table of S0.
judge/catalogue_exact.tsv, catalogue_factor.tsv
    the tables of judge.py catalogue on the final engine (98 models, 1,041 results) in the two
    positions: what the next milestone compares its table with (judge.py compare). Against
    results/numeric/m1c/catalogue/exact.tsv and factor.tsv of the tip: 0 of the 1,021 results
    that both have differ; the 20 results of the two models that the review added are new.
campaign/campaign_18247db58.txt
    tools/campaign_all.sh (campaign_review.sh, campaign_table.py, campaign_tables.sh): gprs_fuzz,
    3,000,000 models per flag set, first seeds 8100000000000 + k * 100000000, twelve flag sets
    of the tool before the step (that tool, factor, exact) and six with --free-singletons
    (factor, exact).
campaign/assert_build_18247db58.txt
    tools/assert_campaign.sh: the assertion build on six flag sets, 1,000,005 models each.
planted/planted_10_seeds_all_sets.txt, planted_baseline_100000.txt
    tools/planted_review.sh + planted_compare.py: campaign.py with --sets all on the seeds 4101
    to 4110 (1,000,000 models, 10,000,000 results), the engine before against the final one,
    result by result; tools/planted_baseline.sh: the 100,000 stored models of the baseline.
free_singletons/only_exact_<set>.txt, only_exact_judged.tsv
    the seeds that fail with exact and not with factor (free 111, with --singletons 112, with
    --switches 98) and their exact judgement at the options of the seed.
free_singletons/remaining_free_exact_classes.txt, remaining_free_exact_judged.tsv
    tools/classify_remaining.py on the 8,989 failures that remain with exact (--free-singletons):
    the family whose switch makes the oracle pass, and 60 judged seeds per class.
wrong_engines.txt
    tools/wrong_engines.sh: sixteen wrong engines of check/make_mutants.py on the final engine
    (the last one against the tests of the review tip).
local_check_18247db58_exact.txt
    tools/local_check.cpp + local_check_all.sh: the structure check on the 240 and the 17 and
    the crush check with the stored points of 13 of the 17 (no HiGHS on this machine).
gates.txt
    the figures of the gates as the review measured them, with the commands.
tools/
    subdrv.cpp, build_subdrv.sh          the review's driver (options by word, hex output)
    exact_sides.py, boundary_models.py   the kept sides against rationals
    scans.sh, scan_fixcore.py, scan_fixlarge.py, scan_nice.py, scan_rounded.py,
    classify_fixlarge.py
    test_values.py                       the constants of the unit tests in rationals (21 of
                                         21 are the doubles that the tests state)
    identity_review.sh, identity_table.py
    campaign_review.sh, campaign_all.sh, campaign_table.py, campaign_tables.sh,
    classify_remaining.py, assert_campaign.sh
    judge_batch.py, perm_models.py, attack_to_tagged.py, tsv_table.py
    planted_review.sh, planted_compare.py, planted_baseline.sh
    wrong_engines.sh, local_check.cpp, local_check_all.sh

THE REVIEW TIP AS AN EXPORT
git archive <the commit of this directory> gpu_presolve | tar -x, then build_host_local.sh
(JOBS=3): 841 tests, 0 failed, 81 pending in the assertion build and in the release build
(pending by milestone: M1 21, M2 33, M3 5, M4 14, M5 4, M6 4). The last test,
numeric_B13_edge_huge_and_tiny_coefficients, came with the wrong engine ss_no_split, which
the 840 tests before it did not catch (last line of wrong_engines.txt).
