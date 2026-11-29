Review of milestone M3 of the numerical repair (the band of the implied-bound test,
options_t::implied_band): what the reviewer ran, on branch review-numeric-m3 from numeric-m3
d9e8f95c2. Everything ran on the Mac (Apple clang, build_host_local.sh), at most 3 processes.
"Base" is commit 2f83cdca4, "tip" is d9e8f95c2 at its defaults (implied_band rounding), "today"
is the tip with --implied-band tolerance-share. Both engines were built from git archive
exports. Seeds are the reviewer's own (gprs_fuzz from 7700000000000, planted seeds 601 to 606,
71, 72); none is a seed of the implementer.

What it gave, in short.
- Today's position is the base in every run (G1), and the new position changes no instance of
  the 240 and the 17 (G2): reproduced.
- The five models of the milestone are closed and the catalogue changes as reported.
- G3 and G4 are not met as written, as the implementer says, and one flag set that was left
  out is worse than the three that were run: gprs_fuzz --skew --columns has 85 new oracle
  failures in 3,000,000 models, 8 of them wrong by an exact judgement (7 "infeasible" for a
  model with a point, 1 lost optimum).
- With M1 merged in (scratch merge of numeric-m1 2413a9851, with_m1/) what M3 adds shrinks to
  verdicts in row units and one lost optimum of class A4: no new point off in 1,200,000
  planted results, 3 of the 5 pending exposure tests turn green.
- New: class B4 is not closed by the band of rounding where the bound times the factors
  behind it is about 1e9 or more. Two models at default options, wrong in the base and in
  both positions (models/, two pending tests).
- One weak spot of the tests: no named test held the slack of the candidate in the comparison
  (wrong engine ib_no_slack). Tests added.

gates/
  identity_240_and_17.txt       G1 and G2, release build (tools/g12.sh, which runs
                                results/numeric/m3/tools/identity_m3.sh on the exports): today
                                against the base 0 of 240 and 0 of 17 instances differ, default
                                options and --primal-only; new against the base the same, 0
                                statuses, 0 hashes, fixed points 234 | 234 (primal-only 233 |
                                233) and 17 | 17, reduced nonzeros 100,393,441 (104,069,199)
                                and 6,360,038 (6,771,708) on both sides, band_refused 0 on
                                every instance.
  identity_240_and_17.assertion_build.txt   the same with the assertion build of the tip: 0
                                differ, no assertion.
             Not stored: tools/run_ident.sh of the library of the base against the library of
             the branch with --set implied_band=1 on 1,800,000 random models (plain,
             --singletons, --columns, --probing; default and primal-only; 15,000 seeds per
             profile from 7703000000000): no line differs.
             Unit tests of the export of d9e8f95c2: 811 tests, 0 failed, 74 pending in both
             builds; of the base 794, 0, 74. The branch of the review (with its engine
             comments changed): identical to the base on the 240 and the 17 in both positions
             and modes; 819 tests, 0 failed, 77 pending (M1 22, M2 34, M4 12, M5 5, M6 4).
  campaign/table.txt            G4. gprs_fuzz of the base and of the tip on the same seeds
                                (tools/run_fuzz_release.sh, fuzz_sets.sh, fuzz_table.py), 200,000
                                seeds per profile = 3,000,000 models per flag set, release
                                build, 16 flag sets: the eight of the gate and eight that the
                                implementer left out (--columns --switches, --singletons
                                --switches, --probing, --columns --probing --switches,
                                --singletons --columns, --skew-singletons --switches, --skew
                                --columns, --probing-wide --switches).
                                Without a skew option (ten sets): oracle failures 0 | 0
                                (--probing-wide 64 | 64, with --switches 35 | 35), structure
                                failures 0 | 0 (24 | 24 and 18 | 18), findings of the singleton
                                columns at least 0.9995 of the base, free singleton columns at
                                least 0.9991 (both --probing-wide --switches).
                                With one: oracle failures --skew 128 | 129, --skew-singletons
                                1,128 | 1,130, --skew-kept 81 | 86, --skew-singletons
                                --switches 1,180 | 1,183, --skew --columns 207 | 292. No
                                failure of the base is gone.
                                With a skew option the singleton columns keep at least 0.9980
                                of their findings (--skew --columns), the free singleton
                                columns 0.9957.
                                Second presolves of a fixed point, tip: 9,744,189 in the 16
                                sets, changed 0.
  campaign/judged_<set>.txt     every failing seed of the skew and wide sets judged exactly for
                                the model that the presolve got, with the base binary and with
                                the tip (tools/judge_all_failures.sh; attack_dump and
                                exact_judge.py of results/stage1c/campaign/
                                s1c_switch_table_attack/tools, attack_dump built against each
                                library). Wrong by that judgement (class=engine), base | tip:
                                --skew 3 | 3, --skew-singletons 39 | 37, --skew-kept 6 | 6,
                                --skew-singletons --switches 33 | 33, --skew --columns 12 | 20,
                                --probing-wide 54 | 54, --probing-wide --switches 31 | 31.
                                The judge counts "infeasible" for a model that is infeasible
                                as doubles and has a point within the tolerance as right
                                (kind infeasible_as_doubles_only): by the contract of the
                                repair that is the verdict class of M5. New of that kind:
                                --skew 1, --skew-kept 4, --skew-singletons --switches 1,
                                --skew --columns 37.
  campaign/new_failures_<set>.txt   the failures that only the tip has, three lines each: the
                                base binary, the tip, the tip at tolerance_share (which is the
                                base on every one).
  campaign/wrong_skew_columns.txt   the wrong results of --skew --columns, base and tip. The 8
                                new ones: huge_equations and huge_parallel 7701400084731 and
                                7701400085171, huge_equations 7701400118484, huge_parallel
                                7701400187572, default 7701400183941 ("infeasible" for a model
                                with a point) and parallel_equations 7701400149608 (optimum
                                -5.33, engine -4: a doubleton alias leaves -2^-35 x0 + 3 x3 +
                                x4 = -2^-54, the band of rounding leaves the singleton column
                                in the row, and bound propagation rounds x0 >= 1.9e-6 up to
                                1; class A4).
  campaign/assertion_build.txt  the assertion build of the engine of the branch on the eight
                                flag sets that the implementer left out, the same seeds,
                                3,000,000 models each (tools/run_fuzz_assert.sh): no assertion
                                fails, and the failing seeds of every set are those of the
                                release build.
  campaign/per_profile.txt      the 13 generator profiles one by one (tools/per_profile.py),
                                400,000 models each, flag sets none, --columns, --singletons,
                                base | tip: 0 | 0 oracle and structure failures in every
                                profile, 0 of 1,765,146 second presolves changed, free
                                singleton columns at least 0.99926 of the base in every
                                profile, band_refused above what is lost.
  wrong_engines.txt             the ten wrong engines of the implementer and two of the review
                                (check/make_mutants.py: ib_no_slack, ib_strict), each as a
                                release library with the 817 tests that the branch had before
                                the two tests of the A4 model were added
                                (results/numeric/m3/tools/run_mutants.sh). Every one fails
                                named tests. ib_no_slack (the candidate compared without its
                                slack) fails columns_band_of_rounding_keeps_the_slack_of_the_
                                candidate, a test of the review, and one pending test that
                                then passes (numeric_strengthened_planted_22_5039): before the
                                review no named test of the band held it. ib_strict fails
                                columns_singleton_needs_implied_bounds_within_rounding and two
                                older tests as well.

catalogue/
  diff_s0_tip.txt               judge.py catalogue of the tip against results/numeric/s0/
                                catalogue/tip.tsv: 9 of 873 results differ, all B4 band_chain,
                                WRONG to tol (8) and to exact (1); the table is the
                                implementer's byte for byte. Today: 0 lines differ. Critics:
                                59 of 462 differ, 52 verdicts, none to WRONG.

planted/     G3 on seeds of the review (tools/run_planted_review.py: tools/numeric/campaign.py
             with the base binary, the tip and the tip at tolerance_share).
  main.*                        seeds 601 to 606, 120,000 models, default options, primal-only
                                and each of the eight families off: 1,200,000 results per
                                engine. Base and today: verdicts and wrong.tsv byte for byte.
                                Base to tip: wrong to right 166 (150 points off, 16 without a
                                reading), right to wrong 80 (53 verdicts, 25 points off up to
                                0.009, 1 without a reading, 1 infeasible reduced model). At
                                the default options 14 models turn right and 5 turn wrong (4
                                verdicts, 1 point 1.2e-6 off). band_refused: 11,740 times in
                                8,953 results (default options 858).
  k2.*                          seed 71, 20,000 models with knob k2 in every model, ten sets:
                                band_refused 11,016 times in 7,601 results; wrong to right
                                155, right to wrong 25 (17 verdicts, 8 points off).
  knobs.*                       seed 72, 20,000 models, each knob at 0.25, default options:
                                band_refused 936 times (364 in the models of k2); 5 to right,
                                3 to wrong (an infeasible reduced model, knob k3 decimal).

models/      Boundary models of the review (make_models.py writes them, every number a hex
             float) and what the judge says of each at the default options in the base, the
             tip and today (judged_default.txt; tools/judge_models.sh).
  chain_2p<e>_u<n>              B4 with the bound of y at 2^e and its lower bound n units in
                                the last place inside what its row gives, pivot 2^-9 in the
                                row of x. n = 3 and 4 are within the band of rounding (eight
                                rounding units are four units in the last place of a power of
                                two), n = 5 is not. x passes its bound by 512 n units of y:
                                within the tolerance up to 2^21 (9.5e-7), WRONG from 2^23 on
                                (2.9e-6; 3.05e-5 at 2^26), in the base, the tip and today.
  chain_alias_u<n>              the same chain with bounds of size 1 and an alias of scale
                                2^23 behind it: 9.5e-7 at one unit, 2.9e-6 and 3.8e-6 at three
                                and four (WRONG in all three engines), refused at five.
  single_2p<e>_u<n>             one column, no chain: within the tolerance (the largest side
                                that the rules read is 1e8, where eight rounding units are
                                9e-8).
  zero_exact, zero_decimal      a bound of 0, where the band is 0: a bound that the row gives
                                exactly is taken; x + 0.1 y + 0.2 z = 0.3 gives x >= -2^-55 as
                                doubles, and the model is no longer reduced at all (base:
                                empty). A reduction left undone, nothing wrong.
  tiny_exact                    bounds of 2^-1000: taken, exact.
  huge_bound_wide, huge_bound_side   bounds of 3e19 far outside what the row gives: taken,
                                exact; a bound of 1e15 that a side of 1e15 gives exactly: the
                                side is not read, the model stays as it is, in all three.
  integer_decimal               an integer column in 0.1 x + 0.2 y + 0.3 z = 0.6 (no point as
                                doubles): the same result within the tolerance in all three.
  A4_skew_columns_7701400149608   the model that the presolve gets for that seed of gprs_fuzz
                                --skew --columns (tools/trace_model.py from the trace of
                                attack_dump), judged in the ten sets (judged_A4_skew_columns.
                                txt): the base and today give the optimum -16/3, the tip gives
                                -4 at the default options (judge.py: within the tolerance; the
                                oracle of the campaign and its exact judge: the optimum is
                                lost) and an infeasible reduced model with the row rules off;
                                the merged engine of with_m1 gives -4 as well.
             Unit tests of these: columns_band_of_rounding_at_a_bound_of_zero,
             columns_band_of_rounding_keeps_the_slack_of_the_candidate (tests/
             test_columns_singleton.cpp), numeric_band_of_rounding_times_the_growth_within_
             the_tolerance, ..._and_an_alias_scale_one_unit, and pending (proposed for M4)
             numeric_band_of_rounding_times_the_growth_at_2p26 and
             ..._times_the_growth_and_an_alias_scale (tests/test_numeric_band.cpp; model
             files tools/numeric/models/tests/B4_band_chain_2p26.txt and
             UB1_band_chain_behind_an_alias.txt); numeric_A4_skew_columns_7701400149608
             (pending, M2) and its sibling _tolerance_share (model file
             tools/numeric/models/tests/A4_skew_columns_7701400149608.txt).

with_m1/     M3 on top of M1: a scratch merge of numeric-m1 (2413a9851) and the tip, file by
             file with git merge-file (tools/merge_m1.sh, resolve_m1.py, build_merge.sh;
             library, gprs_numeric and gprs_fuzz only, no tests, nothing committed). With all
             four switches in today's position the merged engine gives the stored catalogue
             table of S0 (0 of 873 lines differ).
  exposure_models.txt           the five exposure models of the implementer and the two of the
                                review under the judge with the merged engine. Right at their
                                test options: A5_skew_huge_equations_4300500178824 (wrong with
                                the row rules or bound propagation off), A5_skew_open_ends_
                                4300500047988, B2_after_zero_cost_singleton: their pending
                                tests will pass after the merge with M1. Still wrong:
                                strengthened_planted_22_5039 (M4), VS1_planted_11_7124 (M5),
                                and the two models of the review.
  catalogue_diff_m1_to_m1m3.txt the catalogue, M1 alone against M1 and M3: the 9 results of
                                B4.
  planted.turned_m1_to_m1m3.txt seeds 601 to 606, ten sets (tools/run_planted_merge.py), M1
                                alone against M1 and M3: wrong to right 166, right to wrong
                                24: 22 verdicts, 1 without a reading, 1 infeasible reduced
                                model; no point off. At the default options 2 models turn
                                wrong, both verdicts.
  fuzz.txt, fuzz_skew_columns.judged.txt   gprs_fuzz of the merged engine on the seeds of the
                                skew sets (tools/run_fuzz_merge.sh), M1 alone (--pin
                                implied_band_tolerance_share) | M1 and M3: --skew --columns
                                162 | 229, --skew-kept 68 | 73, --skew-singletons 819 | 821,
                                --skew 93 | 93; plain and --columns 0. Wrong by the exact
                                judgement on --skew --columns: 3 | 4, all lost optima; the new
                                one is parallel_equations 7701400149608.

tools/       The scripts of the review. The shell scripts read the scratch directory from
             ATTACK_DIR (exports export_tip, export_base, export_m1 and builds build_tip,
             build_base of tools/export.sh and build_both.sh).
