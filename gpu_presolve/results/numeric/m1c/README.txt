Step M1c of the numerical repair: the side shift of a subtraction of the parallel rows from the
exact quotient (class B13 of the catalogue of numerical defects). The measurements.
Design: design_summaries/gpu_mip_presolve/numeric_defects/design/REPAIR_DESIGN.md, "Additions
from triage", item M1c. Everything here ran on the Mac (Apple clang, build_host_local.sh), at
most 3 processes of this step at a time.
"The base" is the engine before the step (d2e49ffc3, whose engine sources are those of
2f83cdca4). "factor" is the branch with options_t::subtraction_shift factor, today's position;
"exact" is the branch as it is. The gates ran on the release build of an export (git archive)
of commit eb4462f5c of branch numeric-m1c; the commits behind it add tests and these files.

gates/
  identity_240_and_17.txt   G1 and G2. tools/run_engine.py --set all --reps 1 on the 240
                            benchmark dumps (testbed/benchmark240.json) and the 17 local dumps,
                            default options and --primal-only, then tools/compare_runs.py:
                            base, factor, exact (tools/identity_m1c.sh).
                            G1, factor against base: 0 of 240 and 0 of 17 instances differ, in
                            both modes (hash, sizes, status, rounds, every statistic).
                            G2, exact against base: 0 of 240 and 0 of 17 differ, in both modes.
                            No status, no hash and no size changes; reduced nonzeros 100,393,441
                            (240, default), 104,069,199 (240, primal-only), 6,360,038 and
                            6,771,708 (17); fixed points 234 and 233 of 240, 17 of 17.
  shifts_<set>_<mode>.tsv   the instances with a subtraction, per set and mode: subtractions
                            made, those that moved a side, sides that differ between the two
                            positions, largest difference. 240, default: 15,734 subtractions on
                            15 instances (highschool1-aigio 14,688, brazil3 838), 1,442 moved a
                            side, 0 sides differ. 240, primal-only: 15,742 and 1,450, 0 differ.
                            17: 852 subtractions on 2 instances (brazil3, piperout-d27), 27
                            moved a side, 0 differ. No real instance has a subtraction whose
                            side depends on the position.
  fuzz_identity.txt         gprs_fuzz of the branch with --subtraction-shift factor against the
                            tool of the base, byte for byte (tools/identity_fuzz.sh): 300,000
                            seeds per profile (4,500,000 models) for each of the eight flag sets
                            (none, --columns, --singletons, --singletons --switches,
                            --probing --switches, --skew, --skew-singletons, --skew-kept), first
                            seeds 6300000000000 + k * 100000000: 24 of 24 outputs identical,
                            36,000,000 models. A seed without --free-singletons draws the model
                            that it drew, and the rounded factor is the engine before.
  campaign/                 G4. tools/run_campaign.sh, GPRS_FUZZ_LIST=1, 200,001 seeds per
                            profile (3,000,015 models) per flag set, first seeds 6200000000000
                            + k * 100000000 (tools/g4_campaign.sh; one process, the split of
                            the seeds does not enter a result). table.txt is the comparison
                            (tools/g4_compare.py), log.txt the runs, <side>_<set>.txt the totals
                            of each run.
                            The eight flag sets of the gate, exact against base on the same
                            seeds: oracle failures 0 | 0 (none, --columns, --singletons,
                            --singletons --switches, --probing --switches), 96 | 96 (--skew),
                            1,155 | 1,155 (--skew-singletons), 77 | 77 (--skew-kept), on the
                            same seeds: no failure of the exact run that the base does not
                            have. 0 structure failures; 0 second presolves of a fixed point
                            changed (563,130 to 638,442 per set); reduced counts equal. The
                            findings are equal but for row tightening: 743,670 -> 743,666
                            (--columns), 682,501 -> 682,490 (--singletons), 682,027 -> 682,024
                            (--singletons --switches): a side that is exactly 0 needs no
                            rounding. The counter of the step names the cause: 492, 450 and 479
                            subtractions with a side that differs (8 to 23 in the other sets),
                            largest difference 6.06e-10.
                            With --free-singletons (the tool before the step has no such flag;
                            the other side is the branch with today's position pinned), exact
                            against factor, oracle failures:
                              --free-singletons                     72,137 -> 8,638
                              --free-singletons --switches          71,763 -> 8,812
                              --free-singletons --singletons        72,065 -> 8,430
                              --free-singletons --columns           76,967 -> 8,670
                              --free-singletons --skew-singletons  149,864 -> 108,587
                            0 second presolves changed. NOT as the gate asks: 97, 109, 99, 109
                            and 53 failures of the exact run are no failures of the factor run
                            (free_singletons/ below says what they are), and the structure check
                            fails in its part "postsolve" on 80, 276, 57, 48 and 54 results
                            (factor: 80, 262, 57, 48, 54), every one on a model that the oracle
                            cannot decide. Row tightening and bound propagation find less
                            (1,249,211 -> 982,802 and 2,580,567 -> 2,517,674 without another
                            flag): the residues that they rounded away are gone (705,121
                            subtractions with a side that differs, 338,804 of them at zero).
  campaign_assert.txt       the assertion build of the branch, 66,669 seeds per profile
                            (1,000,035 models) without a flag, with --singletons and with
                            --free-singletons in both positions (tools/campaign_assert.sh):
                            every process ends, so no assertion fires; oracle failures 0, 0,
                            and 2,903 (exact) against 24,231 (factor) with --free-singletons.
  planted/                  G3. tools/numeric/campaign.py under the exact judge
                            (tools/g3_planted.sh, tools/g3_compare.py), both positions.
                            baseline: the 100,000 models of results/numeric/s0/planted, default
                            options: factor and exact against the stored verdicts of the engine
                            before: 0 of 100,000 results with another verdict.
                            plain: seeds 3101 to 3110, 1,000,000 models, the default options,
                            primal-only mode and each of the eight families off in turn:
                            10,000,000 results, exact 6,472,395, tol 2,222,710, WRONG 1,304,881
                            in both positions; 0 results with another verdict, so no model that
                            the engine before gets right turns wrong.
                            knobs: seeds 3201 and 3202, 40,000 models with every knob at 0.25,
                            the same ten option sets: 400,000 results, 0 with another verdict.
                            (campaign.py ran through tools/g3_campaign.py, which names one
                            tally that the tool of this branch cannot write; see there.)
  wrong_engines.txt         the five wrong engines of the step and the four older ones of the
                            subtraction whose text moved: each fails 1 to 81 unit tests.

catalogue/                  tools/numeric/judge.py catalogue, both positions, against
                            results/numeric/s0/catalogue (judge.py compare).
  exact.txt, exact.tsv      96 models, 1,021 results: exact 662, tol 209, WRONG 150; at the
                            defaults 57, 23, 16.
  factor.tsv                the same with --subtraction-shift factor: exact 574, tol 254,
                            WRONG 193; at the defaults 49, 28, 19.
  diff_s0_tip_exact.txt, diff_s0_tip_factor.txt
                            the 873 results of the 83 models of S0: 0 differ in either
                            position. The 148 other lines are the 13 models of class B13 that
                            the catalogue run has since this step (tools/numeric/catalogue.py,
                            ADDED), "in one table only".
  diff_factor_exact.txt     the 148 results of B13: 43 go from WRONG to exact and 45 from tol
                            to exact; 57 are exact in both. With exact, 145 are exact and 3
                            are tol, all three with the parallel rows off (the doubleton
                            equations then take the pair: class B10).
  critics_exact.tsv, diff_s0_critics_*.txt
                            the 46 models of the critics, 462 results: 0 differ from S0 in
                            either position.

free_singletons/            gprs_fuzz --free-singletons, 3,000,015 models, first seed
                            6200800000000 (the runs factor_free and exact_free of campaign/).
  summary.txt               tools/free_summary.py. 2,208,378 models with a pair; the oracle
                            cannot decide 736,414 base models (400,002 of them are the two
                            profiles without the flag, 336,412 of 2,600,013 the models with a
                            continuous singleton column) and 112 reduced models.
                            Today's position pinned (--pin subtraction_shift_factor): 72,137
                            oracle failures, 1 in 42 models; 53,271 "infeasible" for a model
                            with a point, 7,291 reduced models infeasible, 7,911 other optima,
                            3,664 feasible points lost. At the default options (the option
                            variants 0 to 2 of a seed): 20,699. The value changes the result
                            of 287,173 models.
                            The new position: 8,638, 1 in 347; at the default options 1,648.
                            63,596 failures are gone, 97 are new.
  remaining.classes.tsv     every one of the 8,638 by what makes it pass
                            (tools/classify_failures.py: the seed again with the rounded
                            factor, with the exact shift, and with one family off):
                              5,910  pass with the doubleton equations off: the alias map
                                     (class B10 at the default options; milestone M2)
                              2,393  pass with the row rules off: a column that a row fixes at
                                     a rounded value, or a fixed term rounded into a side
                                     (new; milestone M4)
                                102  pass with row tightening off
                                 63  pass with the parallel rows off, in either position
                                170  none of these
  remaining_sample.judged.tsv
                            60 seeds of each class under the exact judge at their options
                            (tools/judge_failures.py): 135 WRONG, 159 tol, 6 exact (a feasible
                            point is cut and the optimum stays: the judge does not count it).
  only_exact_fails.judged.tsv
                            the 97 that fail with the exact shift and not with the rounded
                            factor, under the exact judge: tol in all 97 with the exact shift
                            (the optimum is off by 1 to 3, or by 1e-9); with the rounded factor
                            81 are exact and 16 tol. Traced on seed binary 6200800024385 and
                            reduced to tools/numeric/models/tests/N3_fixed_term_then_subtraction
                            .txt: the term of a fixed column was rounded into the side of the
                            target before the subtraction, the subtraction takes the large part
                            of the side away and leaves that rounding (2e-9 next to 1.499), and
                            the rounded factor's own residue has the other sign there.
  structure_seed.txt        one seed of the 80 structure failures (tools/structure_bisect.sh):
                            profile default, seed 6200800031798; not traced.

arithmetic/
  shift_arithmetic_2000000.txt
                            tools/shift_arithmetic.py 2000000: the arithmetic of the step in
                            Python against fractions. The side less a pair is the nearest
                            double of the exact sum on 2,000,000 of 2,000,000 triples. The
                            pair of exact_shift is the quotient on 814,805 of 814,805 quotients
                            that are finite binary numbers (523,979 of them doubles) and on
                            2,000,000 of 2,000,000 more with denominators of 2 to 52 bits;
                            where the quotient does not end the pair is within 2^-104.68 of
                            it. The kept side is the exact side rounded once on 1,899,681 of
                            1,938,109 sides: all but 35,045 of the 250,000 sides that are
                            themselves fl(fl(n / d) * rhs), where the exact side is the
                            rounding of the quotient and needs more of it than a pair holds,
                            and 3,383 of 250,000 of sizes below 2^-900. The rounded factor
                            gives that side on 1,061,202.

tools/                      the scripts that made the files above.
  identity_m1c.sh, shift_table.py     gates/identity_240_and_17.txt, shifts_*.tsv
  identity_fuzz.sh                    gates/fuzz_identity.txt
  g4_campaign.sh, g4_compare.py       gates/campaign
  campaign_assert.sh                  gates/campaign_assert.txt
  g3_planted.sh, g3_campaign.py, g3_compare.py   gates/planted
  run_mutants.sh                      gates/wrong_engines.txt
  free_summary.py, classify_failures.py, judge_failures.py, judge_seed.sh,
  structure_scan.py, structure_bisect.sh          free_singletons/
  shift_arithmetic.py                 arithmetic/
