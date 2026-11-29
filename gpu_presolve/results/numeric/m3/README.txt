Milestone M3 of the numerical repair (the band of the implied-bound test): the measurements.
Design: design_summaries/gpu_mip_presolve/numeric_defects/design/REPAIR_DESIGN.md (F10, section
Milestones). Switch: options_t::implied_band, rounding (default) | tolerance_share (the engine
before; flag --implied-band tolerance-share, --set implied_band=1 of gprs_ident, --pin
implied_band_tolerance_share of gprs_fuzz). Everything here ran on the Mac (Apple clang,
build_host_local.sh), at most 3 processes. "The base" is commit 2f83cdca4, "today" the branch
with the switch at tolerance_share, "new" the branch at its defaults.

What the gates gave, in short. Today's position is the base in every run (G1). On the 240
benchmark dumps and the 17 local dumps the new position changes nothing (G2). On random and
planted models it closes the class of the milestone and leaves reductions undone where the
row gives a bound only within the rounding of its terms. Two gates are not met as written:
with the column left in the model, other rules read its row, and defects of other milestones
that the old band kept from showing appear (G3: 864 of 10,000,000 planted results turn from
right to wrong, 1,114 from wrong to right; G4: 8 new oracle failures in 9,000,045 skewed
models, 2 of them wrong for the model that the presolve got). Each kind is named below with
its model, its test and the milestone that the design gives it.

catalogue/   The exact judge on the 83 models of the catalogue (873 results) and on the 46
             models of the critics (462 results), release build.
  tip.txt, tip.tsv              new: exact 518, tol 214, WRONG 141; at the defaults 44, 24, 15
                                (S0: 517, 206, 150; 44, 23, 16).
  diff_s0_m3.txt                against results/numeric/s0/catalogue/tip.tsv: 9 results differ,
                                all of B4 band_chain: WRONG to tol in 8 sets, WRONG to exact
                                in primal-only mode. None goes to WRONG.
  critics_tip.txt, .tsv         new: exact 132, tol 155, WRONG 175; at the defaults 10, 17, 19
                                (S0: 94, 149, 219; 6, 16, 24).
  critics_diff_s0_m3.txt        59 results differ, 52 in the verdict: WRONG to exact 30, WRONG
                                to tol 14, tol to exact 8, in BCH2, BCH6, UB1, XL1, XL2,
                                XU_band_bound, XU_band_bound_b and one set of S1r. None goes
                                to WRONG. Every model of the band is exact or tol in all ten
                                sets.
  *_tolerance_share.txt         today against the stored tables: no line differs (873, 462).

tests/       gprs_tests numeric_ of the release build (the assertion build prints the same
             lines) and the table of the written tests (unit_tests.py --table): 181 tests of
             the table, 71 pending; check_reasons.py of S0: 0 differences. All tests: 811 in
             both builds, 0 failed, 74 pending (M1 22, M2 33, M4 10, M5 5, M6 4).

gates/
  identity_240_and_17.txt       G1 and G2 on the dumps, release build, default options and
                                --primal-only (tools/identity_m3.sh; tools/run_engine.py
                                --set all --reps 1 --jobs 3, tools/compare_runs.py, sizes.py).
                                Today against the base: 0 of 240 and 0 of 17 instances differ
                                in a compared field, in both modes. New against the base: the
                                same; no status changes, 0 hashes differ, fixed points 234 |
                                234 (primal-only 233 | 233) of 240 and 17 | 17, reduced
                                nonzeros 100,393,441 | 100,393,441 (primal-only 104,069,199)
                                and 6,360,038 (6,771,708); band_refused is 0 on every
                                instance. The report has one new counter (column_counts.
                                band_refused), named as present in one run only.
                                .switch_commit.txt is the same run on the commit that added the
                                switch.
  identity_240_and_17.assertion_build.txt   the assertion build of the branch in both positions
                                and both modes against the same runs of the base (tools/
                                identity_assert.sh): no assertion fails, 0 of 240 and 0 of 17
                                instances differ.
             Not stored: tools/run_ident.sh of the branch with --set implied_band=1 against
             the library of the base on 480,000 random models (plain, --singletons,
             --columns, --probing; default and primal-only; 4,000 seeds per profile from
             4400000000): no line differs.
  tests_in_todays_position.txt  G1 for the unit tests (tools/tests_in_todays_position.sh): the
                                tree with the default of implied_band at the tolerance share
                                and nothing else changed, both builds: 811 tests, 15 fail, 69
                                pending. The 15: the five models of the milestone at the
                                defaults, four tests of the new position at the defaults
                                (columns_implied_band, columns_singleton_needs_implied_bounds_
                                within_rounding, numeric_band_models_fire_the_guard,
                                numeric_band_times_the_growth_of_a_chain),
                                switch_table_values_set_another_value (the pinned value is
                                then the default), and the five pending tests of the defects
                                that the old band hides, which pass there. Every other test
                                is as at the defaults; the commit that added the switch with
                                the tolerance share as its default had the 794 tests of the
                                base, 0 failed, 74 pending.
  campaign_release/             G4. gprs_fuzz of the base and of the branch on the same seeds
                                (tools/campaign_m3.sh: tools/run_campaign.sh, 3 processes,
                                200,001 seeds per profile = 3,000,015 models per flag set,
                                first seed 4300000000000 + k * 1e8), release build.
    table.txt                   per flag set, base | new: oracle failures, structure failures,
                                second presolves of a fixed point and those that changed,
                                findings per family, findings of the singleton-column
                                reductions, band_refused, failures by seed.
                                plain, --columns, --singletons, --probing --switches: 0 | 0
                                oracle failures, 0 structure failures, findings per family at
                                least 0.9998 of the base (singleton columns 0.99997, 0.99989,
                                0.99980, 0.99981; free_singleton_dual at least 0.99936);
                                band_refused 101, 314, 288, 202: more than the findings that
                                the singleton columns lose (4, 37, 39, 23).
                                --skew 110 | 110, --skew-singletons 1,213 | 1,220, --skew-kept
                                96 | 97, --probing-wide 54 | 54 oracle failures (structure
                                failures 0, 0, 0 and 20 | 20). No failure of the base is gone;
                                8 are new.
                                Second presolves of a fixed point, new: 4,882,809, changed 0.
    judged_<set>.txt            every oracle failure of the four sets where the base fails,
                                judged exactly for the model that the presolve got, today and
                                new (tools/judge_failures.sh; attack_dump and exact_judge.py of
                                results/stage1c/campaign/s1c_switch_table_attack/tools built
                                against the branch). Wrong by that judgement, today | new:
                                --skew 7 | 7, --skew-singletons 30 | 32, --skew-kept 7 | 7,
                                --probing-wide 48 | 48.
    judged_lines_that_differ.txt  the 9 seeds whose judgement differs. Of the 8 new oracle
                                failures 5 are the exact answer for the model that the presolve
                                got (today: the same, or an answer within the tolerance that
                                the base model shares), 1 is "infeasible" for a model that has
                                no point as doubles and one within the tolerance (and one more
                                seed moves there that fails in both), and 2 are wrong:
                                huge_equations 4300500178824 and open_ends 4300500047988,
                                "infeasible" for a model with a point. Both: a doubleton alias
                                leaves a row c x + 2^-7 s = -2^-54 with c about 3.6e-12 (class
                                A5 of the catalogue); with the band of the tolerance share the
                                integer column s left as a free singleton column with that
                                row; with the band of rounding it stays (the row gives its
                                bound 0 only within 7e-15), bound propagation reads the row as
                                exact, rounds x >= 1.5e-5 up to 1 and finds a crossing. Tests
                                numeric_A5_skew_huge_equations_4300500178824 and
                                numeric_A5_skew_open_ends_4300500047988 (pending, M2).
    pin_tolerance_share_*.txt   gprs_fuzz --pin implied_band_tolerance_share of the branch on
                                the seeds of the sets plain and --columns: every model with
                                the tolerance share, compared with its result at the defaults.
                                0 oracle failures, 0 structure failures; the result (reduced
                                model, stack or postsolved images) differs on 62 and on 164 of
                                3,000,015 models.
  campaign_assert/              the branch in the assertion build, 66,669 seeds per profile
                                (1,000,035 models per flag set) from the same first seeds: no
                                assertion, the failures are those of the release build on those
                                seeds (same_failures_as_release.txt), 0 structure failures in
                                the seven sets of a campaign, 0 of 1,628,075 second presolves
                                changed.
  wrong_engines.txt             the nine wrong engines of the milestone (check/make_mutants.py,
                                ib_*) and fs_band, each as a release build of the library and
                                the tests (tools/run_mutants.sh): every one fails named tests.
                                ib_share, the wrong engine that the design names (the band
                                with the tolerance share), fails 14: the five models of the
                                milestone, the tests of the band, and the five pending tests of
                                the defects that the old band hid, which then pass.

planted/     G3: the planted-class campaign under the exact judge (tools/numeric/campaign.py),
             release build, both positions with the same binary (tools/run_planted.py).
  seed_<s>.*, totals.tsv        the baseline at the tip of M3: the six seeds of S0 (100,000
                                models, default options, no knob) in the new position. Today's
                                position gives the files of results/numeric/s0/planted byte for
                                byte. New: exact 61,557, tol 24,868, WRONG 13,574 (S0: 61,476,
                                24,950, 13,573); points off 1,621 (1,634); band_refused 760
                                times in 575 results. compare_s0.txt, turned_s0.txt: 23 results
                                change sides: 11 wrong to exact (10 points off, 1 without a
                                reading), 12 right to wrong (11 "infeasible" within the
                                tolerance, 1 without a reading).
  million/                      1,000,000 models without a knob (the six seeds and the seeds
                                301 to 345 with 20,000 each), default options, primal-only and
                                each of the eight families off in turn: 10,000,000 results per
                                position.
    today.totals.tsv, new.totals.tsv   exact 6,468,564 | 6,478,111, tol 2,225,657 | 2,216,360,
                                WRONG 1,305,758 | 1,305,508; points off 158,956 | 158,095;
                                "infeasible" within the tolerance 1,143,651 | 1,144,367 (hard
                                741,736 | 742,336). band_refused: 100,314 times in 75,252
                                results (default options 7,364; 0 with the singleton columns
                                off).
    turned.txt                  every result whose verdict changes (tools/turned.py). Wrong to
                                right 1,114 (975 points off, 138 without a reading, 1 verdict);
                                tol to exact 8,797. Right to wrong 864: 646 "infeasible"
                                within the tolerance (540 hard, 106 soft), 192 points off (160
                                up to 1e-4, 32 above), 26 without a reading. At the default
                                options 73 of 1,000,000 models turn wrong (62 verdicts, 8
                                points off, 3 without a reading) and 83 turn right; 69 of the
                                73 are wrong with the singleton columns switched off as well,
                                in both positions.
    points_that_need_the_singleton_columns.txt   models with a point off at the default
                                options and none with the singleton columns off
                                (tools/family_points.py): 127 today, 56 new. 52 are the same
                                models with the same violations in both positions, 75 are
                                closed, 4 are new; all 56 have no point off with the row rules
                                off.
  knob_k2/                      seed 51, 20,000 models with knob k2 in every model, the ten
                                sets: band_refused fires 11,415 times in 7,535 of 200,000
                                results (default options 1,134). Points off 5,589 | 5,403;
                                wrong to right 188, right to wrong 3 (2 verdicts, 1 point off:
                                model 1081, test numeric_B2_after_zero_cost_singleton).
  knobs/                        seed 41, 20,000 models, each knob at 0.25, default options
                                (results/numeric/s0/planted_knobs; today gives its files byte
                                for byte): band_refused 913 times, 311 in the models of k2.
                                Wrong to right 9, right to wrong 3 (an infeasible reduced
                                model, models of k3 and k8).
  hand_m1/                      what the new points off are. The seeds 301 to 310 (200,000
                                models, ten sets) through a driver with the hand repair of the
                                integer singleton row of the review of S0 (tools/
                                hand_m1_driver.sh: the slack min(feas, feas / |a|), a stand-in
                                for singleton_rounding of M1), in both positions. The engine as
                                it is: 179 results turn wrong on these seeds, 52 of them points
                                off. With the hand repair in both positions: 127 turn wrong, 0
                                of them a point off (125 verdicts, 2 without a reading).

The kinds of result that the new position turns wrong, each with a model and a test (tests/
test_numeric_catalogue.cpp, model files tools/numeric/models/tests/). In each the engine with
the tolerance share is right only because a free singleton column leaves with its row before
another rule reads the row. With the singleton columns switched off the engine is wrong on
the verdict model, on the strengthened row and on the A2 models in either position; the B2
model needs the zero-cost singleton column that takes the place of the free one; the A5 seeds
were not run with the family off.
  verdict     "infeasible" in row units for a model within the tolerance (M5, not built).
              VS1_planted_11_7124: numeric_VS1_planted_11_7124 (pending M5).
  B2          a zero-cost singleton column leaves, its row becomes a singleton row of an
              integer column, and the bound is rounded with the tolerance in column units.
              B2_after_zero_cost_singleton: numeric_B2_after_zero_cost_singleton (pending M1;
              green with the hand repair of the singleton row, hand_repair.py m1_singleton).
  strengthened row   a strengthened row a unit in the last place inward, read exactly by the
              judge. strengthened_planted_22_5039: numeric_strengthened_planted_22_5039
              (pending M4).
  A5          a row that a substitution left with a residue, read exactly by bound
              propagation (gprs_fuzz --skew-singletons; the two seeds above; pending M2).
  A2          a reduced row with the residue of a substitution, infeasible as the doubles it
              is made of: 3 of the 20,000 models of planted/knobs, all with knob k3 and
              decimal coefficients (seed 41, models 5884, 6199, 17142). M2; no test of its
              own, the class has numeric_A2_decimal_c_one_batch.

tools/       The scripts that the runs of this directory were made with.
  identity_m3.sh, sizes.py, identity_assert.sh   gates/identity_240_and_17*.txt
  campaign_m3.sh, campaign_table.py, same_failures.py   gates/campaign_release, campaign_assert
  judge_failures.sh, judge_tally.py, triage_new_failures.sh   the exact judgement of the
                                oracle failures of a flag set
  run_mutants.sh, mutant_table.py   gates/wrong_engines.txt
  tests_in_todays_position.sh   gates/tests_in_todays_position.txt
  run_planted.py, run_seeds.py, turned.py, family_points.py   planted/
  hand_m1_driver.sh             planted/hand_m1
  restore_comments.py           puts back the comment lines that were added by hand to tests
                                of tests/test_numeric_catalogue.cpp, which unit_tests.py
                                --write does not know (run it after --write and clang-format)
