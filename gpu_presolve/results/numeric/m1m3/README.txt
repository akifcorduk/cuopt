The merge of milestones M1 and M3 of the numerical repair: the measurements on the merged tree.
Design: design_summaries/gpu_mip_presolve/numeric_defects/design/REPAIR_DESIGN.md (gates G1 to
G4 of its section 8). Branch numeric-m1m3 on the base 2f83cdca4: review-numeric-m1 (d26ff81d4)
merged first, then review-numeric-m3 (d0059828b). Everything here ran on the Mac (Apple clang,
build_host_local.sh), release build unless a line says otherwise, at most 3 processes.
"The base" is the engine of 2f83cdca4 built from an export (git archive), "M1" and "M3" the
engines of the two reviewed commits built from exports, "merged" or "new" the engine of this
tree. "Today's position" is the merged engine with
  --singleton-rounding column --column-crossing column-tolerance --rest-error with-own-term
  --implied-band tolerance-share
and, where a line says so, --offset-low dropped (milestone S0) as well. Where an engine of one
branch alone is not built from its export, it is the merged engine with the switches of the
other branch in today's position, and the line says so.

What the gates gave, in short.
- G1 holds: today's position, with and without offset_low dropped, is the base on the 240 and
  the 17 dumps in both modes and both builds, on 5,280,000 random models, on the catalogue
  (873 and 462 results) and on the stored planted baselines.
- G2 holds: the merged engine as it is changes no instance of the 257.
- The catalogue gate holds as far as M1 held it: two results go from exact to WRONG (A6
  lost_head and lost_head_b with the row rules off, as in M1 alone; pending for M6).
- G3 and G4 are not met as written, as on each branch alone: results that the base gets right
  turn wrong. Every one of them is wrong on one of the two branches alone as well; no result
  was found that only both changes together get wrong (planted models, random models, the
  catalogue, the boundary models of both reviews).
- With both changes the exposure of M3 shrinks (M1 closes part of what the band of rounding
  uncovers) and one kind of wrong result changes its form: where M3 alone reports
  "infeasible" on a residue row of class A5, the merged engine goes on and can return a
  reduced model whose optimum is lost (one seed in 27,000,135 random models; a pending test).

The merge.
  Conflicts, all "both appended": options_t and choices_in_range (include/gprs/presolve.hpp),
  the includes of src/implied.hpp, six places of tools/option_flags.hpp, tools/gprs_ident.cpp,
  tools/gprs_fuzz.cpp, tools/gprs_numeric.cpp (line NS of M1 and line GC of M3: both are
  printed), tools/switch_values.hpp (pinned_only_values: the three of M1, the one of M3, then
  offset_low_dropped of S0), check/make_mutants.py (205 wrong engines, all find their text),
  the table of pending tests of tools/numeric/unit_tests.py, tools/numeric/README.md.
  In meaning: tools/numeric/judge.py reads both counter lines; tools/numeric/campaign.py holds
  the six counters of M1 and the guard of M3 in one form ("guards": per counter the results
  with one and the sum; "guards_by_set"; per knob the results with a counter). The totals
  that the campaign of M3 wrote are still read by campaign.py total.
  No engine source conflicts in meaning: the engine files that both branches touch
  (src/implied.hpp, src/rules_singleton_cols.cpp, src/presolve.cpp, include/gprs/rules.hpp)
  merged as text, and the gates below are the check.

tests/       The unit tests of the merged tree.
  model_tests.tsv             unit_tests.py --table on the merged engine: 189 tests of the
                              table, 53 pending.
  numeric_tests.txt           gprs_tests numeric_ of the release build.
  All tests: 838 in both builds, 0 failed, 58 pending (M2 34, M4 12, M5 5, M6 6, M1b 1). M1
  alone: 808 and 55; M3 alone: 819 and 77 (read from the two reviews).
  The export check: build_host_local.sh on an export of the commit (git archive), both builds:
  838 tests, 0 failed, 58 pending. With the tools and the release build of that export:
  unit_tests.py gives the stored table of tests, judge.py catalogue gives catalogue/m1m3.tsv
  byte for byte, judge_selftest.py passes (26 planted results), all 205 wrong engines find
  their text, and gprs_fuzz gives the files of the --skew-singletons run of gates/fuzz byte for
  byte.
  No test that passes on a branch fails on the merged tree. Three tests that M3 wrote as
  pending pass on the merged engine and are enabled: numeric_A5_skew_huge_equations_
  4300500178824 and numeric_A5_skew_open_ends_4300500047988 (written for M2; they pass through
  column_crossing = row_judges) and numeric_B2_after_zero_cost_singleton (written for M1;
  singleton_rounding = row). Three pending tests are new (all M2, class A5):
  numeric_A5_skew_huge_equations_4300500178824_off_row_rules and _off_propagation (the model
  of the first enabled test is wrong on the merged engine in these two option sets, where
  the base and M1 alone are right and M3 alone is wrong), and
  numeric_A5_skew_huge_parallel_9200500011310 (the lost optimum of gate G4, below).
  One more test: switch_table_positions_before_the_repair_are_pinned_only (the five positions
  that are the engine before the repair are values of --pin only).
  The written test files are those of unit_tests.py --write on the merged engine; against
  the text of the merge only the three enabled tests changed their "Today" lines.

gates/
  identity_240_and_17.txt     G1 and G2 on the dumps (tools/identity_m1m3.sh). The 240
                              benchmark dumps and the 17 local dumps, default options and
                              --primal-only. Today's position against the base, today's
                              position with --offset-low dropped against the base without
                              the offset pair and against the base with --offset-low dropped
                              with it, and the merged engine as it is against the base: 0 of
                              240 and 0 of 17 instances differ in a compared field (status,
                              sizes, hash, offset pair, rounds, rebuilds, fixed point,
                              findings, calls, work, records, removals), in all 16
                              comparisons. Fixed points 234 of 240 (233 primal-only) and 17 of
                              17 in every run; reduced nonzeros of the 240: 100,393,441
                              (104,069,199 primal-only), of the 17: 6,360,038 (6,771,708). The
                              six counters of M1 and band_refused are 0 on all 257 instances
                              in both modes: on these instances the four switches change
                              nothing.
  identity_240_and_17.assertion_build.txt   the same with the merged engine in the assertion
                              build: no assertion fails, 0 of 240 and 0 of 17 differ in all
                              16 comparisons.
  identity_random.txt         G1 on random models (tools/ident_random.sh: tools/run_ident.sh,
                              the library of the base against the library of the merged
                              engine with all five switches of the repair set back, 15
                              profiles plain and with --singletons, --columns, --probing,
                              default and primal-only): 480,000 models from seed 9300000000
                              and 4,800,000 from 9310000000, 0 lines differ. Control: with the
                              merged engine as it is the lines differ.
  tests_in_todays_position.txt   G1 for the unit tests (tools/tests_in_todays_position.sh,
                              tests_today_table.py): the tree with the defaults of the four
                              new switches at today's positions and nothing else changed,
                              both builds: 838 tests, 727 pass, 61 fail, 50 pending. Of the
                              689 tests of the base whose text the milestones left as it is,
                              688 pass and one fails: switch_table_values_set_another_value,
                              for which the pinned positions are then the defaults. The 46
                              tests that are pending in the base and in the tree with the
                              same text stay pending. The other 60 that fail: the 28 pending
                              tests of the base that the milestones enabled (their defects
                              are back), 10 tests of the base whose text M1 changed (the C1
                              seeds at the default options, which now ask for the optimum),
                              14 new tests of the new positions, and 8 new pending tests that
                              pass there (what the new positions uncover).
  fuzz/table.txt              G4 (tools/fuzz_m1m3.sh, fuzz_table.py): gprs_fuzz of the base,
                              of M1, of M3 and of the merged engine on the same seeds, nine
                              flag sets of 3,000,015 models, first seed 9200000000000.
                              Oracle failures base | M1 | M3 | merged:
                                plain, --columns, --singletons, --probing --switches: 0 in
                                all four engines
                                --skew              115 |  92 |  127 | 101
                                --skew-singletons 1,181 | 806 | 1,186 | 810
                                --skew-kept          77 |  54 |   78 |  55
                                --probing-wide       50 |   4 |   50 |   4
                                --skew --columns    201 | 154 |  314 | 236
                              Seeds that fail in the merged engine and not in the base: 9, 4,
                              1, 0 and 83 in the five sets with failures. Every one of them
                              fails in M3 alone; none fails in M1 alone; no seed fails in the
                              merged engine and in none of the three others. Of the seeds
                              that M3 alone adds to the base (12, 5, 1, 0, 114) M1 takes 3, 1,
                              0, 0 and 31 away. Structure failures of the merged engine: 0 in
                              all nine sets (the base has 21 under --probing-wide); second
                              presolves of a fixed point: 5,527,253, changed 0. Findings per
                              family: at least 99.6% of the base's in every set (the lowest:
                              simple probing 0.9960 under --skew --columns, 1,005 -> 1,001).
                              The counts of the two changes add up: what both do to the
                              findings of a family together differs from the sum of what
                              each does alone by at most 8, except under --skew --columns
                              (row rules +67, propagation +120).
  fuzz/judged.txt             the failing seeds of the skew and wide sets judged exactly for
                              the model that the presolve got, in four positions
                              (tools/judge_failures_m1m3.sh, judge_table.py; the positions m1
                              and m3 are the merged engine with the other branch set back, and
                              their oracle failures are those of the two export builds, set
                              by set). Wrong by the exact judgement, base | M1 | M3 | merged:
                                --skew               2 | 0 |  4 | 0
                                --skew-singletons   34 | 5 | 35 | 6
                                --skew-kept         11 | 3 | 11 | 3
                                --skew --columns     8 | 0 | 17 | 0
                                --probing-wide      46 | 0 | 46 | 0
                              Wrong in the merged engine and right in the base: 1 seed
                              (--skew-singletons, huge_parallel 9200500011310: a lost
                              optimum; M3 alone reports "infeasible" there, M1 alone is
                              right). "Infeasible" for a model that has no point as doubles
                              and one within the tolerance (the verdict class of M5), in the
                              merged engine and not in the base: 2 (--skew) and 13 (--skew
                              --columns), all in M3 alone as well; the base has 842 such
                              results on these seeds and the merged engine 95.
  fuzz/assertion_build.txt    the merged engine in the assertion build on the first four flag
                              sets, 1,000,035 models each: 0 oracle failures, 0 structure
                              failures, 0 of 817,389 second presolves changed, no assertion.
  fuzz/log.txt                the runs with their first seeds and flags.
  wrong_engines.txt           the wrong engines of both milestones on the merged tree
                              (tools/mutants_m1m3.sh, mutant_compare.py): 29 of M1 (the
                              sixteen of the milestone, the five older ones whose anchors it
                              moved, the eight of its review) and 12 of M3 (nine, fs_band,
                              the two of its review), each as a release library with the
                              tests of the tree. All 41 fail a named test (838 tests; a
                              pending test that passes counts). No engine of M1 loses a test
                              that caught it on its branch. The engines of the band lose the
                              three tests that are enabled now (on the branch they were
                              pending tests that a wrong band made pass) and are caught by
                              the others and by the pending tests of the residue row, which
                              pass with a wrong band. ib_share, the engine that the design
                              names for M3, fails 18 tests; the four that it names for M1
                              fail 5, 4, 30 and 30. All 205 wrong engines of
                              check/make_mutants.py find their text in the merged sources;
                              the other 164 were not built.

catalogue/   The catalogue under the exact judge (tools/catalogue_m1m3.sh, catalogue_four.py;
             83 models, 873 results; the models of the critics, 46 models, 462 results).
  m1m3.txt, m1m3.tsv          the merged engine: exact 629, tol 136, WRONG 108; at the
                              defaults 58, 14, 11. The base (results/numeric/s0/catalogue/
                              tip.tsv): 517, 206, 150; 44, 23, 16. M1 alone 628, 128, 117; M3
                              alone 518, 214, 141.
  diff_s0_m1m3.txt            every result that changes against S0 (judge.py compare): 147
                              lines, 124 verdicts: 78 tol -> exact, 36 WRONG -> exact, 8
                              WRONG -> tol, 2 exact -> WRONG. The two: A6 lost_head and
                              lost_head_b with the row rules off, as in M1 alone (a residue
                              row without an entry, class B10; pending tests of M6).
  critics_m1m3.*, critics_diff_s0_m1m3.txt   the models of the critics: exact 144, tol 173,
                              WRONG 145 (the base 94, 149, 219); 82 verdicts change, none to
                              WRONG.
  summary.txt                 all runs. Today's position gives the tables of S0 line by line
                              (0 of 873, 0 of 462). The merged engine with implied_band set
                              back gives the stored tables of M1, and with the three switches
                              of M1 set back the stored tables of M3 (0 lines differ in each).
                              The four tables side by side: M1 alone moves 138 results of the
                              catalogue and M3 alone 9, no result is moved by both, and the
                              merged table has on every result the line of the branch that
                              moves it: no interaction (critics: 39, 59, none by both, none).

planted/     Gate G3: the planted-class campaign under the exact judge
             (tools/planted_m1m3.py, planted_summary.sh, turned_triage.py; the comparisons by
             results/numeric/m1/tools/planted_compare.py, planted_points.py and
             results/numeric/m3/tools/turned.py). Engines: the base and the merged engine;
             M1 and M3 from their exports on the first 300,000 models.
  main_*                      1,000,000 models without a knob (the six seeds of the baseline of
                              S0 and the seeds 301 to 345, the seeds of results/numeric/m3/
                              planted/million), at the default options, in primal-only mode
                              and with each of the eight families off: 10,000,000 results per
                              engine.
                              The base | the merged engine over the ten sets: exact 6,468,564
                              | 6,673,969, tol 2,225,657 | 2,487,451, WRONG 1,305,758 |
                              838,559; results with a point off 158,956 | 8,002; "infeasible"
                              for a model with every row within 1e-6 (verdict_hard) 741,736 |
                              426,880. (The totals of the base are those that M3 stored for
                              its position "today" on these seeds.)
                              At the default options: WRONG 133,234 | 87,340, models with a
                              point off 16,595 | 569, verdict_hard 73,389 | 43,120.
    main_new_against_base.txt, main_new_turned_from_base.txt
                              Right in the base and wrong in the merged engine: 398 results of
                              10,000,000 (41 at the default options, 3 with the singleton
                              columns off, 32 to 68 in the other sets); wrong in the base and
                              right now: 467,597.
    triage_main.txt           Every one of the 398 judged again (tools/turned_triage.py) by
                              the merged engine with implied_band set back (M1 alone) and
                              with the three switches of M1 set back (M3 alone): 47 are wrong
                              in M1 alone and right in M3 alone, 351 are wrong in M3 alone and
                              right in M1 alone, none is wrong in both, none is right in both
                              (only both changes together). The 47 of M1: 38 verdicts (24 for
                              a model with every row within 1e-6, 14 soft), 8 points off
                              where the base's "infeasible" did not come from the row that
                              the point misses (hidden), 1 point off that the base's verdict
                              covered (lost; bound propagation off). The 351 of M3: 321
                              verdicts (217 hard, 104 soft), 26 results without a reading, 4
                              points off. M3 alone on these seeds: 864 (results/numeric/m3,
                              read).
    main_new_points.txt       The 569 models with a point off at the default options, by the
                              families without which the point is not off: every one is
                              still off with the singleton columns switched off; 204 need
                              the doubleton rule alone, 192 the row rules and the doubleton
                              rule. 7 of the 569 are not off in the base (it reports a wrong
                              "infeasible" there); 16,033 of the base's 16,595 are gone.
    main_m1_*, main_m3_*, main_new_against_m1.txt, main_new_against_m3.txt
                              The four engines on the first 300,000 models (3,000,000
                              results). Right in the first and wrong in the second: base ->
                              M1 22, base -> M3 303, M1 -> merged 135, M3 -> merged 22. Wrong
                              to right: 140,286, 362, 358, 140,450. At the default options,
                              base | M1 | M3 | merged: WRONG 40,262 | 26,477 | 40,264 | 26,467;
                              models with a point off 4,967 | 175 | 4,945 | 151; verdict_hard
                              22,231 | 13,099 | 22,251 | 13,109.
    Counters of the merged engine over the 10,000,000 results: row_unit_bounds 194,417,
    rows_kept 7,691, crossings_row 1,213,811, crossings_propagation 254,206,
    crossings_explicit 154,293, band_refused 100,351 (75,299 results; M3 alone 100,314 in
    75,252, read), rest_sums 0 (these models have no bound that a rest sum needs).
  s0_*                        The six seeds of the stored baseline at the default options
                              (100,000 models). The base driver under the tools of this tree,
                              and the merged engine in today's position (all seven counters
                              0), give the files of results/numeric/s0/planted byte for byte.
                              The merged engine: WRONG 13,573 -> 8,893; right in the base and
                              wrong now 7 (1 of M1: seed 23 #14097; 6 of M3; triage_s0.txt).
  knobs41_*                   Seed 41, each knob at 0.25, default options, 20,000 models
                              (results/numeric/s0/planted_knobs; the base driver and today's
                              position give its files byte for byte). WRONG 5,033 -> 4,016,
                              models with a point
                              off 685 -> 262; right in the base and wrong now 12: the 9 of M1
                              alone and the 3 of M3 alone (triage_knobs41.txt).
  knobs_*                     Seeds 2001 and 2002, each knob at 0.25, the ten sets, 40,000
                              models (the seeds of results/numeric/m1/planted/knobs_40000).
                              At the default options WRONG 9,975 -> 7,972, models with a point
                              off 1,327 -> 541. Right in the base and wrong now: 211 results
                              (25 at the default options): 155 of M1 (143 points off, all
                              hidden; 12 verdicts), the number of M1 alone on these seeds,
                              and 56 of M3 (50 infeasible reduced models, 5 verdicts, 1 point
                              off); none only together (triage_knobs.txt).
                              Counters: rest_sums 35,234 in 32,431 results, every one in a
                              model with knob k8; row_unit_bounds 14,082, rows_kept 356,
                              crossings_row 61,529, crossings_propagation 10,630,
                              crossings_explicit 6,765, band_refused 21,440. Knob k1 fires the
                              five counters of singleton_rounding and column_crossing, k8
                              rest_sums, k2 band_refused.
  k2_*                        Seed 51, knob k2 in every model, the ten sets, 20,000 models:
                              no result is right in the base and wrong now (M3 alone: 3,
                              read); band_refused 11,648 times in 7,717 results.
  What the gate asks and what was measured:
    - at least 1,000,000 models at the default options and with every family off in turn:
      1,000,000 without a knob and 60,000 with knobs in the ten sets, 20,000 at the defaults.
    - no model that the base gets right turns wrong: not met. 41 of 1,000,000 at the default
      options, 398 of 10,000,000 results; with the knobs 25 of 40,000 and 12 of 20,000 at
      the default options. Each is the result of one branch alone.
    - no point off by more than the tolerance from a family the milestone touches: at the
      default options 16,595 -> 569 models; none of the 569 needs the singleton columns (M3);
      what the row rules and bound propagation still take part in is as M1 reports it (the
      rounding of bound propagation in column units, the alias transfer).
    - every guard counter fired at least 100 times: yes for six of the seven without a knob;
      rest_sums 0 without a knob and 35,234 with knob k8.
    - the knobs fire the guards: k1, k8 and k2, as above.

boundary/summary.txt          The boundary models that the two reviews stored
                              (tools/boundary_m1m3.sh), ten option sets, the base and the
                              merged engine in three positions. The 1,033 models of the
                              review of M1: the merged engine has on every result the line
                              of M1 alone (WRONG: S 198, H 70, N 22, C 687, T 0, the stored
                              numbers of the tip of M1); M3 moves none; no result is right in
                              the base and wrong now. The 6 models of results/numeric/m1/
                              review/models: the line of M1 alone. The 35 models of the
                              review of M3: the line of M3 alone on every result; M1 moves
                              none; one result goes from exact to WRONG (the A4 model with
                              the row rules off, as in M3 alone). The 13 hand
                              models of the tests (tools/numeric/models/tests): 16 results go
                              from right to WRONG against the base, all of them wrong in M3
                              alone; on 17 results the merged engine differs from M3 alone,
                              where M1 turns a wrong result of M3 right or into another wrong
                              one.

Interactions: what holds for both changes together and for neither alone, or the other way.
  - No result was found that is wrong only with both changes: 0 of 398 planted results (and 0
    of 211, 12 and 7 in the knob and baseline runs), 0 seeds of 27,000,135 random models, 0
    lines of the catalogue, of the critics' models and of the boundary models.
  - M1 closes part of what M3 uncovers. Planted, 3,000,000 results: M3 turns 303 results of
    the base wrong, on top of M1 135. Random models with skewed rows: of the 132 seeds that
    M3 adds to the oracle failures of the base, 35 pass on the merged engine; wrong by the
    exact judgement and new against the base: M3 alone 12, the merged engine 1.
  - One wrong result changes its kind. Seed 9200500011310 (--skew-singletons): M3 alone
    reports "infeasible"; on the merged engine column_crossing = row_judges turns the bound
    that bound propagation rounds up on the residue row into a written bound, and the reduced
    model has the optimum -605 for -608. A wrong verdict that every solver sees became a lost
    optimum that none sees. Model tools/numeric/models/tests/
    A5_skew_huge_parallel_9200500011310.txt, test numeric_A5_skew_huge_parallel_9200500011310
    (pending, M2). The model of the review of M3 (numeric_A4_skew_columns_7701400149608) is
    the same kind and is still pending on the merged engine.
  - Three pending tests of M3 pass only with M1 (enabled, above); two option sets of one of
    their models are wrong only with M3 (pending, above).
  - Counts move by a few units: band_refused 100,314 -> 100,351 on the planted million,
    11,415 -> 11,648 with knob k2; the counters of M1 on the knob seeds by 0 to 20 (rows that
    a singleton column no longer takes away reach the row rules).
  - The wrong engines: see gates/wrong_engines.txt for the tests that catch an engine on the
    merged tree and not on its branch.

Not run: gate G5 (time on the node); anything on a node, with GCC or with CMake; the campaign
  on the huge profiles without the oracle's allowance; the wrong engines through gprs_fuzz or
  the planted campaign (each is held by named unit tests); the 164 wrong engines of the file
  that belong to neither milestone; the two branches alone on the knob seeds (their own
  stored tables are read); the flag sets of the two reviews beyond the nine of gates/fuzz;
  the seeds of the reviews through gprs_fuzz (the model of the review of M3 is a unit test).
  The limit of three processes: the campaigns ran with three; short single processes (a table
  script, the judge on one model, the commit hooks) ran beside them at times.

tools/       The scripts that wrote the files above. Each has its usage in its head.
  build_release.sh                       the release tools of an export (base, M1, M3)
  identity_m1m3.sh, ident_random.sh      gates/identity_*
  tests_in_todays_position.sh, tests_today_table.py   gates/tests_in_todays_position.txt
  fuzz_m1m3.sh, fuzz_table.py, judge_failures_m1m3.sh, judge_table.py, write_fuzz.sh
                                         gates/fuzz
  mutants_m1m3.sh, mutant_compare.py     gates/wrong_engines.txt
  catalogue_m1m3.sh, catalogue_four.py   catalogue/
  planted_m1m3.py, planted_summary.sh, turned_triage.py, triage_join.py   planted/
  boundary_m1m3.sh                       boundary/
  write_gates.sh                         the tables that are the log of a run with a head
