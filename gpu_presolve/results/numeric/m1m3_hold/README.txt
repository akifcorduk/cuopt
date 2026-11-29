The default hold of implied_band on the merged tree of M1 and M3: the measurements.
Design: design_summaries/gpu_mip_presolve/numeric_defects/design/REPAIR_DESIGN.md (gates G1 to
G4 of its section 8). Branch numeric-m1m3-hold on numeric-m1m3 (15ae1c320: the reviewed M1 and
M3 merged on the base 2f83cdca4; its measurements are in results/numeric/m1m3). Everything here
ran on the Mac (Apple clang, the flags of build_host_local.sh), release build unless a line
says otherwise, at most 3 processes of these runs at a time.

The decision (the owner's delegate, 2026-11-29). The design moves the default of a new switch
to its new position once the milestone passes its gates. The defaults of M1 move
(singleton_rounding, column_crossing, rest_error; the clause of G3 that M1 misses is accepted).
The default of M3 does not move yet: with implied_band = rounding the engine has results that
are wrong by the exact judgement and that the base gets right, lost optima at the default
options among them, which are defects of M2 (the alias batch) and M5 (verdicts) that the old
band hid. So the default of implied_band is tolerance_share, today's position, until M2 is
merged and the gates G3 and G4 of the band are rerun; rounding stays reachable by a flag and
as a pinned value. Nothing else of the merge changes.

Names. "The base" is the engine of 2f83cdca4, "the merged engine" that of 15ae1c320, each
built from an export (git archive). "The tree" or "new" is this tree. "Today's position" is
the tree with
  --singleton-rounding column --column-crossing column-tolerance --rest-error with-own-term
and, where a line says so, --offset-low dropped (milestone S0) as well; the band needs no
flag there, its default is today's position. "The pin" is the tree with the band of rounding:
--implied-band rounding for the tools of tools/option_flags.hpp, --pin implied_band_rounding
for gprs_fuzz, --set implied_band=0 for gprs_ident.
A number of another README or of a stored table that was not measured again here is marked
"read".
The builds. The default and the tests are commit 3d926745b, the wrong engines feb2d55d5. The
gates ran on an assertion build and a release build of the tree at feb2d55d5; the commits
after it change files under results/numeric/m1m3_hold only (the tables, this file, and tools
of the tables). The export check, below, ran on the commit of the gates.

What the gates gave, in short.
- Unit tests: 846 in both builds, 0 failed, 63 pending (M2 34, M3 5, M4 12, M5 5, M6 6,
  M1b 1). No test of the merged tree is deleted; one is renamed.
- G1 holds: today's position, with and without offset_low dropped, is the base on the 240 and
  the 17 dumps in both modes and both builds, on 5,280,000 random models, on the catalogue
  (873 and 462 results) and on the stored planted baselines.
- G2 holds: the tree as it is changes no instance of the 257.
- The catalogue under the judge is the table of M1 alone, byte for byte (the catalogue and the
  critics' models). Two results go from exact to WRONG against the base, as in M1 alone.
- G4 holds for the tree: in 27,000,135 random models no seed fails the oracle on the tree and
  not in the base, no structure failure, no second presolve that changes.
- G3 is not met as written, as far as M1 alone misses it and no further, which the decision
  accepts: 47 of 10,000,000 planted results are right in the base and wrong on the tree (3 of
  1,000,000 models at the default options), and 155 of 400,000 with the knobs. They are the 47
  and the 155 that the merge ascribes to M1, result by result. No result that the band of
  rounding turned wrong is wrong on the tree.
- The hold is only a default: with the band of rounding the tree gives what the merged engine
  gives on the catalogue (byte for byte), on the 257 dumps, on 5,280,000 random models of
  gprs_ident and on 6,000,030 models of gprs_fuzz (byte for byte).
- What the hold costs: the five models of M3 are wrong again at the default options (five
  pending tests for M3), and 9 results of the catalogue and 44 of the critics' models that
  the merged engine has exact or tol are WRONG on the tree as it is: what the band of
  rounding repairs (catalogue/summary.txt lists them).

What changed against 15ae1c320.
  include/gprs/presolve.hpp   the default of options_t::implied_band is tolerance_share. The
                              order of the enum, the flags and the numbers of --set are as
                              they were. No file of src/ changes (comments of
                              include/gprs/rules.hpp and presolve.hpp name the default).
  tools/switch_values.hpp     pinned_only_values: implied_band_rounding stands where
                              implied_band_tolerance_share stood, between
                              rest_error_with_own_term and offset_low_dropped (a test holds
                              the two neighbours); no index of another value moves, and the
                              table of 23 drawn values is as it was: --switches never draws
                              the band. The old name is no value any more.
  tools/option_flags.hpp, gprs_fuzz.cpp, gprs_ident.cpp, run_campaign.sh, numeric/README.md,
  numeric/unit_tests.py       texts that name the default or the pin; unit_tests.py writes
                              the band into a test whose options name it, also where the
                              position is the default (pinned_band). node_campaign.sh names
                              neither and is not changed.
  check/make_mutants.py       two wrong trees of the hold, in files outside src/.
  tests/                      below.

Stored files that name the old pinned value implied_band_tolerance_share. They are results
and the scripts that wrote them, they belong to the trees of their commits and are not
rewritten: results/numeric/m3 (README.txt, gates/campaign_release/pin_tolerance_share_plain.txt
and _columns.txt, judged_lines_that_differ.txt, tools/judge_failures.sh,
tools/triage_new_failures.sh), results/numeric/m3_review (README.txt, the four files
gates/campaign/new_failures_*.txt, tools/judge_merge_failures.sh, judge_new_failures.sh,
run_fuzz_merge.sh) and results/numeric/m1m3 (gates/fuzz/judged.txt,
tools/judge_failures_m1m3.sh, write_fuzz.sh). On this tree the position that the name set is
the default and gprs_fuzz --pin refuses the name ("is no value of --pin"; attack_dump --set
does the same by its code, not run here), so the scripts of that list that pin it do not run
as they are; what they did for the merged tree is done here by the scripts of tools/ below.
Where those files say "the engine as it is" or "the default" of the band they mean rounding,
the default of their commits.

tests/       The unit tests of the tree.
  unit_tests.txt              gprs_tests of both builds: 846 tests, 0 failed, 63 pending, by
                              milestone M2 34, M3 5, M4 12, M5 5, M6 6, M1b 1. The merged tree
                              has 838 and 58 (counted in the sources of its export by
                              tests_moved.py; its README says the same of its run, read).
                              Then the S0 tools on the written files: unit_tests.py (the
                              table against the engine: 197 tests, 58 pending, no
                              disagreement), results/numeric/s0/tools/check_reasons.py (197
                              tests of the table, 0 differences between what the judge says
                              fails and what the C++ test reports) and
                              results/numeric/s0/review/tools/regen_check.py (the three
                              written test files are, as code, what unit_tests.py writes),
                              and judge_selftest.py (26 planted results, 0 differ).
  model_tests.tsv             unit_tests.py --table on the tree: 197 tests of the table.
  numeric_tests.txt           gprs_tests numeric_ of the release build.
  tests_moved.txt             what the hold changed in the tests (tools/tests_moved.py, the
                              test sources of the export of 15ae1c320 against the tree, and
                              the table of the merge against model_tests.tsv). By name: one
                              test of the merge is not in the tree,
                              switch_table_positions_before_the_repair_are_pinned_only, which
                              is rewritten and renamed
                              switch_table_other_positions_of_the_repair_are_pinned_only (four
                              positions from before the repair are values of --pin only; for
                              the band the pinned value is the position of the repair); eight
                              tests are new; no pending mark changed. In the table: 8 new
                              lines, 13 lines whose options got --implied-band rounding and
                              nothing else (what the engine does in each is what the table
                              of the merge says), 176 lines equal byte for byte, none gone.
  three_tests.txt             the three tests that the merge enabled, position by position
                              (tools/three_tests.py). At the defaults of the tree (the band
                              at the tolerance share) all three pass, with the three switches
                              of M1 in either position, as in the base: there they need no
                              switch. With the band of rounding
                              numeric_A5_skew_huge_equations_4300500178824 and
                              numeric_A5_skew_open_ends_4300500047988 need column_crossing =
                              row_judges (status infeasible without it) and
                              numeric_B2_after_zero_cost_singleton needs singleton_rounding =
                              row (a point 1.2e-6 off without it). The three tests set the
                              band of rounding, so they still test what the merge enabled
                              them for.
  held_models.txt             the two lost optima that the decision names, under judge.py
                              (tools/held_models.sh). Seed 9200500011310 of gprs_fuzz
                              --skew-singletons, profile huge_parallel: -608 in the base and
                              on the tree, -605 with the pin. The model of seed 7701400149608
                              of --skew --columns: -16/3 in the base and on the tree, -4 with
                              the pin. (judge.py calls the two results of the pin "tol", a
                              reading within the tolerance; the exact judgement of the
                              campaign, gates/fuzz/judged.txt, calls the first one lost.)
  How the tests of the band are written now. A test whose subject is the band of rounding
  sets it and keeps its name: the five model tests of M3 (numeric_B4_band_chain,
  numeric_UB1_band_times_alias_scale, numeric_BCH6_band_chain_of_six,
  numeric_XL1_band_after_singleton, numeric_band_bound), enabled; the unit tests of the band
  in tests/test_columns_singleton.cpp and tests/test_numeric_band.cpp; the three tests above;
  and the pending tests of what the band of rounding uncovers, which stay pending for their
  milestone: numeric_A4_skew_columns_7701400149608,
  numeric_A5_skew_huge_parallel_9200500011310 and the option sets off_row_rules and
  off_propagation of numeric_A5_skew_huge_equations_4300500178824 (M2),
  numeric_strengthened_planted_22_5039 (M4), numeric_VS1_planted_11_7124 (M5). Each of these
  has an enabled sibling with the suffix tolerance_share, which sets that position also while
  it is the default; the two of the option sets of the A5 model are new. New as well:
  numeric_A5_skew_open_ends_4300500047988_rounding (the default options with the band of
  rounding, which numeric_..._default tested while rounding was the default), and the five
  models of M3 at the default options, numeric_<model>_default, pending for M3: they fail
  while the default is held and pass when it moves. columns_implied_band states the default.

gates/
  identity_240_and_17.txt     G1, G2 and the pin on the dumps (tools/identity_hold.sh). The 240
                              benchmark dumps and the 17 local dumps, default options and
                              --primal-only: 28 runs, none with a failure. Today's position
                              against the base, today's position with --offset-low dropped
                              against the base without the offset pair and against the base
                              with --offset-low dropped with it (G1), the tree as it is
                              against the base (G2), and the pin against the merged engine: 0
                              of 240 and 0 of 17 instances differ in a compared field (status,
                              sizes, hash, offset pair, rounds, rebuilds, fixed point,
                              findings, calls, work, records, removals), in all 20
                              comparisons. Fixed points 234 of 240 (233 primal-only) and 17 of
                              17 in every run; reduced nonzeros of the 240: 100,393,441
                              (104,069,199 primal-only), of the 17: 6,360,038 (6,771,708). The
                              six counters of M1 are 0 on all 257 instances in both modes, and
                              band_refused is 0 with the pin: on these instances no switch of
                              the repair changes anything.
  identity_240_and_17.assertion_build.txt   the same with the tree in the assertion build: no
                              assertion fails, 0 of 240 and 0 of 17 differ in all 20
                              comparisons.
  identity_random.txt         G1 and the pin on random models (tools/ident_random_hold.sh:
                              tools/run_ident.sh, 15 profiles plain and with --singletons,
                              --columns, --probing, default and primal-only). G1: the library
                              of the base against the library of the tree with the three
                              switches of M1 and offset_low set back: 480,000 models from seed
                              9300000000 and 4,800,000 from 9310000000, 0 lines differ.
                              Control: with the tree as it is the lines differ. The pin: the
                              library built from an export of 15ae1c320 against the library
                              of the tree with --set implied_band=0: 480,000 models from seed
                              9300000000 and 4,800,000 from 9310000000, 0 lines differ.
                              Control: with the tree as it is the lines differ.
  fuzz/table.txt              G4 (tools/fuzz_hold.sh, results/numeric/m1m3/tools/fuzz_table.py,
                              tools/fuzz_sums.py): gprs_fuzz of the base and of the tree on
                              the seeds of the merge, nine flag sets of 3,000,015 models,
                              first seed 9200000000000. Oracle failures base | tree:
                                plain, --columns, --singletons, --probing --switches: 0 | 0
                                --skew              115 |  92
                                --skew-singletons 1,181 | 806
                                --skew-kept          77 |  54
                                --probing-wide       50 |   4
                                --skew --columns    201 | 154
                              Seeds that fail on the tree and not in the base: 0 in every
                              set (the failures of the tree are a subset of the base's, seed
                              by seed). Structure failures of the tree: 0 in all nine sets
                              (the base has 21 under --probing-wide); second presolves of a
                              fixed point: 5,527,257, changed 0. Findings per family: at
                              least 99.6% of the base's in every set (the lowest: simple
                              probing 0.9960 under --skew --columns, 1,005 -> 1,001).
                              band_refused is 0 in every set: the guard of the band does not
                              act at the defaults. The numbers of the tree are those that the
                              merge reports for M1 alone (read: 92, 806, 54, 4, 154).
  fuzz/judged.txt             the failing seeds of the skew and wide sets judged exactly for
                              the model that the presolve got, in three positions: the base,
                              the tree, the pin (tools/judge_failures_hold.sh,
                              judge_table_hold.py). No seed fails only on the tree, so none
                              had to be judged for the gate; all are judged for the table.
                              Wrong by the exact judgement, base | tree:
                                --skew               2 | 0
                                --skew-singletons   34 | 5
                                --skew-kept         11 | 3
                                --skew --columns     8 | 0
                                --probing-wide      46 | 0
                              Wrong on the tree and right in the base: 0 in every set.
                              "Infeasible" for a model that has no point as doubles and one
                              within the tolerance (the verdict class of M5), on the tree and
                              not in the base: 0 in every set (the base has 842 such results
                              on these seeds, the tree 80).
                              With the pin, in the two sets in which the pin ran through
                              gprs_fuzz: --skew-singletons 6 wrong, one of them right on the
                              tree and in the base (huge_parallel 9200500011310, the lost
                              optimum that the default is held for); --skew --columns 0
                              wrong, and 13 verdicts of the M5 class that the tree and the
                              base do not have.
  fuzz/assertion_build.txt    the tree in the assertion build on the first four flag sets,
                              1,000,035 models each: 0 oracle failures, 0 structure failures,
                              0 of 817,389 second presolves changed, no assertion.
  fuzz/pin_against_merged.txt the pin through gprs_fuzz against the merged engine, below.
  fuzz/log.txt                the runs with their first seeds and flags.
  wrong_engines.txt           the wrong engines on the tree (tools/mutants_hold.sh,
                              run_mutants_hold.sh, mutant_compare_hold.py). All 207 wrong
                              engines of check/make_mutants.py find their text. 43 are built
                              as a release library with the tests of the tree: the 29 of M1
                              and the twelve of the band that the merge ran, and the two new
                              ones. All 43 fail a named test (846 tests; a pending test that
                              passes counts).
                              ib_default_rounding, "the default of the band is rounding
                              again": 8 tests fail (columns_implied_band,
                              switch_table_values_set_another_value,
                              switch_table_other_positions_of_the_repair_are_pinned_only, and
                              the five pending tests numeric_<model>_default, which pass).
                              ib_pin_nothing, "the pinned value implied_band_rounding sets
                              nothing": the two switch_table tests fail.
                              The twelve of the band fail 18, 17, 31, 5, 13, 7, 2, 1, 6, 22,
                              2 and 7 tests (ib_share, the engine that the design names for
                              M3, 18). Against the table of the merged tree (read): 37 of the
                              41 fail the same tests; ib_no_share and ib_swapped fail seven
                              new tests on top of theirs, r_singleton_round one;
                              ib_strict no longer fails
                              switches_growth_ratio_of_a_continuous_column and
                              _of_an_integer_column, which ran at the default band of
                              rounding on the merged tree, and is caught by seven tests that
                              set the band. The other 164 engines of the file were not built.
  export_check.txt            the export check, below.

catalogue/   The catalogue under the exact judge (tools/catalogue_hold.sh, catalogue_moves.py;
             83 models, 873 results; the models of the critics, 46 models, 462 results).
  hold.txt, hold.tsv          the tree as it is: exact 628, tol 128, WRONG 117; at the
                              defaults 58, 13, 12. It is the stored table of M1 alone
                              (results/numeric/m1/catalogue/m1.tsv): no line differs, and the
                              two files are equal byte for byte. The base
                              (results/numeric/s0/catalogue/tip.tsv, read): 517, 206, 150; 44,
                              23, 16; the merged engine (m1m3.tsv, read): 629, 136, 108; 58,
                              14, 11.
  critics_hold.*              the models of the critics: exact 106, tol 167, WRONG 189; at
                              the defaults 7, 18, 21; equal to
                              results/numeric/m1/catalogue/critics_m1.tsv byte for byte.
  diff_s0_hold.txt, critics_diff_s0_hold.txt   every result that changes against S0 (judge.py
                              compare). Catalogue: 138 lines, 115 verdicts: 78 tol -> exact, 35
                              WRONG -> exact, 2 exact -> WRONG. The two: A6 lost_head and
                              lost_head_b with the row rules off, as in M1 alone (a residue
                              row without an entry, class B10; pending tests of M6). Critics:
                              39 lines, 30 verdicts (12 WRONG -> exact, 18 WRONG -> tol), none
                              to WRONG.
  diff_m1_hold.txt, critics_diff_m1_hold.txt   against the table of M1 alone: no line.
  diff_m1m3_hold.txt, critics_diff_m1m3_hold.txt   against the merged engine: what the band
                              of rounding repairs and the default of the tree does not have.
                              Catalogue: 9 lines, all of B4 band_chain (1 exact -> WRONG, 8
                              tol -> WRONG). Critics: 59 lines, 52 verdicts (30 exact ->
                              WRONG, 14 tol -> WRONG, 8 exact -> tol).
  summary.txt                 all runs and comparisons. Today's position gives the tables of
                              S0 and the pin the tables of the merged engine, each byte for
                              byte; the tree with the three switches of M1 set back and the
                              pin gives the stored tables of M3.

planted/     Gate G3: the planted-class campaign under the exact judge
             (results/numeric/m1m3/tools/planted_m1m3.py; tools/planted_summary_hold.sh,
             turned_triage_hold.py; the comparisons by results/numeric/m1/tools/
             planted_compare.py, planted_points.py and results/numeric/m3/tools/turned.py).
             Engines: the base and the tree, both run here on the seeds of the merge.
  main_*                      1,000,000 models without a knob (the six seeds of the baseline of
                              S0 and the seeds 301 to 345), at the default options, in
                              primal-only mode and with each of the eight families off:
                              10,000,000 results per engine.
                              The base | the tree over the ten sets: exact 6,468,564 |
                              6,664,192, tol 2,225,657 | 2,496,461, WRONG 1,305,758 | 839,326;
                              results with a point off 158,956 | 9,045; "infeasible" for a
                              model with every row within 1e-6 (verdict_hard) 741,736 |
                              426,606.
                              At the default options: WRONG 133,234 | 87,386, models with a
                              point off 16,595 | 643, verdict_hard 73,389 | 43,089.
    main_new_against_base.txt, main_new_turned_from_base.txt
                              Right in the base and wrong on the tree: 47 results of
                              10,000,000 (3 at the default options, 2 in primal-only mode, 0
                              with the row rules off, 24 with bound propagation off, 2 to 4
                              in each of the other six sets); wrong in the base and right
                              now: 195,696 to exact and 270,783 to tol.
    triage_main.txt           Every one of the 47 judged again (tools/turned_triage_hold.py):
                              38 verdicts (24 for a model with every row within 1e-6, 14
                              soft), 8 points off where the base's "infeasible" did not come
                              from the row that the point misses (hidden), 1 point off that
                              the base's verdict covered (lost; bound propagation off). That
                              is the split that the merge reports for the 47 of M1, and they
                              are the same 47 results: seed, model and option set of each are
                              those of the lines "wrong on M1 alone" of
                              results/numeric/m1m3/planted/triage_main.txt (read; 47 in both,
                              none only here, none only there). In today's position all 47
                              are right (29 exact, 18 tol); with the band of rounding all 47
                              are wrong as well: the band neither makes nor repairs one of
                              them. The 351 results that the merge found wrong with the band
                              of rounding and right in the base (read) are not among the
                              47: at the defaults of the tree they are right.
    main_new_points.txt       The 643 models with a point off at the default options, by the
                              families without which the point is not off: 569 are still off
                              with the singleton columns switched off; 204 need the doubleton
                              rule alone, 142 the row rules and the doubleton rule. 7 of the
                              643 are not off in the base; 15,959 of the base's 16,595 are
                              gone.
    Counters of the tree over the 10,000,000 results: row_unit_bounds 194,079, rows_kept
    7,691, crossings_row 1,213,215, crossings_propagation 254,046, crossings_explicit 153,415,
    rest_sums 0 (these models have no bound that a rest sum needs), band_refused 0 (the guard
    of the band does not act at the defaults).
  knobs_*                     Seeds 2001 and 2002, each knob at 0.25, the ten sets, 40,000
                              models (400,000 results). The base | the tree over the ten
                              sets: exact 188,741 | 197,678, tol 113,052 | 124,778, WRONG
                              98,203 | 77,540. At the default options WRONG 9,975 | 7,967,
                              models with a point off 1,327 | 545. Right in the base and
                              wrong on the tree: 155 results (18 at the default options): 143
                              points off, all hidden, and 12 verdicts, all for a model with
                              every row within 1e-6; the same 155 results as the lines "wrong
                              on M1 alone" of the triage of the merge (read; 155 in both,
                              none only here, none only there; triage_knobs.txt). In today's
                              position all 155 are exact; with the band of rounding all 155
                              are wrong as well.
                              Counters: rest_sums 35,234 in 32,431 results; row_unit_bounds
                              14,072, rows_kept 356, crossings_row 61,509,
                              crossings_propagation 10,628, crossings_explicit 6,751,
                              band_refused 0.
  s0_*, knobs41_*             The stored baselines (results/numeric/s0/planted: six seeds,
                              100,000 models at the default options;
                              results/numeric/s0/planted_knobs: seed 41, each knob at 0.25,
                              20,000 models). The tree in today's position gives their files
                              of verdicts and of wrong results byte for byte (12 and 2
                              files), with all seven counters at 0. The tree as it is: WRONG
                              13,573 -> 8,898 and 5,033 -> 4,020; right in the stored baseline
                              and wrong now: 1 (seed 23 model 14097) and 9, the numbers that
                              the merge reports for M1 alone on these seeds (read). The base
                              was not run on these seeds here.
  What the gate asks and what was measured:
    - at least 1,000,000 models at the default options and with every family off in turn:
      1,000,000 without a knob and 40,000 with knobs in the ten sets, and the two stored
      baselines at the default options.
    - no model that the base gets right turns wrong: not met, as for M1 alone: 3 of 1,000,000
      at the default options, 47 of 10,000,000 results; with the knobs 18 of 40,000 at the
      default options, 155 of 400,000 results. None of them comes from the band.
    - every guard counter fired at least 100 times: the five of singleton_rounding and
      column_crossing without a knob, rest_sums with knob k8. band_refused does not fire at
      the defaults; it fires with the pin (1,311 and 1,666 times in the two runs of gprs_fuzz
      with --pin implied_band_rounding).

The hold is only a default. The tree with the band of rounding against the merged engine of
15ae1c320 (built from an export of that commit, release build):
  - the catalogue: judge.py catalogue with --flags "--implied-band rounding" writes
    results/numeric/m1m3/catalogue/m1m3.tsv and m1m3.txt byte for byte, and critics_m1m3.tsv
    and .txt for the models of the critics (catalogue/summary.txt, cmp);
  - the 257 dumps: 0 of 240 and 0 of 17 instances differ in a compared field, default options
    and primal-only, with the tree in the release build and in the assertion build
    (gates/identity_240_and_17*.txt, "pin against merged");
  - gprs_ident: the library built from the export against the library of the tree with
    --set implied_band=0, on 480,000 and on 4,800,000 random models (15 profiles plain and
    with --singletons, --columns, --probing, default and primal-only): 0 lines differ
    (gates/identity_random.txt);
  - gprs_fuzz with --pin implied_band_rounding: on the seeds of gate G4 of --skew-singletons
    and of --skew --columns, 3,000,015 models each, the three part files of each run are the
    files of the merged engine byte for byte once the two marks that gprs_fuzz writes for a
    pinned value are taken out (the words " switches implied_band_rounding" in the lines of
    a failure, 843 and 269 of them, and one line "switches models" per part): 810 and 236
    oracle failures on both sides, the same seeds, the same counters (band_refused 1,311 and
    1,666) (gates/fuzz/pin_against_merged.txt);
  - the exact judgement of the failing seeds: the pin has the wrong results that the merge
    reports for the merged engine (--skew-singletons 6, --skew --columns 0; read: 6 and 0)
    (gates/fuzz/judged.txt);
  - the unit tests: the 13 model tests that now set the band of rounding have the "today"
    line of the table of the merge (tests/tests_moved.txt).

The export check (gates/export_check.txt, tools/export_check.sh), on commit 37718ff0e, the
commit of the gates; the commit of this paragraph differs from it in this file, in
gates/export_check.txt and in two scripts of tools/ (export_check.sh, write_gates_hold.sh).
build_host_local.sh on an export of the commit (git archive), both builds: 846 tests, 0
failed, 63 pending (M2 34, M3 5, M4 12, M5 5, M6 6, M1b 1). With the tools and the release
build of that export: unit_tests.py finds no disagreement and writes tests/model_tests.tsv
byte for byte; judge.py catalogue writes catalogue/hold.tsv byte for byte, and with
--implied-band rounding results/numeric/m1m3/catalogue/m1m3.tsv byte for byte;
judge_selftest.py passes (26 planted results); all 207 wrong engines find their text; and
gprs_fuzz --skew-singletons on the seeds of gate G4 writes the three part files of the gate
run byte for byte, as it is (806 oracle failures) and with --pin implied_band_rounding (810).

Not run: gate G5 (time on the node); anything on a node, with GCC or with CMake; the boundary
  models of the two reviews and the unit tests in today's position (results/numeric/m1m3 has
  both for the merged tree); the planted parts s0 and knobs41 for the base (the stored
  baselines of S0 are compared instead) and the part k2 of the merge (seed 51, the knob of
  the guard of the band in every model); the pin on the planted campaign and through
  gprs_fuzz on the seven other flag sets; the two branches M1 and M3 alone from their exports
  (the stored tables of M1 are compared instead); the campaign on the huge profiles without
  the oracle's allowance; the wrong engines through gprs_fuzz or the planted campaign (each
  is held by named unit tests); the 164 wrong engines of the file that belong to neither
  milestone; HiGHS.
  The limit of three processes: the campaigns ran with three; short single processes (a table
  script, the judge on one model, the commit hooks) ran beside them at times.

tools/       The scripts that wrote the files above. Each has its usage in its head. The
             engines of the base and of the merged commit were built with
             results/numeric/m1m3/tools/build_release.sh from their exports.
  identity_hold.sh, ident_random_hold.sh        gates/identity_*
  fuzz_hold.sh, fuzz_sums.py, fuzz_pin_compare.py, judge_failures_hold.sh,
  judge_table_hold.py                           gates/fuzz (with fuzz_table.py of the merge)
  mutants_hold.sh, run_mutants_hold.sh, mutant_compare_hold.py   gates/wrong_engines.txt
  catalogue_hold.sh, catalogue_moves.py         catalogue/
  planted_summary_hold.sh, turned_triage_hold.py   planted/ (with planted_m1m3.py of the merge)
  three_tests.py, tests_moved.py, held_models.sh   tests/
  write_gates_hold.sh                           the tables that are the log of a run with a head
  export_check.sh                               the export check
