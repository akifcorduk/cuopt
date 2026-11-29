The check of the merge of milestones M1 and M3 of the numerical repair and of the default hold
of implied_band: what was measured, and what was found.
Design: design_summaries/gpu_mip_presolve/numeric_defects/design/REPAIR_DESIGN.md (gates G1 to
G4 of its section 8, "Decisions at the merge of M1 and M3"). Branch review-numeric-m1m3-hold on
numeric-m1m3-hold (ac40d4a39), which is four commits on numeric-m1m3 (15ae1c320: the reviewed
M1, d26ff81d4, and the reviewed M3, d0059828b, merged on the base 2f83cdca4).
Everything here ran on the Mac (Apple clang, build_host_local.sh with 3 jobs). "The base",
"M1", "M3", "the merged engine" and "the hold tip" are the engines of 2f83cdca4, d26ff81d4,
d0059828b, 15ae1c320 and ac40d4a39, each built from an export (git archive), assertion build
and release build; release build unless a line says otherwise. The drivers and the tables are
those of tools/ here, written for this check; the scripts of results/numeric/m1m3 and
m1m3_hold were not used. The engine's own tools were: gprs_presolve, gprs_fuzz, gprs_ident,
gprs_numeric, tools/numeric/judge.py, campaign.py, unit_tests.py, check/make_mutants.py, and
attack_dump.cpp with exact_judge.py of results/stage1c/campaign/s1c_switch_table_attack/tools.
Seeds of this check: gprs_fuzz from 5500000000000 (flag set k from 5500000000000 + k * 1e8),
gprs_ident from 5600000000000, planted seeds 9101 to 9104.
A number that is read from a stored table and was not measured here is marked "read".

In short.
- The merge lost and doubled no line of the engine. Two things of the merge in
  tools/numeric/campaign.py were wrong and are corrected here; one gap in the tests is closed
  (no test read the flag parser of tools/option_flags.hpp).
- The figures that the README of the merge states for G3 and G4 follow from its stored tables
  (45 lines of figures recounted, none differs). One statement of the decision text of
  REPAIR_DESIGN.md does not follow from them (the size of the points of M1 that are off).
- The hold is only a default: with the band of rounding the hold tip is the merged engine on
  every comparison that was run, and as it is it is M1 alone.
- G4 holds for the hold tip on the seeds of this check: in 33,000,165 random models of eleven
  flag sets no seed fails the oracle on the hold tip that passes in the base; by the exact
  judgement of every failing seed no result is wrong on the hold tip and right in the base.
- G3: 3 of 1,200,000 planted results are right in the base and wrong on the hold tip, none at
  the default options; all three are verdicts of the singleton row rule in the units of the
  row on models that are infeasible in exact terms.
- Not a defect of the hold, and not seen in the READMEs of the merge and of the hold: at its
  default options the hold tip has lost optima that no solver sees, on models for which the
  base reports a wrong "infeasible", which every solver sees. 4 seeds here, 2 in the 3,000,015
  models of --skew --columns and 2 in those of --skew-singletons. It is the crossing rule of
  M1 on a residue row of the alias batch; the band has no part in it. Four pending tests for
  M2 are added.
- The verdict of the check: the hold does what the decision asks and nothing else, and it
  can be merged with the corrections of this branch. The lost optima of the last point are a
  question for the owner about the default of column_crossing, not about the hold.

What this check changed (commit 1c6bd18c5 on review-numeric-m1m3-hold, and this directory in
the commit after it; no file of src/ or include/).
  tools/numeric/campaign.py   total prints an undecided probe under either name that a run
                              wrote ("probe_<outcome>", "handed_probe_not_solved"), and the
                              guard counts per knob of totals in the form of M3 as sums.
  tests/test_oracle_switch_table.cpp
                              new test switch_flags_of_the_repair_set_the_position_they_name.
  tests/test_numeric_crossing_residue.cpp, tools/numeric/models/tests/A5_skew_dense_
  5500800142434.txt, A5_skew_huge_equations_5500500189686.txt
                              four pending tests for M2 and their two model files.
  tools/numeric/README.md     the two paragraphs that name the new tests.
  results/numeric/m1m3_hold_review   this directory.

(A) The merge (15ae1c320).

A1. The diffs.
  merge/lines.txt             tools/merge_diffs.sh: for every file under src, include, tools,
                              tests and check that both branches change (19 files), the lines
                              that M3 changes on the base against the lines that the merge
                              commit bad91931c adds to M1, and the same for M1 against M3. The
                              13 files that conflict are those that git merge-tree names for
                              1a55696bb and d0059828b. In ten files the two sets of lines are
                              equal on both sides, the four engine files among them
                              (src/implied.hpp, src/rules_singleton_cols.cpp, src/presolve.cpp,
                              include/gprs/rules.hpp), tools/run_campaign.sh,
                              tests/test_columns_shared.cpp, tools/gprs_fuzz.cpp,
                              tools/gprs_numeric.cpp, tools/numeric/judge.py and
                              check/make_mutants.py. In the other nine every line that differs
                              was read: comments; the joined condition of choices_in_range
                              (include/gprs/presolve.hpp) and the joined list of flags of
                              take_switch (tools/option_flags.hpp), both right; the pending
                              table and the written tests, which the merge changed on purpose
                              (three tests enabled, two new pending ones); and campaign.py,
                              below.
  Found:
  1. tools/numeric/campaign.py, the name of an undecided probe. Both branches gave a name to
     the tally of an infeasible reduced model whose reading relaxed by 1e-6 the exact solver
     does not decide: M1 "probe_<outcome>", M3 "handed_probe_not_solved", which its total
     prints. The merge kept both: run_seed sets the name of M3 and then always writes over it
     with the name of M1, and total reads the name of M3 alone. A run of the merged tool counts
     such a result and prints nothing of it.
     Shown (planted/base_321.*): the base driver under campaign.py of the hold tip on seed 321
     (20,000 models, ten option sets) has "probe_limit": 1 in its totals and no line for it;
     the row of the seed is the row of the stored tables results/numeric/m3/planted/million/
     today.totals.tsv, m1m3/planted/main_base.totals.tsv and m1m3_hold/planted/
     main_base.totals.tsv, number by number, and of the three only the table of M3 has the
     line "handed_probe_not_solved: 1". The two tables main_base.totals.tsv of m1m3 and
     m1m3_hold therefore lack that line; no count of them changes. (Read from the totals of the
     hold's own run in its scratch directory: its run of the hold tip has such a result on the
     seeds 321 and 324, so m1m3_hold/planted/main_new.totals.tsv lacks the line as well.)
     Corrected: total prints the line for either name, with the outcomes; the assignment that
     was never read is gone.
  2. tools/numeric/campaign.py, the guard counts per knob. The totals of M3 hold, per knob,
     the sum of a guard; the merged tool holds the results with one and prints "<guard> in
     <n>". On totals that the tool of M3 wrote it printed the sum as a number of results.
     Shown (tests/tooltest.txt): the tool of M3 on seed 9105 (1,500 models, knobs k1, k2, k8,
     two sets, the driver of M3) writes guard:band_refused 90 for knob k2; campaign.py total
     of the hold tip printed "band_refused in 90" for it, where its own run on the same driver
     counts 57 results. No stored file of the repository is in that form with a knob (the six
     stored totals of M3 have none), so no stored table is wrong by it. Corrected: such totals
     are printed as "<guard> fired <n>".
  3. No unit test read the flag parser. tools/option_flags.hpp turns --singleton-rounding,
     --column-crossing, --rest-error, --implied-band and --offset-low into options for
     gprs_presolve, gprs_quality, gprs_numeric and the check tool; tests/ included the header
     for write_options alone. A parser that takes a flag and sets nothing passed all 846
     tests (wrong trees v_flag_ignored and v_flag_rounding_ignored, section B8). New test.
  Seen and left: lower_end_implied (src/rules_singleton_cols.cpp, 199-213) reads the rest of
  a row through row_rest, which with rest_error = rest_only can sum the row once more; the
  function spends no budget and counts no rest_sums. That is M1's; with the band of rounding
  the merged engine calls it once more per refusal that it counts. Not measured.
  An NS line with a seventh number (a counter that a later engine adds) is cut to the six
  names without a word (tools/numeric/campaign.py zips it with judge.NUMERIC).

A2. judge.py and campaign.py (tests/tooltest.txt; tools/tooltest_judge.py,
    tooltest_campaign.py).
  judge.parse on driver output with both counter lines (every counter non-zero), with the line
  NS alone (the driver of M1), with GC alone (the driver of M3), with neither (the base), with
  a second result that has no lines, with GC before NS and two guards, with an empty GC line:
  9 cases, all as expected. campaign.guard_pair and totals_text on totals in the form of M1
  (pairs), of M3 (sum and "guard_results"), of the merge and of the base together: the counter
  line and the per-set line sum the four forms. 19 cases pass on the corrected tool; on the
  tool of the hold tip 16 pass and the three of findings 1 and 2 fail.
  campaign.py run on seed 9105 (1,500 models, knobs k1, k2, k8, the sets default and
  off_row_rules) through the drivers of the base, M1, M3, the merged engine, the hold tip and
  the hold tip with --implied-band rounding: the counters of the totals (results with one, sum,
  sum per set) equal sums taken from the raw output of each driver with an own reading of the
  lines, in all six. Six of the seven counters are non-zero in that run (rows_kept is 0 there;
  it is 957 in the planted run of section B7, read from the totals only).
  campaign.py total on stored totals: results/numeric/m3/planted (six seeds of M3) gives the
  table of the stored totals.tsv and its guard line, with one more line (the counter line);
  results/numeric/m1/planted/baseline and baseline_knobs give what campaign.py of M1 prints,
  byte for byte; the totals of results/numeric/s0/planted and planted_knobs are printed as
  well. The correction changes none of these outputs.

A3. Identity: every switch in today's position against the base.
  gates/identity_dumps.txt    tools/ident_dumps.sh, vident.py: gprs_presolve on the 240
                              benchmark dumps and the 17 local dumps, default options and
                              --primal-only; every field of the report is compared except the
                              times and the options. The merged engine with its four switches
                              in today's position against the base: 0 of 240 and 0 of 17
                              differ in both modes; in the assertion build on the 17 and on 40
                              of the 240 picked by size (every sixth of the dumps sorted by
                              file size): 0 of 40 and 0 of 17 in both modes, no assertion. The
                              hold tip with the three switches of M1 in today's position: the
                              same, 0 everywhere. (The base reports no "numeric" and no
                              column_counts/band_refused; those keys are not compared.)
  gates/identity_random.txt   tools/ident_random.sh, vrandom.py: gprs_ident of the hold tree
                              against each library, one line per result. 9,000 seeds per
                              profile from 5600000000000, 15 profiles, plain and with
                              --singletons, --columns, --probing, default and primal-only:
                              1,080,000 results. The base against the merged engine with
                              --set singleton_rounding=1 column_crossing=1 rest_error=1
                              implied_band=1: 0 lines differ. The base against the hold tip
                              with the three of M1 set back: 0. Control on 36,000 results:
                              the merged engine as it is against the base, 1,824 differ.

A4. The README of the merge (tests/readme_m1m3.txt; tools/readme_m1m3.py).
  Recounted from planted/main_new_against_base.txt, main_new_turned_from_base.txt,
  triage_main.txt, triage_knobs.txt, triage_s0.txt, triage_knobs41.txt, gates/fuzz/table.txt
  and judged.txt of results/numeric/m1m3: the 398 (41 at the default options, 3 with the
  singleton columns off, 32 to 68 in the other sets), the 467,597, the totals of the ten sets,
  the split 47 and 351 and the kinds of each (M1: 24, 14, 8, 1; M3: 217, 104, 26, 4), the knob
  and baseline triages (211 = 155 + 56, 25 at the defaults; 7 = 1 + 6; 12 = 9 + 3), the oracle
  failures of the four engines in five sets, the 97 new seeds as 9, 4, 1, 0 and 83, the 132 and
  the 35, the 5,527,253 second presolves, the lowest ratio 0.9960, the wrong results by the
  exact judgement (2|0|4|0, 34|5|35|6, 11|3|11|3, 8|0|17|0, 46|0|46|0), the one seed wrong in
  the merged engine and right in the base, the 2 and 13 of the verdict class, 842 and 95.
  45 lines of figures, none differs.
  Does not follow from the files as it is written:
  - "wrong by the exact judgement and new against the base: M3 alone 12" (Interactions): the
    stored table has no line per seed for M3 alone. The totals give at least 12.
  - REPAIR_DESIGN.md, decision (a), not the README: "of its planted results that turn wrong,
    the points are off by 1.008e-6 to 1.907e-6 (one of the stored knob baseline by 7.08e-3)".
    That is the range of the seeds of the review of M1 (results/numeric/m1/review, read). In
    the tables of the merge the points of M1 that are off are: without a knob 9 results, two
    by 1.2e-6 and seven by 9e-4 (seed 303 model 10510 in seven option sets, the default
    options among them; "hidden": the base's "infeasible" did not come from that row); with
    the knobs 143 results from 1.03e-6 to 2.6e-5, 25 of them above 2e-6; stored knob
    baseline 9, one of 7.08e-3. All are of the kind "hidden" but one ("lost", 1.2e-6).

(B) The hold (ac40d4a39).

B5. The hold is only a default.
  The hold tip with the band of rounding against the merged engine as it is:
  - the 257 dumps, both modes: 0 of 240 and 0 of 17 differ, release build; the assertion build
    of the hold tip on the 40 and the 17: 0 (gates/identity_dumps.txt). These instances cannot
    tell the two bands apart: the hold tip as it is does not differ from the merged engine on
    them either, and band_refused is 0 on all of them.
  - gprs_ident, 1,080,000 results from seed 5610000000000, the hold tip with --set
    implied_band=0: 0 lines differ. Control on the same 1,080,000: the hold tip as it is
    differs from the merged engine in 24 lines (gates/identity_random.txt).
  - the catalogue (83 models, 873 results) and the critics' models (46 models, 462 results)
    under judge.py with --flags "--implied-band rounding": the .tsv and the .txt of both equal
    those of the merged engine byte for byte (cmp), and the stored m1m3/catalogue/m1m3.* and
    critics_m1m3.* (catalogue/summary.txt). Control: the hold tip as it is differs in 9 and 59
    results.
  - gprs_fuzz --skew --columns, 3,000,015 models from 5500800000000, the hold tip with
    --pin implied_band_rounding: as written 0 of the 3 part files equal those of the merged
    engine; with the marks that gprs_fuzz writes for a pinned value taken out (278 times
    " switches implied_band_rounding", one line "switches models" per part) 3 of 3 are equal
    byte for byte. 260 oracle failures on both sides, the same seeds, band_refused 1,690 on
    both. The same for --skew-singletons from 5500500000000: 3 of 3 with 827 marks taken out,
    809 failures, band_refused 1,376 (gates/fuzz_table.txt).
  The hold tip as it is against M1 alone (export of d26ff81d4):
  - the catalogue and the critics' models: .tsv and .txt byte for byte, and the stored
    m1/catalogue/m1.* and critics_m1.*.
  - gprs_ident, 1,080,000 results from seed 5620000000000: 0 lines differ. Control: the merged
    engine as it is differs from M1 in 35 lines.
  - gprs_fuzz on the two sets above: the part files are those of M1 once the line
    "guards band_refused 0 results 0", which the tool of M1 does not print, is taken out of
    the hold tip's (3 of 3 and 3 of 3; 174 and 804 oracle failures on both sides).
  Nothing beside the band differs between the hold tip and M1 in these runs.

B6. Gate G4 on the seeds of this check (gates/fuzz_table.txt, gates/judged.txt;
    tools/g4.sh, vfuzz.py, g4_table.py, vjudge.py, judged_table.py).
  Release build, the base and the hold tip as it is, 3,000,015 models per flag set (200,001
  seeds per profile, 3 processes). Oracle failures base | hold tip:
    plain, --columns, --singletons, --probing --switches    0 | 0
    --skew                             99 |  77
    --skew-singletons               1,126 | 804
    --skew-kept                       102 |  74
    --probing-wide                     72 |   6
    --skew --columns                  233 | 174
    --skew --columns --singletons     128 |  96
    --skew-kept --columns             214 | 171
  Sum over the eleven sets, 33,000,165 models: 1,974 | 1,402. Seeds that fail on the hold tip
  and not in the base: 0 in every set. Structure failures of the hold tip 0 (the base 29 under
  --probing-wide); second presolves of a fixed point 6,807,382, changed 0; band_refused 0;
  lowest ratio of the findings of a family 0.9942 (simple probing under --columns, 1,034 ->
  1,028).
  Assertion build of the hold tip, 1,000,035 models per set (66,669 seeds per profile, the
  first seeds of the release run): 11,000,385 models, 483 oracle failures, each on a seed that
  fails in the base and in the release build of the hold tip, 0 structure failures, 0 of
  2,267,348 second presolves changed, no assertion.
  The exact judgement. No seed fails only on the hold tip, so the gate asks for none; every
  seed that fails in a run of the seven sets with failures was judged for the model that the
  presolve got, in the base and on the hold tip (2,065 seeds; with the pin in --skew --columns
  and --skew-singletons). Wrong by the exact judgement, base | hold tip:
    --skew 4 | 1, --skew-singletons 38 | 5, --skew-kept 6 | 0, --probing-wide 65 | 0,
    --skew --columns 19 | 2, --skew --columns --singletons 5 | 0, --skew-kept --columns 18 | 1
  Sum 155 | 9. Wrong on the hold tip and not wrong in the base: 0 in every set. The verdict
  class (reported infeasible, no point as doubles, one within the tolerance): 955 | 112, on
  the hold tip and not in the base 0.
  What the sums hide: the kind. Of the 9 wrong results of the hold tip 8 are lost optima and 1
  a wrong "infeasible". 4 of the 8 are lost in the base as well. The other 4 are a wrong
  "infeasible" in the base and a lost optimum on the hold tip:
    --skew --columns     dense 5500800029457 (9 for 26/3), dense 5500800142434 (5/3 for 4/3)
    --skew-singletons    huge_equations and huge_parallel 5500500189686 (14 for 10; one model)
  Section "Lost optima at the default options" below.
  With the pin (the band of rounding), on these seeds: --skew --columns 260 oracle failures,
  86 of them on seeds that pass in the base; 5 wrong, 3 of them right in the base and on the
  hold tip (lost optima: default and equations 5500800058686, 7/3 for -2/3; dense
  5500800112592, -11 for -37/3); 13 results of the verdict class that the base does not have.
  --skew-singletons 809 failures, 5 on seeds that pass in the base, none wrong that is right
  in the base. The results that the default is held for are there on fresh seeds.

B7. Gate G3 on the planted seeds 9101 to 9104 (planted/; tools/g3.py, g3_triage.py,
    trace_model.py).
  campaign.py run, 30,000 models per seed, --sets all: 120,000 models, 1,200,000 results per
  engine. The base | the hold tip: exact 776,604 | 800,366, tol 265,928 | 298,211, WRONG
  157,466 | 101,421; results with a point off 19,259 | 1,064; models with a point off at the
  default options 2,007 | 79. Counters of the hold tip: row_unit_bounds 23,630, rows_kept 957,
  crossings_row 143,657, crossings_propagation 30,639, crossings_explicit 18,416, rest_sums 0
  (no knob), band_refused 0.
  Right in the base and wrong on the hold tip: 3 results, 2.5 per million; none at the default
  options, all three with bound propagation off. For M1 alone the README of M1 reports 10 of
  5,000,000 (2.0 per million, all with bound propagation off), its review 13 of 2,400,000
  (5.4), the hold 47 of 10,000,000 (4.7) (all read).
  The three (planted/triage.txt): "infeasible" for a model that is infeasible in exact terms
  and has a point when every side and bound is relaxed by 1e-6 (1 hard, 2 soft). Each is right
  again with singleton_rounding at column alone, right in today's position, and wrong with
  the band of rounding as well.
  Two traced (planted/trace.txt):
  - seed 9104 model 1956. Dual fixing fixes the continuous column x3 at 0; the row
    10000 x2 + 1000 x3 <= 9999999.9991 is then a singleton row of the integer column x2 with
    the candidate 999.99999991. The base rounds it with 1e-6 in the units of the column to
    1000, the bound that x2 has. The hold tip (src/rules_rows.cpp, singleton_row, 111-133)
    rounds with 1e-6 / 10000 and writes x2 <= 999 (row_unit_bounds 1); the equation
    0.0001 x0 - 2 x2 = -2000.0000003 then has no point, and the row rules report infeasible.
    With the row rules and dual fixing alone the result is the same; the base hands on the
    equation, which is infeasible in exact terms.
  - seed 9102 model 23182. Row tightening, in both engines, scales the row 2 x0 - 1000 x1 +
    0.001 x2 >= 20.0030006 by 1000 and rounds its side to 20004 (an integer row). After the
    forcing row has fixed x0 = 10 and x2 = 3 it is the singleton row -1000000 x1 >= 1. The
    base gives x1 <= 0 with 1e-6 in the units of the column; the hold tip gives x1 <= -1 with
    1e-6 / 1e6, which is exact for the scaled row, and 0.0001 x1 + 3 x2 = 9.0000003 is then
    infeasible. It is point (3) of "M4, from the two reviews" of the design: the rounding of
    row tightening in the scaled row, read by a rule that takes no tolerance in column units.
  Both are the singleton row rule with singleton_rounding = row, as the READMEs of M1 say of
  their verdicts.

B8. Tests.
  The unit tests on the exports, both builds: the base 794 tests, 0 failed, 74 pending; M1
  808, 0, 55; M3 819, 0, 77; the merged tree 838, 0, 58 (M2 34, M4 12, M5 5, M6 6, M1b 1); the
  hold tip 846, 0, 63 (M2 34, M3 5, M4 12, M5 5, M6 6, M1b 1). No test that passes on M1, on
  M3 or on the merged tree is pending or gone later, but the renamed one (tests/moves.txt).
  unit_tests.py of the hold tip on its release build finds no disagreement and writes the
  stored m1m3_hold/tests/model_tests.tsv byte for byte; judge_selftest.py passes
  (tests/unit_tests_tool.txt).
  The pins (tests/repin.txt; tools/repin.py): each test file with its assignments of the band
  of rounding turned to the tolerance share, compiled and linked against the release build of
  the hold tip.
  Written tests (tests/test_numeric_catalogue.cpp, test_numeric_critics.cpp), 14 set rounding:
  - the five tests of the models of M3 (numeric_B4_band_chain,
    numeric_UB1_band_times_alias_scale, numeric_BCH6_band_chain_of_six,
    numeric_XL1_band_after_singleton, numeric_band_bound) pass with the pin and fail at the
    tolerance share: the pin is what makes them pass.
  - the five pending tests (numeric_A5_skew_huge_equations_4300500178824_off_row_rules and
    _off_propagation and numeric_A5_skew_huge_parallel_9200500011310 for M2,
    numeric_strengthened_planted_22_5039 for M4, numeric_VS1_planted_11_7124 for M5) fail with
    the pin and pass at the tolerance share: the pin is what makes them fail.
  - four enabled tests pass in both positions of the band:
    numeric_A5_skew_huge_equations_4300500178824, numeric_A5_skew_open_ends_4300500047988,
    numeric_B2_after_zero_cost_singleton and numeric_A5_skew_open_ends_4300500047988_rounding.
    The first three fail with the pin once the three switches of M1 are set back in the test,
    and pass there at the tolerance share: with the pin they are tests of the switches of M1
    under the band of rounding, as the hold says of them. The fourth, which the hold added,
    passes in all four positions and on all 17 wrong engines below: it holds a case, and it
    tests neither the band nor M1.
  - the eight siblings that set the tolerance share pass with no assignment of the band as
    well: they are right at the default.
  tests/test_numeric_band.cpp, with_rounding() turned to the tolerance share:
  numeric_A4_skew_columns_7701400149608 (pending) passes; numeric_band_models_fire_the_guard,
  numeric_band_of_rounding_times_the_growth_within_the_tolerance and
  numeric_band_times_the_growth_of_a_chain fail. Three keep their line, as their comments
  say: the two pending tests for M4 fail in both positions, and
  numeric_band_of_rounding_times_the_growth_and_an_alias_scale_one_unit passes in both (it
  fails on the wrong engine ib_strict).
  tests/test_columns_singleton.cpp, five assignments: with all five turned the three tests
  fail; four of the five fail their test when turned alone. The fifth (line 251, the exact
  case of columns_band_of_rounding_at_a_bound_of_zero, a bound that the row gives to the last
  bit) passes in both positions; the test fails on ib_strict.
  The wrong engines (tests/wrong_engines.txt; tools/vmutants.sh: every source of src/ and
  tests/ compiled against the wrong tree, release form, the tests of this branch).
  The tree without a change: 851 tests, 0 failed, 67 pending. Tests that fail on a wrong
  engine (a pending test that passes counts):
  The twelve of the band: ib_share 18, ib_no_share 17, ib_swapped 31, ib_wide 5, ib_lower_end
  13, ib_upper_end 7, ib_count_all 2, ib_count_one_end 1, ib_count_none 6, fs_band 22,
  ib_no_slack 2, ib_strict 7. They are the numbers of the table of the hold, and by name the
  tests that fail are those of that table for these twelve and for the two below
  (tools/mutants_compare.py). ib_share, the wrong engine that the design names for M3, fails
  the five tests of the models of M3 among its 18. All 207 wrong engines of
  check/make_mutants.py find their text on the export (tests/stored_scripts.txt).
  The two of the hold: ib_default_rounding 8 (columns_implied_band,
  switch_table_values_set_another_value,
  switch_table_other_positions_of_the_repair_are_pinned_only, and the five pending tests
  numeric_<model>_default, which pass on it); ib_pin_nothing 2 (the two switch_table tests).
  Own wrong trees (tools/own_mutants.py):
  - v_pin_sets_share, the pinned value implied_band_rounding sets tolerance_share: the two
    switch_table tests fail. The tests of the hold catch it.
  - v_flag_ignored, --implied-band takes its value and sets nothing, and
    v_flag_rounding_ignored, --implied-band rounding is taken and ignored while
    tolerance-share is set: the one test that fails is the new one,
    switch_flags_of_the_repair_set_the_position_they_name; the 846 tests of the hold tip pass
    on both. unit_tests.py with gprs_numeric of either tree stops with 10 disagreements between
    the table and the engine (tests/unit_tests_tool.txt): a tool that a person runs, no test
    of gprs_tests.
  tests/refusals.txt          gprs_fuzz --pin implied_band_tolerance_share and attack_dump
                              --set implied_band_tolerance_share on the hold tip: "is no
                              value", exit 2 (the hold read the second from the code only).
                              gprs_presolve --implied-band with a word that is no name, and
                              without a value: usage, exit 2.
  tests/export_check.txt      tools/final_check.sh on commit 1c6bd18c5, the commit of the
                              corrections; the commit of this file differs from it in this
                              directory alone. build_host_local.sh on an export, both builds:
                              851 tests, 0 failed, 67 pending (M2 38, M3 5, M4 12, M5 5, M6 6,
                              M1b 1). src/ and include/ are those of the hold tip (diff). With
                              the release build of the export: unit_tests.py finds no
                              disagreement and writes m1m3_hold/tests/model_tests.tsv byte for
                              byte; judge.py catalogue writes m1m3_hold/catalogue/hold.tsv
                              byte for byte; gprs_fuzz --skew --columns on the seeds of B6
                              writes the three part files of the hold tip byte for byte (174
                              oracle failures). The wrong engines above ran on that export.

B9. The pending tests that are kept for M2 with the band pinned.
  tests/pending.txt: gprs_tests of the hold tip with each name as its filter, which prints what
  the checks of a pending test report. numeric_A4_skew_columns_7701400149608: reduced optimum
  -4 for -16/3. numeric_A5_skew_huge_parallel_9200500011310: -605 for -608.
  numeric_A5_skew_huge_equations_4300500178824_off_row_rules and _off_propagation: the reduced
  model is infeasible for a model with the optimum -2999999999999995. Of the other milestones:
  numeric_strengthened_planted_22_5039 (M4), 2 for 1; numeric_VS1_planted_11_7124 (M5), status
  infeasible. Each is the reason that the comment of the test gives. Each sibling with the
  suffix _tolerance_share passes, and passes with no assignment of the band (B8): right at the
  default.

Lost optima at the default options (models/; tests/test_numeric_crossing_residue.cpp).
  The exact judgement of gate G4 (B6) has four seeds on which the base reports "infeasible"
  for a model with a point and the hold tip returns a reduced model whose optimum is above
  that of the model. They are three models (huge_equations and huge_parallel draw one):
  models/skew_dense_5500800142434.txt            --skew --columns: 5/3 for 4/3
  models/skew_dense_5500800029457.txt            --skew --columns: 9 for 26/3
  models/skew_huge_equations_5500500189686.txt   --skew-singletons: 14 for 10
  models/judged.txt     each model under judge.py in the standard sets and through subsets of
                        the families (tools/trace_model.py), on the hold tip and in the base.
  At the default options of the hold tip, not only with the options of the seed, the status is
  reduced_to_empty with the higher optimum. With --column-crossing column-tolerance, and in
  the base, the status is infeasible. With the doubleton equations off the result is exact.
  The doubleton rule alone leaves a residue row whose exact side is 0:
  2.9e-11 x0 - 2 x2 + 3 x3 = 1.1e-16 in the first model, 1.5e-11 x1 + 2 x3 - x4 = -2.2e-16 in
  the second, 4.4e-11 x0 + 2^-10 x3 = 1.1e-16 in the third. With bound propagation on top
  crossings_propagation is 1 and the integer column is fixed one unit off (x0 = 1 in the
  postsolved point of the first and the third model, x1 = -1 in the second; the row is then
  off by 2.9e-11, 1.5e-11 and 4.4e-11). Read from the code and from the numbers of the residue
  row, not traced step by step: the candidate of the column from that row is the side over
  the coefficient, 3.8e-6 in the first model; its integer bound is rounded in the units of
  the column, the lower bound up to 1, and the bound from the other side of the same row is
  0. The two cross by a unit of the column and by 2.9e-11 in the row, which under
  column_crossing = row_judges is no verdict (src/rules_propagation.cpp, 60-75 and 183-201):
  the column stays at the bound that was written first, and the value 0, which every point
  of the model has, is cut off. Neither position of the band changes the result, nor
  singleton_rounding, nor rest_error (measured).
  It is what the README of the merge describes for seed 9200500011310 ("a wrong verdict that
  every solver sees became a lost optimum that none sees"), without the band of rounding: the
  switch that does it is column_crossing, whose default the decision moves. By the rule of
  the decision (no result that is wrong by the exact judgement and right in the base) nothing
  is added, since both engines are wrong on these seeds. By what a solver sees the hold tip is
  worse on them. The stored tables of the merge and of the hold have the same on their seeds,
  and neither README names it: --skew-singletons, wrong by the exact judgement, the base
  "lost 3, wrong_infeasible 31", M1 and the hold tip "lost 5", none of them on a seed that is
  right in the base, so at least two of the five are a wrong "infeasible" in the base;
  --skew-kept, the base "lost 2", the hold tip "lost 3": at least one (read from
  results/numeric/m1m3/gates/fuzz/judged.txt and m1m3_hold/gates/fuzz/judged.txt).
  tools/numeric/judge.py calls these results "tol": its reading within the tolerance keeps the
  point of the engine. The catalogue, the planted campaign and unit_tests.py therefore do not
  see this class; the oracle of gprs_fuzz and the exact judge of the campaign do.
  Two of the models are pending tests for M2, each at the default options and with
  column_crossing = column_tolerance (tests/test_numeric_crossing_residue.cpp;
  tools/numeric/models/tests/A5_skew_dense_5500800142434.txt,
  A5_skew_huge_equations_5500500189686.txt).
  With the pin, the lost optima of --skew --columns that the base and the hold tip get right:
  models/skew_default_5500800058686_pin.txt (profiles default and equations draw this model;
  7/3 for -2/3) and models/skew_dense_5500800112592_pin.txt (-11 for -37/3). Not traced.

What was not run.
  Gate G5 (time), anything on a node, with GCC or with CMake. The planted campaign with the
  knobs, and with the pin. The pin through gprs_fuzz on the nine other flag sets. The 193
  wrong engines of check/make_mutants.py that belong neither to the band nor to the hold. The
  boundary models of the two reviews. The unit tests in today's position. HiGHS. The engines
  of M1 and M3 on the planted seeds. unit_tests.py --write (the written test files were not
  written again). The gate runs of the merge and of the hold on their own seeds, but for one
  figure (gates/fuzz_table.txt). The exact judgement of the failures of the assertion build
  (they are the seeds of the release build).
  The limit of three processes: the campaigns ran with three, or with two beside one single
  process of an analysis; short single commands (a table script, a grep) ran beside three at
  a few moments.

Other files.
  gates/judged_wrong_<set>.txt   the lines of exact_judge.py for every seed that is wrong in a
                              position (base, hold, pin), per flag set.
  gates/fuzz_table.txt        ends with the runs and with one figure of the hold reproduced:
                              --skew-singletons on the seeds of the merge's gate (first seed
                              9200500000000), 1,181 oracle failures in the base and 806 on the
                              hold tip, none of them only on the hold tip.
  catalogue/summary.txt       the comparisons of B5, the tables of the base, M1, the merged
                              engine and the hold tip against their stored tables (all equal
                              byte for byte), and the moves of the verdict: the base to the
                              hold tip 78 tol -> exact, 35 WRONG -> exact, 2 exact -> WRONG (A6
                              lost_head and lost_head_b with the row rules off); the merged
                              engine to the hold tip 9 results of the catalogue to WRONG (all
                              of B4 band_chain) and 44 of the critics' models, as the hold
                              says.
  planted/base.totals.tsv, hold.totals.tsv, turned.tsv, planted_<seed>_<model>.txt
                              the totals of B7, the three results, their models.
  planted/base_321.*          the base on seed 321 (finding 1 of A1): the totals as the tool
                              of the hold tip prints them and as the corrected tool does.

tools/       The scripts of this check, as the commit hooks formatted them (ruff, the SPDX
             lines); the runs used copies that differ in that alone. Each has its usage in
             its head. The paths of the scratch directory of the run are in them.
  export_all.sh, build_all.sh, build_ident.sh   the exports and the builds
  merge_diffs.sh, readme_m1m3.py                A1, A4
  tooltest_judge.py, tooltest_campaign.py       A2
  vident.py, ident_dumps.sh, ident_cmp.sh, vrandom.py, ident_random.sh   A3, B5
  catalogue_cmp.sh, verdict_moves.py, make_cmds.py, pool.py   the catalogue, the planted runs
  vfuzz.py, g4.sh, g4_table.py, fuzz_m1_hold.py, vjudge.py, judge_all.sh, judged_table.py   B6
  g3.py, g3_triage.py, trace_model.py, trace_to_model.py   B7, the models
  repin.py, vmutants.sh, own_mutants.py, tests_moves.py   B8
  mutants_compare.py                            the wrong engines against the table of the hold
  chain2.sh, chain3.sh, after_mutants.sh, final_logs.sh, final_check.sh, last.sh, store.sh,
  stored_check.sh                               the order of the runs, the logs as they are
                                                stored, the export check, and the stored
                                                scripts against the copies that ran
                                                (tests/stored_scripts.txt)
