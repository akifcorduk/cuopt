Review of the appended switch table
===================================

2026-11-29, on the Mac (shared, at most three processes at a time). Reviewed: branch
stage1c-switch-table, commits 5f4d7f7a5 (the table of 26 values, the draw, the tests) and
d223b0419 (its campaign, results/stage1c/campaign/s1c_switch_table_mac). Branch of the review:
review-stage1c-switch-table. No engine source changed (git diff of src and include against
20f600536 is empty). Nothing ran on a node, with CMake, with a sanitizer or with a solver.
tools/ holds every script; "exact" below is rational arithmetic on the models as the doubles
they are made of (tools/exact_judge.py, with the solver of
results/stage1c/attack_extreme_seeds/tools/classify.py).

1. What the review changed
--------------------------

Three of the nine appended values have a model that the engine gets right at the defaults and
wrong with the value. They left the table (commit f65a9e078): it has 23 values, the 17 old
ones and alias_scale_limit_1, probing_balance_0, probing_slack_0,
parallel_tolerance_share_0.5, parallel_side_share_0, parallel_skew_units_0. The three are in
pinned_only_values (--pin takes them, --switches never draws them), each with a test in
tests/test_oracle_switch_table.cpp and its model named in tools/switch_values.hpp.

  alias_scale_limit_inf
      The scale of an alias is the range of its column, one rounded difference of two bounds.
      The reason given for the value (the size test of the offset bounds the scale) does not
      hold: that test bounds a bound times the largest coefficient of the column.
      models/scale_range_2p36.txt: 2^26 p + 2^-10 x + 2^-26 y1 + 2^-29 y2 = 2^25, x in
      [-(2^35 - 2^-18), 2^35 - 2^-16]. With the value the row is taken, the range rounds up by
      2^-18, and the one point of the result has x = -2^35, 3.8147e-6 below its lower bound
      (exact; 1.2207e-4 with bounds of 2^40, scale_range_2p41). At the default the row is left
      for the scale and the point is exact. Simple probing alone does it.
      Generated models: none without --probing-wide (the pinned runs of the implementer are
      clean). With --probing-wide the value adds 11 oracle failures in 13.5 million models to
      the 174 of the defaults; 8 of them are wrong by the exact judgement (a relaxed optimum;
      seed 330000026116, profile bounded_continuous: 9,999,983 becomes -26), through the row
      rules on a row that the alias gave a coefficient of 1e7 (wide.added.txt).
  parallel_tolerance_share_0.95
      models/share_stack_91, 92, 94: the model stack_c of the catalogue (B6) with its crossing
      between 0.9 and 0.95 of the tolerance. At the default the pair is left and the one point
      of the result is 9.2e-7 off the second row; with the value the pair is closed, simple
      probing takes the kept row with its gap of 9.5e-7, and the point is 1.87e-6 off (exact).
      It is the class B6 of the catalogue, which the default has for the crossings that it
      closes (share_stack_85 and 89: 1.80e-6 and 1.84e-6 at the default); the value opens it
      for a band that the default keeps closed. With the parallel rows alone the value passes
      every model here and every pinned run (profile scale_chain draws such crossings).
  parallel_drift_share_0
      Catalogue model reg1 (A4; results/stage1c/attack_extreme_seeds/part5): optimum -1, with
      the value 4. Also the model of campaign seed 20000211590 of that directory: -10 becomes
      -5. The value makes the parallel rows leave every pair that is no multiple as stored;
      the doubleton equations take it and read what the substitution leaves as exact.
      Generated models: none without the skew options (the pinned runs of the implementer are
      clean). With them, 13.5 million models in six option sets: the value adds 425 oracle
      failures to the 2,620 of the defaults; 406 are the right answer for the skewed model
      (which the oracle judges by its base model), 19 are wrong by the exact judgement (17
      report a model infeasible that has a point, 2 lose an optimum), where the defaults are
      right. The defaults have 68 wrong results of that kind in the same runs. All 19 fail the
      same way at the defaults with the parallel rows switched off, and none fails with the
      value and the doubleton equations switched off
      (skew.drift_without_parallel_rows.txt): the defect is the engine's (class A of the
      catalogue), and the value opens a path to it that the default closes.

The header of tools/switch_values.hpp no longer says that a limit below its default is valid
because it only leaves reductions undone: what its rule leaves goes to the other rules.
Two more corrections there, of values that were left out for a reason that was not right:
  probing_slack inf      the model named for it, (4e7 + 100) p + 100 x1 + 100 x2 = 4e7 + 100,
                         is right with the value: the forcing test leaves that row since its
                         repair (models/slack_bigterm.txt; the test
                         columns_probing_review_slack_is_measured_in_the_other_rows asserts
                         it). The model that shows the value wrong is the second one of that
                         review, with the fixed terms of 1e19: optimum -1, with the value 0
                         (models/slack_errterm.txt).
  parallel_skew_units 4096   classed "not settled"; it is not valid: the models a_side64,
                         a_side68 and a_side3000 of the catalogue are right at the default and
                         lose an optimum with it (models_runs/catalogue_left_out.txt).
  probing_balance above 2    "the results of 2" holds only where no budget ends a call: 62 of
                         1,300,000 generated models with probing rows differ with inf, 2 with
                         1e4, none with 10, every one on option variant 8 (the tiny budgets),
                         none fails the oracle (balance_check.txt). Left out rightly.

The six values that stay: no wrong result that a value adds in any run of the review (sections 3,
4 and 7; three oracle failures more with the skew options, each right for the model that the
presolve got), and no model of section 5 is worse with one of them.
Not left out wrongly, as far as the review can tell: no value outside the table was found that
is valid and changes a generated result.

Reading of "valid" (the task names two: right on every generated model; no model that passes
at the defaults and fails with the value). The review took the second, as the task does for
the values it names (the shares at inf by a constructed model). By the first alone,
alias_scale_limit_inf and parallel_tolerance_share_0.95 could stay (no generated model of a
campaign fails; --probing-wide is "not part of a campaign"), and parallel_drift_share_0 could
not (the skew options draw its models). The table is append-only: a value left out can be
appended later, an entry cannot be removed.

2. Old draws
------------

old_draws.txt (tools/old_draws.sh, tools/draw_check.cpp: the draw of commit 20f600536 and the
draw of the tree in one program, the old one compiled from tools/gprs_fuzz.cpp of that commit;
no code shared with the comparison of the implementer), with the table of 23:
  - 14,000,000 own seeds in six ranges (from 0; 320,000,000,000; 2,000,000,000,000;
    1,000,213,000,000; the last 2,000,000 below 2^64 and on; 987,654,321,987): the old draw
    against --table 17 differs on 0 seeds, no value behind the 17 is drawn with --table 17,
    the options after the draw are equal on every seed; the old draw against the first 17 of
    the whole-table draw differs on 0 seeds.
  - the stored failure lines of s1c_m1sw_sw1 (node campaign with --switches): 11 lines, 10
    distinct pairs of a seed and its drawn names; the old code, --table 17 and the first 17 of
    the whole table give the names of the line in all 10. The whole table adds later values on
    5 of them.
  - the stored failure lines of s1c_m1_big1 (node campaign without --switches, so no stored
    draw): 16 seeds; old and new draw agree on all 16.
  - the two seeds with --switches of results/stage1c/integrate_triage/part5/merge_seeds.txt:
    as stored.
  - --pin: each of the 17 old names is at its index, found by name, and sets the options as
    the old setter does (default options and those of variant() of 1,000 seeds).
identity.txt (tools/identity.sh): the tool of 20f600536 against the tool of f65a9e078, output
byte for byte with GPRS_FUZZ_SHOW=5 and GPRS_FUZZ_LIST=1, seeds from 360,000,000,000, 3,000
per profile in the release build and 1,000 in the assertion build. Per build: 9 option sets
without --switches, the same 9 with --switches against --switches --table 17, and --pin of each
of the 17 old names (--columns; the new tool with --table 17, since its line "switches" lists
the table it is given). 70 pairs, 0 differ.
With the table of 23, of the 14,000,000 seeds: each first value alone on 3.53% as before, each
later value alone on 1.15% and drawn on 10.9%; 1.36% draw nothing.
What changes against commit 5f4d7f7a5: the draw of the second group (it has 6 values, not 9),
so a seed of s1c_switch_table_mac does not draw the later values that its run drew. Its first
17 values are the same. Those runs can be repeated with the tool of commit 5f4d7f7a5 or, value
by value, with --pin.

3. The values pinned, with the skew options and with --probing-wide (release)
-----------------------------------------------------------------------------

tools/run_attack.sh, steps skew and wide. Every option set at the defaults and with each of
the nine values of commit 5f4d7f7a5 pinned, on the same seeds, GPRS_FUZZ_LIST=1; binaries of
commit d223b0419 (--pin does not read the table). A failure of a pinned run that the run at
the defaults has on the same profile and seed is not the value's; the others are judged
exactly, at the defaults and with the value (tools/compare_pins.py, tools/triage_added.sh).

  skew   six sets (--skew; --skew-singletons; --skew-kept; --skew --columns; --skew-kept
         --columns; --skew-singletons --probing), seeds from 320,000,000,000 (set k at
         + k * 1e9), 150,000 per profile: 2,250,000 models per run, 60 runs, 135,000,000
         models. skew.totals.txt (one line per run), skew.defaults.txt (the 2,620 oracle
         failures of the runs at the defaults, each judged exactly: 68 wrong for the model
         that the presolve got, 1 not classified, the others right for it), skew.added.txt
         (the 432 that a value adds, judged at the defaults and with the value),
         skew.removed.txt, skew.classes.txt.
           parallel_drift_share_0           adds 425, of them 19 wrong (section 1)
           alias_scale_limit_inf            adds 4, none wrong
           alias_scale_limit_1              adds 2, none wrong; 25 of the defaults pass
           probing_balance_0                adds 1, not wrong
           the other five values            add none
         No structure failure, no second presolve of a fixed point changed, no side point and
         no accepted point failed in any of the 60 runs.
  wide   three sets (--probing-wide; with --columns; with --singletons), seeds from
         330,000,000,000, 300,000 per profile: 4,500,000 models per run, 30 runs, 135,000,000
         models. wide.totals.txt, wide.defaults.txt (174 oracle failures at the defaults, 133
         of them wrong by the exact judgement: the cases of --probing-wide are no part of a
         campaign), wide.added.txt, wide.removed.txt, wide.classes.txt.
           alias_scale_limit_inf            adds 11, of them 8 wrong; structure failures 68
                                            for the 58 of the defaults
           alias_scale_limit_1              adds none; 3 of the defaults pass
           the other seven values           add none
A failure line of a pinned run that is not in *.added.txt or *.removed.txt is the line of the
run at the defaults on the same seed, which *.defaults.txt holds: they are not stored twice.
*.other_verdicts.txt would hold the lines SECOND, SIDES, ACCEPTED and STRUCTURE-ONLY: there are
none.

4. --switches with the table of 23 (release and assertion build)
-----------------------------------------------------------------

tools/run_attack.sh, step switches; binaries of commit f65a9e078; switches/ (log.txt, the
totals of run_campaign.sh per run, switches.totals.txt, switches.failures.txt).

  build      option                     first seed        seeds per profile   models
  release    (none)                     350,000,000,000   600,000              9,000,000
  release    --singletons               351,000,000,000   600,000              9,000,000
  release    --columns                  352,000,000,000   600,000              9,000,000
  release    --probing                  353,000,000,000   600,000              9,000,000
  release    --probing --columns        354,000,000,000   600,000              9,000,000
  release    --probing --singletons     355,000,000,000   600,000              9,000,000
  assertion  the same six               356,000,000,000 to 361,000,000,000
                                                          200,000              3,000,000 each

54,000,000 release and 18,000,000 assertion models: no oracle failure, no structure failure, no
second presolve of a fixed point changed, no side point failed, no accepted presolve reported
infeasible, no assertion (switches.failures.txt is empty; every run exits with 0). Each of the
six later values ran alone on 618,000 to 628,000 release models and among several on 5.24 to
5.26 million; each of the 17 first values alone on 1.89 to 1.92 million.

5. The models of the catalogue and own models, under every value
----------------------------------------------------------------

tools/run_models.sh. models_runs/catalogue_appended.txt: the 78 model files of
numeric_defects/models, of results/stage1c/attack_extreme_seeds and of
results/bench240/s1c_m2_merged_attack (commit fcf572dae), each at the defaults and with each of
the nine values of commit 5f4d7f7a5: 2 results that a value makes worse, both
parallel_drift_share_0 (reg1; the model of seed 20000211590).
models_runs/catalogue_left_out.txt: the same under the twelve values for measurements of that
commit: 10 results worse, all with parallel_skew_units inf or 4096 (a_side64, a_side68,
a_side3000 with both; lost_head, lost_head_model, probe2 and the model of seed 20000017657
with inf).
models_runs/own_models.txt: the 23 models of models/ (tools/make_models.py) under all 21
values, with all rules, with the parallel rows alone, and with the parallel rows and the
singleton columns alone. Worse with a value: scale_range_2p36 and 2p41 with
alias_scale_limit_inf; share_stack_91, 92 and 94 with parallel_tolerance_share 0.95, and
share_stack_91 to 96 with 1 and inf (with all rules; not with the parallel rows alone);
slack_errterm with probing_slack_inf; keep_larger with parallel_keep_smaller_index (side
points off by 1.5625e-3, with the parallel rows and the singleton columns alone). The models
share_pair and share_fixed (two rows of one size alone, and next to fixed terms that leave the
kept row) are worse with no value. What is judged:
the exact outcome of the model and of the reduced model, the verdict of the oracle, the
structure check, the side points of the campaign tool, and for a reduced model without columns
its one point postsolved, in rational arithmetic. A model whose result has columns is not
judged at postsolved points beyond the side points.

6. The values that were left out, with the skew options (release)
-----------------------------------------------------------------

tools/run_attack.sh, step skew_out; binaries of commit f65a9e078. Three of the skew sets
(--skew-singletons; --skew-kept --columns; --skew-singletons --probing), seeds from
370,000,000,000, 50,000 per profile: 750,000 models per run, at the defaults and with each of
the twelve values for measurements of commit 5f4d7f7a5: 39 runs, 29,250,000 models.
skew_out.totals.txt, skew_out.added.txt, skew_out.classes.txt.
  parallel_keep_smaller_index   side points fail on 7,650 results (worst 6.25e-3), and the
                                parallel rows alone report 36,296 presolves infeasible for a
                                model with an accepted point: not valid, as reported
  parallel_unequal_sides        9,790 presolves reported infeasible with an accepted point: not
                                valid, as reported (and 2 oracle failures added, each right
                                for the model that the presolve got)
  parallel_drift_share_0.5, parallel_side_share_0.5 and inf, parallel_skew_units_4096,
  probing_slack_1e6 and inf     0 of 2,250,000 results change: no generated model reaches
                                them, with the skew options either
  parallel_drift_share_inf      24 of 2,250,000 results change, no failure added
  parallel_skew_units_inf       2,646 results change; 1 oracle failure added, right for the
                                model that the presolve got. The models that show it wrong are
                                those of section 5.
  parallel_tolerance_share_1 and inf   4,626 results change each, no failure added

7. The values pinned in the assertion build
-------------------------------------------

tools/run_attack.sh, step pins_assert; assertion build of commit f65a9e078. The six skew sets
and the three sets with --probing-wide, seeds from 340,000,000,000, 20,000 per profile:
300,000 models per run, at the defaults and with each of the nine values of commit 5f4d7f7a5:
90 runs, 27,000,000 models. pins_assert.totals.txt, pins_assert.added.txt,
pins_assert.classes.txt. No assertion fired (every run ends with the exit code of its
failures, 1). parallel_drift_share_0 adds 45 oracle failures in the six skew sets, 3 of them
wrong by the exact judgement (a model reported infeasible that has a point); the other eight
values add none, in any of the nine sets.

8. What these runs do not show
------------------------------

- No exact check of the six values that stay beyond the models of section 5 and the failures of
  sections 3 and 7; no wrong engine was written that only one of them catches (AS-348).
- The pinned runs without the skew options and without --probing-wide are those of the
  implementer (s1c_switch_table_mac, 12 million models per value); the review did not repeat
  them. Its own runs of the values without those options are the 72 million models of
  section 4, where the six values are drawn.
- Builds and tests: 585 tests pass in both builds at commit d223b0419, 588 at commit f65a9e078
  and with the sources of the last commit of the review (three new tests; the header of
  tools/switch_values.hpp changed in its comment only after f65a9e078).
- The exact judgement reads "within the tolerance" as: the outcomes of a model lie between that
  of the model with every row and bound relaxed by 1e-6 and that of the model as it is. A
  result inside that range counts as right; an engine that is wrong by less is not seen.
- parallel_drift_share has no value in the table now, and parallel_tolerance_share none above
  its default: both wait for the repair of the classes A and B6 or for a decision to draw the
  values anyway.
- The script tools/run_attack.sh was edited while its step switches ran; the shell then stopped
  on a syntax error after the last of the twelve runs. All twelve runs had ended with exit 0
  (switches/log.txt).
