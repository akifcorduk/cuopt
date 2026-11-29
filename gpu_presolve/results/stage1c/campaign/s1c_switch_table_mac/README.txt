The campaign draws the options of simple probing and of the parallel rows
==========================================================================

Note of the review (results/stage1c/campaign/s1c_switch_table_attack/README.txt): this file
is the record of commit 5f4d7f7a5, whose table had 26 values. Three of its nine appended values
are not valid and left the table in commit f65a9e078 (alias_scale_limit_inf,
parallel_drift_share_0, parallel_tolerance_share_0.95): the table has 23 values, --switches
draws the second group otherwise than in the runs below, and --pin still takes the three. Two
statements below are corrected there as well: the model that shows probing_slack inf wrong, and
"probing_balance above 2: the results of 2".

2026-11-29, on the Mac (shared, at most three processes at a time). Engine and tools: commit
5f4d7f7a5 on branch stage1c-switch-table (20f600536 of feat/gpu-presolve plus the table; no
engine source changes), built from a git archive of that commit with build_host_local.sh,
release and assertion build. "The old tool" is gprs_fuzz of commit 20f600536. Nothing ran on a
node, with CMake or with a solver. tools/run_all.sh holds every command.

1. The values
-------------

Nine options had no other value in the table of gprs_fuzz --switches. Their other values, and
what each one is (tools/switch_values.hpp has the same list with the models):

  appended, valid (a limit below its default, which only leaves reductions undone):
    alias_scale_limit_1, probing_balance_0, probing_slack_0, parallel_drift_share_0,
    parallel_tolerance_share_0.5, parallel_side_share_0, parallel_skew_units_0
  appended, valid (above the default; a reason in the header and a pinned campaign):
    alias_scale_limit_inf, parallel_tolerance_share_0.95
  not appended, valid, drawn by variant() on three seeds in eight (unchanged):
    alias_scale_limit 2 and 1e8, probing_balance 2
  not appended, the results of another value:
    probing_balance above 2 (those of 2)
  not appended, not valid (a unit test of the engine holds the model; --pin takes the value):
    probing_slack_inf, parallel_keep_smaller_index, parallel_unequal_sides,
    parallel_tolerance_share_1, parallel_tolerance_share_inf, parallel_skew_units_inf
  not appended, not settled (no generated model reaches them; --pin takes the value):
    probing_slack_1e6, parallel_drift_share_0.5, parallel_drift_share_inf,
    parallel_side_share_0.5, parallel_side_share_inf, parallel_skew_units_4096

2. Old draws
------------

The draw of commit 20f600536 read the length of the table (one value among switch_count on six
seeds in ten), so a plain append would have changed those draws. The table is now append-only
in groups: the first 17 values are drawn as before, and the one seed in ten that they left at
the defaults draws the second group by the same split (six in ten one value, three in ten each
with probability 0.3, one in ten none). On the three seeds in ten that draw each value with
probability 0.3 the later values follow the first 17 in the same stream. --table 17 draws from
the first 17 values alone.

  draws.txt          draw_compare (tools/draw_old.cpp includes gprs_fuzz.cpp of 20f600536 and
                     calls its draw_switches): 12,000,000 seeds in four ranges (from 0, from
                     171,000,000,000, from 2,000,000,000,000 and below 2^64). The draw with
                     --table 17 differs from the old draw on 0 seeds, and the first 17 values of
                     the whole draw differ on 0 seeds. With the whole table of 26: 60.0% of the
                     seeds have one first value alone, 28.7% first and later values, 6.5% one
                     later value alone, 2.5% several later values alone, 1.2% several first
                     values alone, 1.1% no value.
  identity.txt       The old tool with --switches against the new tool with --switches
                     --table 17, and both without --switches, outputs byte for byte, with
                     GPRS_FUZZ_SHOW=5 and GPRS_FUZZ_LIST=1: 32 pairs of runs (no profile option,
                     --singletons, --columns, --probing, --probing --columns, --skew,
                     --skew-singletons, --skew-kept --columns; release with 3,000 seeds per
                     profile, assertion with 1,500; 1,080,000 models per tool). 0 pairs differ.
                     The skew runs give the lines LIST with drawn values (19 of them).
  stored_seeds.txt   The 11 failure lines of the stored node campaign s1c_m1sw_sw1 (engine
                     5611b07df, table of 17). Each seed alone with the old tool, the new tool
                     with --table 17 and the new tool with the whole table: the drawn values
                     equal those of the stored line in all 11, the output with --table 17 is
                     that of the old tool byte for byte in all 11, and the whole table adds
                     later values to 5 of them (the two lines without a value among them). None
                     of the 11 fails today, with either tool (the oracle was repaired since).
  tests.txt          585 tests pass in both builds (578 before; tests/test_oracle_switch_table.cpp
                     has the seven new ones).
  wrong_tables.txt   Nine wrong tables (the draw that reads the whole length, an entry renamed,
                     an entry removed, one group, a value that is the default, ...): each fails
                     one of the new tests.

3. Campaigns
------------

All with GPRS_FUZZ_SHOW=5. Seeds: --switches from 171,000,000,000 (one range of 100,000,000 per
run, log in switches/log.txt), pins from 175,000,000,000 (release) and 176,000,000,000
(assertion), values for measurements from 177,000,000,000, identity from 179,000,000,000.

(a) --switches, the whole table (switches.totals.txt, switches/):

  build      option                     seeds per profile   models
  release    (none)                     2,001,000           30,015,000
  release    --singletons               2,001,000           30,015,000
  release    --columns                  2,001,000           30,015,000
  release    --probing                  2,001,000           30,015,000
  release    --probing --columns        1,002,000           15,030,000
  release    --probing --singletons     1,002,000           15,030,000
  assertion  (none)                       667,000           10,004,985
  assertion  --singletons                 667,000           10,004,985
  assertion  --columns                    667,000           10,004,985
  assertion  --probing                    667,000           10,004,985
  assertion  --probing --columns          334,000            5,009,985
  assertion  --probing --singletons       334,000            5,009,985

  150,120,000 release and 50,039,910 assertion models. 1 oracle failure (release, --columns;
  section 4), 0 structure failures, 0 of 39,999,838 second presolves changed, 0 of 33,673,883
  side results failed, 0 of 18,053,990 accepted presolves reported infeasible, 0 exact points
  rejected. No assertion fired.
  Each of the nine new values ran alone on 1.43 to 1.45 million models and among several drawn
  values on 19.7 million. Results that a value changed, alone: alias_scale_limit_1 4,953,
  alias_scale_limit_inf 498, probing_balance_0 2, probing_slack_0 65, parallel_drift_share_0
  11,968, parallel_tolerance_share_0.5 15,979, parallel_tolerance_share_0.95 1,810,
  parallel_side_share_0 19, parallel_skew_units_0 2. Each of the 17 first values ran alone on
  7.05 to 7.08 million models, as before the append (0.6 / 17 of the seeds).

(b) --pin of each of the nine new values (pins.totals.txt per value, pins.runs.txt per run):
  per value and build one run with --probing over all 15 profiles and ten runs of one profile
  each: parallel, parallel_equations, huge_parallel and parallel_scale without a profile option
  and with --singletons, scale_pair and scale_chain. Release: 300,000 seeds per profile with
  --probing (4,500,000 models) and 450,000 seeds in each of the ten runs (4,500,000):
  9,000,000 models per value. Assertion: a third, 3,000,000 per value.
  81,000,000 release and 27,000,000 assertion models: 0 failures of any verdict. Results that
  the pinned value changed, of 9,000,000 release models: alias_scale_limit_1 39,416,
  alias_scale_limit_inf 4,221, probing_balance_0 83, probing_slack_0 493,
  parallel_drift_share_0 93,461, parallel_tolerance_share_0.5 127,413,
  parallel_tolerance_share_0.95 14,178, parallel_side_share_0 157, parallel_skew_units_0 9.

(c) --pin of each of the twelve values for measurements, release only (pin_only.totals.txt,
  pin_only.runs.txt, pin_only.failures.txt), the runs of (b) at a third of the seeds: 3,000,000
  models per value, 36,000,000 in all.
    parallel_keep_smaller_index   the verdict sides fails on 12,796 results (7,664 of the
                                  150,000 models of the run of scale_pair, by up to 6.25e-3),
                                  and the parallel rows alone report 60,840 models of
                                  scale_chain infeasible that have a point (36,532 of 150,000
                                  in the run of scale_chain). Not valid.
    parallel_unequal_sides        the parallel rows alone report 16,389 models of scale_chain
                                  infeasible that have a point (9,882 of 150,000). Not valid.
    parallel_tolerance_share_1, parallel_tolerance_share_inf
                                  0 failures; 7,583 and 7,545 results changed. The models that
                                  show them wrong (a rounding of 1e-18 at the edge of the
                                  tolerance; a column that is fixed between two merges of rows
                                  of one size) are not drawn by the generator.
    parallel_skew_units_inf       0 failures, 0 results changed. The model that shows it wrong
                                  is a unit test (parallel_skewed_rows_keep_the_optimum).
    probing_slack_inf             0 failures, 0 results changed. The models that show it wrong
                                  are unit tests (columns_probing_review_slack_*).
    probing_slack_1e6, parallel_drift_share_0.5, parallel_drift_share_inf,
    parallel_side_share_0.5, parallel_side_share_inf, parallel_skew_units_4096
                                  0 failures and 0 results changed in 3,000,000 models each:
                                  a campaign cannot judge them. Not settled, not appended.
  repro.txt: single seeds. scale_pair seed 8213200040 with parallel_keep_smaller_index (sides,
  1.6e-3) and at the defaults (passes); scale_chain seed 8213200000 with
  parallel_keep_smaller_index and seed 8214300025 with parallel_unequal_sides (reported
  infeasible with an accepted point) and at the defaults (pass); campaign seed 1000213883241
  (huge_parallel, --columns) with parallel_skew_units_inf: passes today, as at the defaults,
  because its two rows are of unequal size; the lost optimum needs its first row times 3 / 2.

4. The one failure
------------------

Release, --switches --columns: profile parallel_scale, seed 171201584049, variant 9, drawn
values primal_projections, growth_ratio_continuous, growth_ratio_integer_exempt,
zero_cost_whole_row, probing_balance_0, probing_slack_0, parallel_side_share_0: "the reduced
model is infeasible, the base model is optimal" (the structure check passes).
No value causes it (seed_171201584049/triage.txt): the seed fails the same way without
--switches, with --table 17, with each of its seven values pinned alone, in the assertion
build, and with the old tool with and without --switches. It passes with the doubleton
equations or with bound propagation switched off.
The model (seed_171201584049/seed_model.cpp): the doubleton equation of row 2 gives the alias
x0 = -(2 / 3) x3 - 17 / 3 with a rounded scale and offset; substituted into row 0, which is
999999 times a small row, it leaves the row 1.776e-9 <= -999999 x6, that is 999999 * 2^-49
where the exact row has 0. Variant 9 ends the presolve after one round (max_rounds 1), before
the row rules visit that row again; the oracle reads a row with a relative 1e-9 and calls the
reduced model infeasible. With two rounds, or with the default options, the model is reduced
to empty and passes.
This is the known defect B10 of numeric_defects/CATALOGUE.md (AS-441 of the register): a
doubleton alias leaves a side off by 1.78e-9 in a row of scale 1,000,003 (campaign seed
163040003575, there with the row rules switched off by variant 5). This seed is a second model
of it, with the row rules on and the presolve cut after one round.

5. What these runs do not show
------------------------------

- No wrong engine was written that only a new value catches (the rule of AS-348 for an
  appended option); check/make_mutants.py is unchanged.
- The values above a default rest on an argument and on campaigns, not on an exact check: the
  exact scripts of the parallel-row attack are not in the repository.
- The limits of the parallel rows are judged, on the profile scale_chain, in the presolve with
  the parallel rows alone and default options plus the drawn values; the second presolve of
  that profile (parallel_unequal_sides on, no skew limit) takes no drawn value.
- An exploratory run of all 21 candidate values (33,600,000 release models, an uncommitted
  build whose table also held parallel_side_share_0.5) gave the classification above and is
  not stored; (b) and (c) repeat it with the committed tool.
- --probing-wide, the skew options with the new values, a node, CMake, sanitizers: not run.

Files
-----

  README.txt             this file
  draws.txt, identity.txt, stored_seeds.txt, tests.txt, wrong_tables.txt   section 2
  switches/              (a): log.txt, the totals of run_campaign.sh per run (<build>_<kind>.txt)
                         and the output of each process (<build>_<kind>/part.<k>.txt)
  switches.totals.txt    (a): one line per run and one per value; switches.failures.txt
  pins.totals.txt, pins.runs.txt, pins.failures.txt (empty)                 (b)
  pin_only.totals.txt, pin_only.runs.txt, pin_only.failures.txt, repro.txt  (c)
  seed_171201584049/     section 4: run.sh, triage.txt, seed_model.cpp
  tools/                 run_all.sh (every step), run_campaign.sh is tools/run_campaign.sh of the
                         project; pool.sh, make_pin_jobs.py, summarize_runs.py; ident_old_new.sh,
                         stored_seeds.sh, draw_old.cpp, draw_compare.cpp, build_draw_compare.sh;
                         wrong_tables.sh, replace_once.py
