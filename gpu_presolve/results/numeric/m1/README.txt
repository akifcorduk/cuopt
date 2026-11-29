Milestone M1 of the numerical repair ("columns exact, no state"): the measurements.
Design: design_summaries/gpu_mip_presolve/numeric_defects/design/REPAIR_DESIGN.md (milestone
M1; rules R1 and R3; functions F3, F5 and F12). Tools: gpu_presolve/tools/numeric (README.md
there) and tools/ of this directory. Everything here ran on the Mac (Apple clang,
build_host_local.sh), release build unless a line says otherwise, at most 3 processes.
"The base" is the engine of 2f83cdca4 (milestone S0 on the option table of 23), "the branch"
the engine of this commit. "Today's position" is the branch with its three new switches at
the values of the base: --singleton-rounding column --column-crossing column-tolerance
--rest-error with-own-term.

The switches (include/gprs/rules.hpp has the rules):
  singleton_rounding = row         the integer bound of a singleton row is rounded with the
                                   slack max(4 rounding units of the bound, min(feas,
                                   feas / |a|)), and the row stays next to the bound when the
                                   rounding of its term is above a tenth of the tolerance
  column_crossing = row_judges     a bound that crosses the opposite bound of its column: the
                                   column goes to that bound and the row decides in its own
                                   units; bound propagation and the bounds that become
                                   explicit give the verdict themselves only where the
                                   tolerance of the column and of the row both call it
  rest_error = rest_only           the error bound of an activity less one term is that of the
                                   rest, summed by itself, when the own term is the largest
The counters that say where the new positions did something the base does not do
(numeric_stats_t: row_unit_bounds, rows_kept, crossings_row, crossings_propagation,
crossings_explicit, rest_sums) are in every result; they are 0 in today's position.
Tests: 806 in both builds, 0 failed, 55 pending (M2 30, M3 5, M4 9, M5 4, M6 6, M1b 1). The
base has 794 tests and 74 pending, 21 of them of M1.

gates/       Gates G1, G2 and G4 of the design, the wrong engines and the oracle's allowance.
  identity_240_and_17.txt   G1 and G2 on the dump files (tools/identity_m1.sh). The 240
                            benchmark dumps and the 17 local dumps, default options and
                            primal-only mode. Today's position against the base: 0 of 240
                            and 0 of 17 instances differ in any compared field (status,
                            sizes, hash, offset pair, rounds, rebuilds, fixed point,
                            findings, calls, work, records, removals), in both modes. The
                            branch as it is against the base: the same, 0 of 240 and 0 of
                            17; fixed points 234 of 240 (default) and 233 (primal-only), 17
                            of 17; reduced nonzeros of the 240: 100,393,441 in both. All six
                            counters are 0 on all 257 instances in both modes: on these
                            instances the three switches change nothing.
                            G1 on random models: tools/run_ident.sh, today's position
                            against the base, 480,000 models (15 profiles times 4,000 seeds
                            from 5100000000, plain and with --singletons, --columns and
                            --probing, default and primal-only mode): 0 lines differ.
  rest_sum_floor.txt        Why the rest is summed alone only when the error bound of the
                            activity is above tol.zero * tol.feasibility: without that floor
                            the rule of the design fires 4,508,535 times on the 240 for a
                            candidate that is exactly 0 (its rounding is 0, so every error
                            bound is above it) and bound propagation does 6.4% more work;
                            with it 0 times. Measured on the first form of the milestone;
                            the lines of the rule did not change after it.
  wrong_engines.txt         21 wrong engines (check/make_mutants.py: 16 new ones for the
                            milestone, 5 older ones whose text anchors moved), each as a
                            release build with the 806 tests of the tree
                            (tools/run_mutants.sh): every one fails at least one named
                            test. All 186 wrong engines of the file find their anchors.
  campaign/                 G4 (tools/campaign_m1.sh, campaign_compare.py): gprs_fuzz,
                            3,000,000 models per flag set, the same seeds for the base and
                            the branch, GPRS_FUZZ_LIST=1. compare.txt has it per flag set.
                            Oracle failures base -> branch: none 0 -> 0, --columns 0 -> 0,
                            --singletons 0 -> 0, --probing --switches 0 -> 0, --skew
                            102 -> 78, --skew-singletons 1,191 -> 843, --skew-kept 87 -> 72,
                            --probing-wide 47 -> 0 (and 24 structure failures of the base
                            -> 0). No seed fails in the branch alone; every failure of the
                            branch is one of the base. 0 structure failures and 0 second
                            presolves that change a fixed point in the branch, in all eight
                            sets. Findings per family: at least 99.59% of the base's in
                            every set, except simple probing under --skew-kept, 327 -> 323:
                            findings_skew_kept_simple_probing.txt (tools/findings_bisect.py)
                            names the two seeds (profile huge_equations, 6100600144142 and
                            6100600165251, 2 findings each in the base); both have the
                            counter rows_kept at 1, a singleton row that stays next to its
                            bound.
  c1_seeds.txt              The 13 campaign seeds of class C1 (tools/c1_seeds.sh) through
                            four tools: the branch and the base, each with the oracle as it
                            is and without its allowance slack_in_objective
                            (tools/build_no_allowance.sh). Without the allowance the base
                            fails 13 of 13 and the branch 1 of 13: profile
                            bounded_continuous, seed 1000427998608, --singletons, variant 8
                            (the reduced optimum is 1.999999997781327, the base optimum 2).
  c1_13th_seed.txt          That seed, measured: what is wrong, which milestone it belongs
                            to (M1b of the design's additions), and a hand form of that
                            repair (tools/hand_refresh.sh) with which 13 of 13 pass without
                            the allowance.
  campaign_huge_no_allowance/
                            The profiles with huge bounds without the allowance
                            (tools/campaign_huge_m1.sh): open_ends, huge_parallel and
                            huge_equations, each plain and with --singletons, --columns and
                            --switches, 20,000,000 models per run, 240,000,000 in all:
                            0 oracle failures, 0 structure failures, 0 of 28,676,818 second
                            presolves of a fixed point changed (summary.txt,
                            tools/campaign_huge_summary.py). The run of huge_equations
                            without a flag was done twice: a second call of the script had
                            started over its files; log.txt says so.
             The allowance stays in tests/oracle.cpp: one of the 13 seeds needs it, and its
             cause is not one that this milestone repairs (c1_13th_seed.txt).

catalogue/   The catalogue under the exact judge (tools/catalogue_m1.sh; 83 models, 873
             results; the models of the critics, 46 models, 462 results).
  m1.txt, m1.tsv            the branch: exact 628, tol 128, WRONG 117; at the defaults 58,
                            13, 12. The base (results/numeric/s0/catalogue/tip.tsv): 517,
                            206, 150; at the defaults 44, 23, 16. Today's position gives the
                            table of the base line by line (0 of 873 results differ).
  diff_s0_m1.txt
                            every result that changes against the base: 78 tol -> exact,
                            35 WRONG -> exact, 2 exact -> WRONG, 23 with the same verdict
                            and another line. The two that get worse: A6 lost_head and
                            A6 lost_head_b with the row rules off. With rest_error at
                            rest_only the bounds are no longer 25,000 units out, the models
                            reduce further, and a row without an entry that is 1.95e-14
                            off, which the row rules would delete, stays in the reduced
                            model (class B10; the empty-row rule at extraction of milestone
                            M6). A hand form of that rule (tools/hand_empty_rows.sh) makes
                            both exact; it changes 24 results of the catalogue, 8 of them
                            in the verdict (4 better, 3 from exact to WRONG, 1 from exact to
                            tol), so it is no part of this milestone. The two results are
                            pending tests of M6 (numeric_A6_lost_head_off_row_rules,
                            numeric_A6_lost_head_b_off_row_rules).
  critics_m1.txt, .tsv, diff_s0_m1_critics.txt
                            the models of the critics: exact 106, tol 167, WRONG 189 (the
                            base: 94, 149, 219); 12 WRONG -> exact, 18 WRONG -> tol, none
                            worse.
  summary.txt               all of it, and the catalogue with each switch alone in its new
                            position and alone in today's: singleton_rounding alone 543 /
                            206 / 124, column_crossing alone 526 / 206 / 141, rest_error
                            alone 593 / 128 / 152.

planted/     Gate G3: the planted-class campaign under the exact judge
             (tools/numeric/campaign.py; tools/planted_run.sh, planted_compare.py,
             planted_points.py, planted_regressed.py, planted_s0.sh).
  plain_1000000_sets.txt, plain_1000000_totals.tsv
                            The branch on 1,000,000 models without a knob (seeds 1001 to
                            1050, 20,000 each), at the default options, in primal-only mode
                            and with each of the eight families off in turn: 10,000,000
                            results. At the default options: exact 631,584, tol 280,252,
                            WRONG 88,163, 1 not judged; 681 models with a point off by more
                            than 1e-6 (263 of them by more than 1e-4).
                            The counters over the 10,000,000 results: row_unit_bounds
                            195,442, rows_kept 7,911, crossings_row 1,213,668,
                            crossings_propagation 254,806, crossings_explicit 152,852,
                            rest_sums 0 (these models have no bound that a rest sum needs;
                            knob k8 fires it, below).
  base_plain_500000_sets.txt, base_plain_500000_totals.tsv, plain_500000_against_base.txt
                            The base on the first 25 of those seeds (500,000 models, the
                            same ten option sets) and the comparison model by model
                            (tools/planted_compare.py). At the default options the base has
                            WRONG 67,053 and the branch 44,125; models with a point off:
                            8,285 and 331; "infeasible" for a model with every row within
                            1e-6 (verdict_hard): 37,004 and 21,819. Results that are wrong
                            in the base and right in the branch: 22,928 at the default
                            options, 12,641 to 30,957 in the other sets.
                            Results that are right in the base and wrong in the branch: 0
                            in nine of the ten sets, 10 with bound propagation off.
  regressed_plain.txt, models/
                            Those 10 (tools/planted_regressed.py), with each switch alone
                            in today's position: all 10 are verdicts ("infeasible" where
                            the model relaxed by 1e-6 has a point), and all 10 are right
                            with singleton_rounding at column and with no other switch
                            moved. With bound propagation and one more family off
                            (judge.py model --own "O x off propagation,<family>"): 6 are
                            right without row tightening (seeds 1002 #13162, 1007 #4363 and
                            #15979, 1010 #8832, 1014 #14693, 1017 #1372; read for the first
                            and the third: tightening has scaled the row by 1000 and
                            rounded its side, and the slack of the singleton row is a
                            tolerance in the units of the scaled row),
                            2 without the doubleton rule (1018 #3997, 1020 #10083; in
                            #3997 the singleton row holds an alias, and the point of the
                            relaxed model has the equation of that alias 4e-7 off), 2 stay
                            wrong (1024 #800 and #6458; in #6458 dual fixing has fixed a
                            column at its bound, and the point of the relaxed model has
                            that column 3e-7 beyond it). In the base the tolerance of 1e-6
                            in the units of the column covered each of these.
  plain_1000000_points.txt  The 681 models with a point off at the default options, by the
                            families without which the point is not off
                            (tools/planted_points.py). Of the 331 such models in the first
                            25 seeds, 325 are off in the base as well, by the same amount;
                            6 are not (the base returns a wrong "infeasible" for them): 4
                            are off by 1e-6 and its rounding (the largest: 1.00003e-6), and
                            2 by an alias (seed 1016 #389 by 3.3e-6, 1022 #14023 by 9e-4;
                            traced for the second: the bound of the aliased column is
                            transferred to an integer root with the tolerance of the
                            column, which the alias batch of M2 repairs). Two of the 325
                            that were traced (seeds 1003 #12791 and 1019 #10790, both off
                            by 0.15) do not pass a rule that this milestone changes: bound
                            propagation rounds an integer bound with the tolerance of the
                            column (propagation_rounding, which stays), and a row that was
                            redundant for the bounds, and deleted, is then missed by a
                            value that an alias gives.
  s0_baseline.txt, regressed_s0.txt, regressed_s0_knobs.txt
                            The stored baseline of milestone S0 through the branch
                            (tools/planted_s0.sh), default options. Six seeds without a
                            knob, 100,000 models: WRONG 13,573 -> 8,898, points off
                            1,634 -> 55, verdict_hard 7,657 -> 4,515; wrong in the base and
                            right now 4,676; right in the base and wrong now: 1 (seed 23
                            #14097, a verdict, right with singleton_rounding at column: the
                            singleton row now gives x0 <= 3 where the base gave 4, and
                            bound propagation then rounds x1 >= 1.002 up to 2 with the
                            tolerance of the column, for a row with the coefficient 1e-4
                            that x1 = 1 leaves 2e-7 off).
                            Seed 41 with the eight knobs at 0.25, 20,000 models: WRONG
                            5,033 -> 4,020, points off 685 -> 267; wrong in the base and
                            right now 1,022; right in the base and wrong now: 9, all with
                            column_crossing as the switch: models that are infeasible, a
                            point off in the branch. In the two that were traced (#3990,
                            #11604) the base calls the model infeasible for a crossing
                            that is within the tolerance of its row, and the branch goes
                            past it. 8 of the 9 have knob k4 (crossing sides and an integer
                            alias) and a point off by 1.08e-6 to 1.54e-6: the start step
                            closes the crossing sides of a row and row tightening rounds
                            the same row to an integer, two takes on one row (traced for
                            #3990). 1 (#11604, 7e-3) has a fixed term of 2.6e14 in a row
                            without a free entry, which the empty-row test reads as one
                            double (ulp 0.03).
                            The counters of seed 41 by knob: k1 fires row_unit_bounds (430
                            results), crossings_row (1,145), crossings_propagation (131),
                            crossings_explicit (3) and rows_kept (3); k8 fires rest_sums
                            (1,710 results, the only source of it).
  baseline/, baseline_knobs/
                            The per-model verdicts of the branch on the seeds of the stored
                            baseline (the files of results/numeric/s0/planted and
                            planted_knobs, written by the branch): what a later milestone
                            compares with, model by model (tools/planted_compare.py).
  knobs_40000_sets.txt, knobs_40000_totals.tsv, knobs_40000_against_base.txt,
  regressed_knobs.txt       The eight knobs at 0.25 in the ten option sets: seeds 2001 and
                            2002, 40,000 models, 400,000 results, the base and the branch.
                            At the default options: WRONG 9,975 -> 7,967, models with a
                            point off 1,327 -> 545, verdict_hard 6,149 -> 4,912; wrong in
                            the base and right now 2,026 (1,279 to 2,866 in the other
                            sets). Counters of the branch: row_unit_bounds 14,072,
                            rows_kept 356, crossings_row 61,509, crossings_propagation
                            10,628, crossings_explicit 6,751, rest_sums 35,234 (32,431
                            results, every one in a model with knob k8).
                            Right in the base and wrong now: 155 results in 26 models (18
                            at the default options, 0 with the row rules off, 10 to 20 in
                            the other sets), each judged again with one switch in today's
                            position (regressed_knobs.txt): 118 results in 18 models with
                            knob k4 (crossing sides and an integer alias), a point off by
                            1.03e-6 to 1.77e-6, switch column_crossing; 25 results in 3
                            models with knob k5 (a fixed term or a large side), a point off
                            by 2.6e-6 to 2.6e-5, switch column_crossing (traced for seed
                            2002 #19256: the base calls a crossing infeasible that is
                            3e-7 in the units of its row, the branch goes past it, and the
                            empty-row test then reads a row with a fixed term of 1.8e11 as
                            one double and misses 1.17e-5); 12 results in 5 models with
                            knob k5, verdicts, switch singleton_rounding.
  What the gate asks and what was measured:
    - at least 1,000,000 models at the default options and with every family off in turn:
      1,000,000 without a knob and 40,000 with the knobs, ten option sets each.
    - no model that the base gets right turns wrong: not met. Without a knob: 0 at the
      default options in 500,000 models, 1 in the 100,000 of the stored baseline, and 10
      in 500,000 with bound propagation off. With the knobs: 9 in 20,000 (stored baseline)
      and 18 in 40,000 at the default options. Every one of them was judged again with one
      switch moved back. The verdicts (11 results without a knob, 12 with the knobs) go
      with singleton_rounding: a bound that the column tolerance used to forgive is now
      cut, and the model relaxed by 1e-6 has a point through a tolerance that the row does
      not see (in the cases that were looked at: a scaled row of row tightening, the
      equation of an alias, the bound of a fixed column, the integer rounding of bound
      propagation). The points (9 and 143 results with the knobs, none without) go with
      column_crossing: in the three that were traced the base calls the model infeasible
      for a crossing that is within the tolerance of its row, which is the defect that the
      switch repairs, and past it a defect of a later milestone shows (two takes on one
      row; a fixed term that a double cannot hold).
    - no point off by more than the tolerance from a family the milestone touches: at the
      default options 8,285 -> 331 models in 500,000; 325 of the 331 are off in the base
      by the same amount. What was traced of them passes bound propagation's rounding in
      the units of the column and the alias transfer, not a rule that M1 changed.
    - every guard counter fired at least 100 times: yes for the five of singleton_rounding
      and column_crossing without a knob (the smallest: rows_kept 7,911); rest_sums 0
      without a knob and 35,234 with knob k8.
    - the knobs fire the guards: k1 the five, k8 rest_sums (s0_baseline.txt, by knob).

trace_m2c1_row_factor_1e9.txt
             The finding "reduced row 0 >= 1" of the minimal model of campaign seed
             7000069906455 with a row factor of 1e9 and the row rules off, traced: row
             tightening rounds the side of an integer row whose rounding an alias
             substitution wrote (1.79e-6 at a factor of 1e9); wrong under the contract; not
             covered by M1; pending tests with milestone M2.

tools/       The scripts that wrote the files above. Each has its usage in its head.
  identity_m1.sh, identity_summary.py, work_compare.py, write_identity.sh
                                         gates/identity_240_and_17.txt, rest_sum_floor.txt
  run_mutants.sh                         gates/wrong_engines.txt
  campaign_m1.sh, campaign_compare.py, findings_bisect.py
                                         gates/campaign
  build_no_allowance.sh, c1_seeds.sh, campaign_huge_m1.sh, campaign_huge_summary.py
                                         the oracle's allowance
  hand_refresh.sh, hand_empty_rows.sh    two hand repairs in a scratch copy, for a
                                         measurement: what M1b and M6 of the design would
                                         close (gates/c1_13th_seed.txt; catalogue above)
  catalogue_m1.sh, catalogue_changes.py  catalogue/
  planted_run.sh, planted_compare.py, planted_sets.py, planted_points.py,
  planted_regressed.py, planted_s0.sh, planted_show.sh, planted_letters.py
                                         planted/

review/      The review of the milestone (branch review-numeric-m1; README.txt there): the
             gates again on other seeds from exports of the two commits, 1,033 boundary
             models, the triage of every planted result that turns wrong, and eight more
             wrong engines. It changes no engine source. It adds tests for four guards that
             a wrong engine passed (a lower bound that keeps its singleton row, the floor
             of the rest sum, the verdict on a recorded upper bound, the rest of a maximum
             activity): 808 tests, 55 pending.
