Milestone S0 of the numerical repair (base, judge, offset pair): the measurements.
Design: design_summaries/gpu_mip_presolve/numeric_defects/design/REPAIR_DESIGN.md.
Tools: gpu_presolve/tools/numeric (README.md there). Everything here ran on the Mac (Apple
clang, build_host_local.sh), at most 3 processes. "The tip" is the engine of this branch:
20f600536 plus the offset pair of S0, which changes no reduction.

catalogue/   The exact judge on the 83 models of the catalogue (873 results) and on the 46
             models of the critics (462 results).
  tip.txt, tip.tsv          the tip, release build; the assertion build gives the same table.
                            exact 517, tol 206, WRONG 150; at the defaults 44, 23, 16.
  repro_897d43eb0.tsv       the table of the reproduction step of the design round (engine of
                            897d43eb0: exact 491, tol 208, WRONG 174; at the defaults 40, 23,
                            20), written again by the judge of this directory from the driver
                            binary of that step; its text is that step's out/release.txt line
                            by line.
  diff_897d43eb0_tip.txt    64 results differ, 33 of them in the verdict, in six models:
                            A5 seed 20000017657 (8 sets: infeasible, now the optimum 11),
                            A6 lost_head (4: -8, now -10), A6 lost_head_b (1, row rules off),
                            side_off_5923523 (7: infeasible, now within the tolerance),
                            probe2 (4: 0, now -2), a_side3000 (9: -12582911, now -12582912).
                            The 31 other lines keep their verdict: 15 with another reduced
                            model (lost_head, lost_head_b, side_chain, probe2), 16 without
                            the note of a crushed point.
  diff_897d43eb0_tip_skew_limit_off.txt
                            the tip with --parallel-skew-units inf against 897d43eb0: 16
                            results differ, none in the verdict. They are the 16 seeds of
                            class C2 whose crushed point cost 1 to 12 more in the reduced
                            model: with the offset pair it costs the same.
  diff_897d43eb0_tip_skew_limit_off_offset_dropped.txt
                            the tip with --parallel-skew-units inf --offset-low dropped
                            against 897d43eb0: no line differs.
             So every difference between the two tables has one of two causes: the limit
             parallel_skew_units = 64 (all 33 verdicts, all of them better), and the offset
             pair (16 notes).
  critics_tip.txt, .tsv     the models of the critics at the tip: exact 94, tol 149, WRONG
                            219; at the defaults 6, 16, 24.
  How to write them again:
    python3 tools/numeric/judge.py catalogue B/gprs_numeric out/tip
    python3 tools/numeric/judge.py catalogue B/gprs_numeric out/x --flags "--parallel-skew-units inf"
    python3 tools/numeric/judge.py catalogue B/gprs_numeric out/critics --critics
    python3 tools/numeric/judge.py compare results/numeric/s0/catalogue/tip.tsv out/tip.tsv

planted/     The baseline of the planted-class campaign at the tip: 100,000 models of the
             generator of the validity critique (no knob), default options, exact judge
             (tools/numeric/campaign.py). Seeds 11 and 12 with 10,000 models, 21 to 24 with
             20,000 each. Release and assertion build give the same files.
  totals.tsv                per seed and summed: exact 61,476, tol 24,950, WRONG 13,573, one
                            result not judged (node limit of the exact solver); points off by
                            more than 1e-6: 1,634 (974 up to 1e-4, 660 above); "infeasible"
                            for a model with every row within 1e-6: 7,657 (verdict_hard) and
                            4,249 more whose relaxed reading has a point (verdict_soft).
                            Seed 11 alone: 6,168 / 2,479 / 1,353, 161 points off, 766 hard
                            verdicts: the figures of the synthesis for 897d43eb0.
  seed_<s>.json             the totals of a seed
  seed_<s>.wrong.tsv        one line per wrong result: index of the model, kinds, status,
                            worst row and bound violation of a postsolved point
  seed_<s>.verdicts.txt     one letter per model, 100 per line: e exact, t tol, W wrong,
                            n not judged
             The driver binary of the reproduction step (engine of 897d43eb0) gives the same
             six pairs of files byte for byte: the skew limit changes none of the 100,000
             results, and the generator and the judge are those of the design round.
planted_knobs/  One run with the eight knobs: seed 41, 20,000 models, each knob planted with
             probability 0.25 (--knobs k1=0.25,...,k8=0.25), default options, release build.
             totals.tsv has one line per knob: the models it was planted in and their
             verdicts. A first figure for the classes that the knobs plant; no gate reads it.
  How to write them again (B = a build directory; 10,000 models take about 8 seconds):
    python3 tools/numeric/campaign.py run B/gprs_numeric 11 10000 out/planted
    python3 tools/numeric/campaign.py total out/planted
    python3 tools/numeric/campaign.py show 11 6069      one model as a model file

tests/       The unit tests of the models (tests/test_numeric_*.cpp), release and assertion
             build, after the review of S0 (review/): 784 tests, 0 failed, 74 pending
             (M1 21, M2 31, M3 5, M4 9, M5 4, M6 4). Before the review: 781 and 73.
  model_tests.tsv           one line per test of the two written files with the models (170:
                            142 of the catalogue, 28 of the critics' models): milestone and
                            catalogue id of a pending test, the model, the options, the
                            checks, the exact outcome (exact.py), what the engine does today
                            and which check fails (tools/numeric/unit_tests.py --table). 71
                            are pending: M1 20, M2 30, M3 5, M4 9, M5 4, M6 3. Three more are
                            written by hand (D2 for M6, the scan of S4 for M2, the singleton
                            row with an integer bound of 3e19 for M1).
  numeric_tests.txt         gprs_tests numeric_ of the release build: every numeric test, a
                            pending one with the reports of its checks, which is the wrong
                            value that it sees today. The assertion build prints the same
                            lines. For each of the 170 tests the checks that fail in the C++
                            test are those that the judge of tools/numeric names in
                            model_tests.tsv, and no test disagrees with exact.py on the exact
                            outcome of its model. A test of an optimum reports two lines
                            where the optimum is off: the reduced optimum and the objective
                            of its postsolved point.
  pending_mechanism.txt     the pending mechanism of tests/harness.hpp on small programs: a
                            pending test that fails does not fail the run; one that passes,
                            one whose milestone is mistyped or empty and one that fails at a
                            requirement do; a run that names tests prints what a pending test
                            sees; the run counts the pending tests per milestone.

review/      The attack on S0 (README.txt there): the expected values recomputed with
             another solver, the judge of the round against the moved one, the generator
             against the round's, hand repairs of five defects, models of the offset pair,
             identity, campaign and wrong engines again, and what the attack changed.

gates/       The gates of S0, run on the Mac with at most 3 processes.
  identity_240_and_17.txt   G1. tools/run_engine.py --set all --reps 1 --jobs 3 on the 240
                            benchmark dumps (testbed/benchmark240.json) and on the 17 local
                            dumps, default options and --primal-only, release build: the
                            engine of 20f600536, the branch with --offset-low dropped and the
                            branch as it is (returned); then tools/compare_runs.py.
                            Dropped against 20f600536: 0 of 240 and 0 of 17 instances differ,
                            in both modes. Returned against 20f600536: the same. The report
                            has two new fields: "objective_offset" (high and low), which
                            run_engine.py now copies and compare_runs.py compares where both
                            runs have it, and "offset_low" in "options". Returned against
                            dropped differs in the low part alone: it is not zero on 18 of the
                            240 at the defaults (13 in primal-only mode) and on 1 of the 17
                            (unitcal_7), 3.5e-18 to 5.7e-8, the rounding of a sum of terms
                            that are no integers.
  c2_seeds_gprs_fuzz.txt    the 17 campaign seeds of class C2 through gprs_fuzz: the branch
                            passes all 17 in the release and in the assertion build, without
                            the allowance offset_rounding. For comparison: the tool of
                            20f600536 (with the allowance) passes all 17, the tool of
                            897d43eb0 (no allowance, no pair) fails all 17, each with the
                            message of the campaign. With offset_low dropped the oracle of the
                            branch fails 16 of them again (tests/test_numeric_seeds.cpp); the
                            17th, seed 2000441508493, lost nothing: its failure was the
                            oracle's own sum.
  campaign/                 tools/run_campaign.sh with 3 processes, GPRS_FUZZ_SHOW=5, gprs_fuzz
                            of the branch: 3,000,015 models per flag set in the release build
                            and 1,000,035 in the assertion build, flag sets none, --columns,
                            --singletons, --probing --switches (log.txt has the first seed of
                            each): 16,000,200 models, 0 oracle failures, 0 structure
                            failures, 0 of 3,272,415 second presolves of a fixed point
                            changed.
  campaign_huge_profiles/   more than the gate asks: the three profiles in which the seeds of
                            C2 were found (open_ends, huge_parallel, huge_equations), each
                            without a flag and with --singletons, --columns and --switches,
                            20,000,000 models per run, release build, 2 processes: 240,000,000
                            models, 0 oracle failures, 0 structure failures, 0 of 28,686,128
                            second presolves changed. Nothing that the removed allowance hid.
  wrong_engines.txt         the seven wrong engines of S0 (check/make_mutants.py, ol_*), each
                            as a release build of the library and the tests: the totals of
                            gprs_tests and the tests that fail. ol_dropped, ol_sign and
                            ol_always fail 24 tests each (16 of the 17 C2 seeds under the
                            oracle, the two models of huge_knob, five of tests/
                            test_numeric_offset.cpp, oracle_offset_of_the_reduced_model_is_a_
                            pair), ol_state_lo 1, ol_fixed_col 22, ol_alias 2,
                            ol_free_singleton 1. No pending test changes in any of them.
             Not stored: tools/run_ident.sh of the branch against the library of 20f600536
             on 480,000 random models (plain, --singletons, --columns, --probing; default
             and primal-only; 4,000 seeds per profile from 4400000000), with --set
             offset_low=1 on the side of the branch and without: no line differs.

tools/       The scripts that the runs of this directory were made with.
  identity_s0.sh            gates/identity_240_and_17.txt
  campaign_s0.sh, campaign_huge.sh   gates/campaign, gates/campaign_huge_profiles
  c2_seeds.sh               gates/c2_seeds_gprs_fuzz.txt
  run_mutants.sh            gates/wrong_engines.txt: each wrong engine as a release build of
                            the library and the tests
  run_planted.sh, run_knobs.sh   planted/ (the six seeds through several drivers) and each
                            knob alone against no knob
  pending_demo.sh, pending_demo.cpp   tests/pending_mechanism.txt
  check_reasons.py          the checks that fail in the C++ tests against those that the
                            judge names (tests/model_tests.tsv, tests/numeric_tests.txt)
  s4_scan.py                S4 at 200 offsets under the judge: 125 leave a row off
  export_catalogue.py, export_critics.py   the model files of tools/numeric/models from the
                            files of the design round; they ran once
