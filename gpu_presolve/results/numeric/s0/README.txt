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
             build: 781 tests, 0 failed, 73 pending.
  model_tests.tsv           one line per test of the two written files with the models (170:
                            142 of the catalogue, 28 of the critics' models): milestone and
                            catalogue id of a pending test, the model, the options, the
                            checks, the exact outcome (exact.py), what the engine does today
                            and which check fails (tools/numeric/unit_tests.py --table). 71
                            are pending: M1 20, M2 30, M3 5, M4 9, M5 4, M6 3. Two more are
                            written by hand (D2 for M6, the scan of S4 for M2).
  numeric_tests.txt         gprs_tests numeric_ of the release build: every numeric test, a
                            pending one with the reports of its checks, which is the wrong
                            value that it sees today. The assertion build prints the same
                            lines. For each of the 170 tests the checks that fail in the C++
                            test are those that the judge of tools/numeric names in
                            model_tests.tsv, and no test disagrees with exact.py on the exact
                            outcome of its model.
  pending_mechanism.txt     the pending mechanism of tests/harness.hpp on a four-line program:
                            a pending test that fails does not fail the run, one that passes
                            does, and a run that names tests prints what a pending test sees.
