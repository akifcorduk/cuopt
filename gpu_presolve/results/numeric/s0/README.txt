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
