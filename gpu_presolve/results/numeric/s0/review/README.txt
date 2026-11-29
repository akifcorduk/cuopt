The attack on milestone S0 of the numerical repair (branch review-numeric-s0 on numeric-s0
f7f851699): what was run, with the files. Everything ran on the Mac (Apple clang,
build_host_local.sh), at most 3 processes; nothing on a node, no CMake, no GCC.
"The round" is the design round of the repair (design_summaries/gpu_mip_presolve/
numeric_defects/design/material, and its scratch directory numeric_design where the material
copy lacks a file: the driver binary rp_driver_release, the stored reports, the prototypes'
judge reports).

WHAT THE ATTACK FOUND AND CHANGED (each with a test; no rule of the engine changed)
1. Three written tests asked for more than the repair of their defect gives, so that their
   milestone could not have enabled them:
   - numeric_B4_band_chain asked for the exact optimum -1. With the band repaired by hand the
     engine gives -2 with the row 1.5e-7 off and no bound off, which is within the tolerance
     (y >= 1.5e-7 read as y = 0; the judge: tol; band_chain5 is that case today). The design
     asks for "no bound off". Now: feasible, points.
   - numeric_B1_alias_both_orders_second asked for no status infeasible. The design: with the
     alias part of M2 the kept row is 5e-3 beyond its side and the row rules say infeasible
     until M5. Now: points (the test with only the doubleton family keeps the status).
   - numeric_B9_tiny_830892 and _four asked for no status infeasible; the design asks for no
     point off with three families. With the transfer patch of the round they are infeasible
     by status and pass only without that check. Now: points.
   hand_repairs.txt shows all four green with the repair of their milestone.
2. The judge called a result exact whose reduced optimum is right and whose postsolved optimal
   point is not optimal. The wrong engine obj_fix_bound (the offset of a fixed column taken at
   its lower bound) turned 18 results of the catalogue from WRONG to exact and made 11 pending
   tests pass (A1 in every option set). judge.py and expect_reduced_optimum now read the
   objective of the postsolved optimal point. No stored verdict changes (judges.txt; the
   120,000 planted models give the same files). Tests: numeric_exact_judge_reads_the_
   objective_of_the_postsolved_point, tools/numeric/judge_selftest.py.
3. The pending mechanism let a pending test fail for another reason than its defect and let
   a mistyped milestone through. Now a pending test fails the run when it fails at a
   requirement (GPRS_REQUIRE, the stated outcome of its model) or names no milestone M1 to M7;
   the run prints the pending tests per milestone. ../tests/pending_mechanism.txt; test
   numeric_pending_milestones_and_requirements.
4. numeric_exact_judge reset the failure count behind its own checks, so that none of them
   could fail the test (seen when the count of its reports changed and the test still
   passed). The count is taken off before the checks now.
5. A model that the catalogue does not have: the integer bound of a singleton row at 3e19 is
   moved outward by 4 rounding units of its size, which are three doubles (12288); the row
   leaves, dual fixing takes the column there, and the optimum -10 comes back as -36874 with
   a point 12288 beyond the row. Default options, also on 897d43eb0; the oracle of the
   campaign fails it. Pending test numeric_B2_singleton_row_integer_bound_of_3e19 (M1),
   model tools/numeric/models/tests/B2_singleton_row_bound_3e19.txt.
6. The label of a k3 model said "decimal" where one stage has no decimal coefficient.

THE FILES
expected_values.txt       every expected value of the 170 written tests, recomputed from the
                          models as the test files hold them with a solver of the reviewer
                          (tools/myexact.py: tableau simplex with Bland's rule in rationals,
                          branch and bound; and, for 68 of the 102 models, every integer
                          assignment of the box with the rest as an LP). 169 agree to the
                          last digit. The one that differs is meant to: A2 decimal_c in one
                          batch states -3, the value as written; as doubles the model has 0.
judges.txt                the judge of the round and the moved judge on the same results:
                          873 verdicts, 0 differ, on the branch's driver and on the round's.
generator.txt             seed 11: 12,000 draws equal, the 2,456 models that the round stored
                          equal at their index, the 1,353 wrong results of the engine equal in
                          kind and status; with knobs, a model without a planted structure is
                          the model without knobs.
knob_models.txt           20 models of each knob with the property the knob names, checked.
offset_models.txt         eleven models where the low part matters (a product that is no
                          double, forty and two hundred small terms next to a huge one, an
                          alias with the offset 1e20, offsets that cancel), reduced optimum
                          against the exact optimum, with the pair and with the low part
                          dropped. The pair is exact to the rounding of the low part itself
                          (4.5e-15, and 4.7e-12 after two hundred inexact terms next to 1e21).
                          The last model is the one of point 5.
hand_repairs.txt          five hand repairs in scratch copies of the engine, one per
                          milestone M1, M2, M3, M4, M6: 20 pending tests turn green.
pending_tests_on_prototypes.txt   the checks of every pending catalogue test on the stored
                          judge reports of the round's prototypes.
stored_seeds_*.txt        the 51 stored campaign seeds through gprs_fuzz: the branch (0 fail,
                          both builds), the tools of 897d43eb0 (48 fail) and 20f600536 (0),
                          and the branch with the low part dropped (the 16 C2 seeds fail with
                          the campaign's message).
campaign/                 16,000,200 models, seeds 7700000000000 on: 0 oracle failures, 0
                          structure failures, 0 second presolves of a fixed point changed.
identity_240_and_17.txt   G1 again with builds of the reviewer (tools/identity_attack.sh): 0 of
                          240 and 0 of 17 differ from 20f600536 in either position of
                          offset_low, both modes.
wrong_engines_old_base_against_s0.txt   15 older wrong engines against the tests of 20f600536
                          and of S0: every test that fails there fails here; none is pending.
wrong_engines_final_tests.txt   the seven wrong engines of S0 and four older ones against the
                          tests of this commit.
tools/                    the scripts of the above.
