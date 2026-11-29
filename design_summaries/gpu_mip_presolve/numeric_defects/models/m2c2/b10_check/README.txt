tri_m2c2/b10_check: an attempt to refute the classification "catalogue class B10" for four oracle
failures of node campaign m2c2 (profile parallel_scale, --switches, engine of commit afffe2113):
seeds 7100015400985 (no kind flag, variant 5), 7100127812169 (--singletons, variant 9),
7100541412075 (--columns, variant 5), 7100548915655 (--columns, variant 5).
2026-11-29. Everything ran on this Mac. Nothing in the repository was changed (the repository's judge
was copied to repo_judge/ and run from there with python3 -B). No remote node, no `cuopt` command.
Engine binaries: the ready-made builds of the earlier triage
(scratchpad/tri_m2c1_columns/infeasible_reduced/triage/build/<name>, sources of afffe2113), used
read-only: my driver is linked against their libgprs_host.a and tests_oracle.o.
Processes: two background lanes of order scans plus one foreground command (3). Twice the foreground
command was a Python parent waiting on one child (the repository judge; the classification of 232
option sets), next to one or two scan lanes: at most 3 computing processes, 4 with the waiting parent.

RESULT: not refuted. Every link of the B10 chain is shown for each of the four seeds; no second defect
was found behind the residue. Details per seed: out/<seed>.exact_check*.txt and the list below.

Files
  b10_driver.cpp        tri_driver.cpp of the earlier triage plus: run --fix-side (a reduced row's sides replaced,
                        then oracle::check_result on that result, the optimum of the patched reduced model and its
                        postsolved point in hexadecimal doubles), --hex-points, perm (every order of the rows, of the
                        columns, of both, with one option set), opts (the case under the option sets
                        variant(k) + draw_switches(k) of the campaign tool for a range of k)
  build_driver.sh       b10_driver against a build of the earlier triage (release, trace, proto_exact, proto_m6)
  build/<name>/         the drivers; build/oracle2e9: the driver with tests/oracle.cpp compiled with
                        solve_tolerance 2e-9 (oracle2e9/ is a copy of tests, tools, check of afffe2113 with that one
                        constant changed), linked to the unchanged engine library
  exact_check.py        one seed in rational arithmetic (Python fractions; judge/exact.py is the exact LP and branch
                        and bound of the earlier triages): part 1 the alias and every side it shifts, the engine's
                        doubles asserted against the trace build; part 4 the reduced model against the model with
                        the records applied exactly, row by row, bound by bound, cost and offset; part 3 exact solves
                        of the model, of the reduced model as returned and with the residue replaced, the range of
                        every reduced column over both, every fixed record against the model, the oracle's points
  options_matrix.sh     which settings each seed needs (one family the other way, one setting back, defaults plus one)
  scan_factor.sh        the factor of the residue row from 1 to 1e9 at the campaign options and at the defaults
  perm_all.sh           every row order times every column order at the defaults and at the campaign options
  perm_exact128.sh      the same at the campaign options on the exact prototype with GPRS_EXACT=128
  repo_judge/           copies of tools/numeric/judge.py, exact.py, catalogue.py of the repository's working tree (HEAD 7d4c75407)
  models/               <seed>.base.txt (tri_driver gen), <seed>.base_clean.txt (without the comment lines, for
                        --model), <seed>.tagged.txt (gprs_numeric gen, for the repository judge)
  out/                  every output; names below

Commands (from this directory; T = scratchpad/tri_m2c1_columns/infeasible_reduced/triage)
  T/build/release/tri_driver run --seed S parallel_scale [flag] --draw S --write-reduced out/S.reduced.txt --write-model out/S.model.txt > out/S.run.txt
  GPRS_TRACE=1 T/build/trace/tri_driver run --seed S parallel_scale [flag] --draw S --quiet 2> out/S.trace.txt
  T/build/release/gprs_fuzz S 1 --switches [flag] --profile parallel_scale          (out/fuzz_runs.txt; also without --switches)
  ./build_driver.sh release ; ./build_driver.sh trace ; ./build_driver.sh proto_exact
  build/release/b10_driver run --seed S parallel_scale [flag] --draw S --hex-points --fix-side <row> <lo> <hi> ... > out/S.patched_one.run.txt  (patched_all: every residue)
  python3 exact_check.py S <row>:<lo>:<hi> ... > out/S.exact_check.txt     (PATCHED=patched_all ... > out/S.exact_check_all.txt)
  ./options_matrix.sh > out/options_matrix.txt ; ./scan_factor.sh > out/scan_factor.txt
  ./perm_all.sh (out/perm_both.S.defaults.txt, .campaign.txt) ; ./perm_exact128.sh (out/perm_both.S.campaign.exact128.txt)
  build/release/b10_driver opts --seed S parallel_scale [flag] --opts-range 7300000000000 200000   (out/opts_sweep.txt; also build/proto_exact with GPRS_EXACT=0 and 128)
  python3 -B repo_judge/judge.py model scratchpad/s0_verify/build2/release/gprs_numeric models/S.tagged.txt --own "O campaign switches@23 S"   (out/repo_judge.txt)
  build/oracle2e9/b10_driver run --seed S parallel_scale [flag] --draw S --quiet     (out/oracle_2e-9.txt)
  GPRS_EXACT=128 T/build/proto_exact/tri_driver ... ; GPRS_M6_SKETCH=1 T/build/proto_m6/tri_driver ...   (out/prototypes.txt, out/proto_exact128_diff.txt)

Results in short (each from the file named)
  reproduction          all four fail with the campaign's message; my driver's report equals the orchestrator's file byte
                        for byte; each fails without the drawn value as well (gprs_fuzz: "switches models 1 differ 0");
                        the structure check of the campaign tool fails nothing (out/fuzz_runs.txt)
  the alias (part 1)    7100015400985: x4 = fl(1/3) x2 + fl(28/3), row 1 (factor 1000003): 28000084 -> -1000003 * 2^-49
                        7100127812169: x3 = fl(2/3) x6 + fl(25/3), row 1 (factor 999999): 24999975 -> -999999 * 2^-49
                        7100541412075: x1 = -x3 + fl(29/3), row 1 (factor 999999, <=): -28999971 -> -999999 * 2^-49;
                                       row 0 (factor 64) 2^-43, later rounded to 0 by row tightening; row 4 (factor
                                       999999, >=) -5999994 + 2^-29, the harmless side
                        7100548915655: x1 = fl(-2/3) x4 + fl(-26/3), rows 2, 3, 4 (factors 1, 999999, 16):
                                       2^-49, -999999 * 2^-49, 2^-45
                        every exact side is 0 (row 4 of 7100541412075: -5999994); the residue is
                        -a * (offset_double - offset_exact) with offset_double - offset_exact = +-2^-49 / 3 and a = 3 * factor;
                        the failing residue is exactly factor * 2^-49 in all four, 1/563 of the tolerance 1e-6
  why the row stays     variant 5 (three seeds): the row rules are off; with --on row_rules the oracle passes (trace:
                        round 2 row_rules deletes the row). 7100015400985 also needs the parallel rows off.
                        variant 9 (7100127812169): max_rounds 1 and max_cascade_passes 1; with --max-rounds 2 the singleton
                        row rule fixes x6 = 0 and deletes the row. All four pass at the defaults (out/options_matrix.txt)
  the residue alone     with the failing side replaced by 0 the oracle passes on every seed (PATCHED ORACLE: ok); exact:
                        the patched reduced optimum is the model's optimum (7100015400985: 2^-50 below it, the rounding
                        of the cost 7/3 and of the offset -80/3), the exact model optimum crushed has violation 0, the
                        postsolved optimum has the model's objective to 2^-49 and violates the scaled row by
                        factor * 2^-49 at most (the nearest double to 25/3, 29/3, 26/3). 7100548915655 needs its two
                        other residues (2^-49, 2^-45, inside the oracle's 1e-9) replaced as well to be exactly feasible.
                        The oracle with solve_tolerance 2e-9 passes all four with the residue in place.
                        The reduced model of the exact prototype (GPRS_EXACT=128) differs from the engine's in the
                        residue sides only; the records are equal (out/proto_exact128_diff.txt)
  second defect         none found. Part 4 of exact_check: no row has other columns or coefficients than the exact
                        one, no bound differs from the model's except x2 of 7100015400985 ([1,3] -> [2,3], the exact
                        range), costs and offsets are the exact ones or their nearest doubles.
                        7100541412075 (bound 1e20): nothing reads it at the campaign options (propagation off), the
                        bound and its row are unchanged. 7100548915655 (bound -3e19): x2 is fixed at its own bound by
                        dual fixing; reduced row 0 has the side -9e19 where the exact one is -9e19 - 15 (the nearest
                        double; the row is redundant by 9e19); no bound, coefficient or cost is off; offset 0 exact
  orders                defaults, rows x columns: 1,440 / 967,680 / 3,628,800 / 4,838,400 orders, 0 failures each.
                        campaign options: 720 of 1,440; all 967,680; all 3,628,800; 2,419,200 of 4,838,400 fail, every
                        one with the same message; on the exact prototype with GPRS_EXACT=128: 0 failures in every order.
                        7100015400985 fails when the edge row comes before the factor row (every column order);
                        7100548915655 fails in every row order and in 20,160 of 40,320 column orders
                        (out/perm_campaign_rows_cols.txt)
  option sets           200,000 option sets of the campaign tool per model: 691 / 8,940 / 4,855 / 9,172 failures, all
                        with the same message; with GPRS_EXACT=128: 0 / 0 / 0 / 232, and all 232 are the catalogue's
                        third way (x1 fixed at fl(-1 + fl(-23/3)), no alias record) with a residue of
                        2 * 999999 * 2^-49 = 3.55e-9 (out/opts_sweep.txt, out/7100548915655.exact128_failing_k.txt)
  factor                the residue is factor * 2^-49 for every factor; the oracle fails from 562,950 on
                        (out/scan_factor.txt)
  repository judge      default: exact; campaign options: WRONG "reduced model infeasible, the model relaxed by 1e-6 has
                        a point" on all four, the verdict that the stored table has for B10's own seed (out/repo_judge.txt)

Other failing option sets of the same models (out/other_failing_sets.txt, out/options_matrix.txt): defaults + row
rules off (7100127812169, 7100541412075, 7100548915655), defaults + row rules off + parallel rows off (7100015400985),
defaults + max_rounds 1 + max_cascade_passes 1 (7100127812169): the same residue row each. Defaults + max_rounds 1 +
propagation off on 7100548915655: the third way of the catalogue (the child x1 fixed at fl(-1 + fl(-23/3)) =
-0x1.1555555555556p+3, 2/3 of 2^-49 below -26/3), residue 999999 * 2^-48 = 3.5527e-9 = 2 * factor * 2^-49
(out/7100548915655.maxrounds1_noprop.trace.txt; with both residues replaced the oracle passes).

Not checked: see the structured answer of this task (not_checked).
