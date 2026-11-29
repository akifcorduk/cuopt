tri_m2c2/new_seed/verify: independent, adversarial check of the triage of ONE oracle failure of node
campaign m2c2: profile parallel_scale, seed 7100182910335, --singletons --switches, variant 5.
2026-11-29. Everything ran on this Mac; no node, no `cuopt` command. Nothing in the repository
/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve was changed (read only; the judge of
tools/numeric was run from there with python3 -B and wrote only into out/ here).
Processes: at most 3 at a time (builds with xargs -P 3; runs 2 engine processes next to one script).
The triage's scripts were not rerun; its model files were read and three of them were fed to the own
tools (min_3col, reduced_seed_options, two judge models d_cont_*).

MAIN RESULT IN SHORT
  The chain, the residue formula, the settings and the judge's verdict of the triage hold (own trace, own
  exact recomputation, own drivers). Its statement about the DEFAULT options does not: the residue of the
  subtraction gives wrong results with every family on, in every row and column order:
    models/v_default_min_dyadic.txt    presolve says "infeasible", the model has a point   (judge: WRONG)
    models/v_default_min_decimal.txt   the same with the coefficients 0.999                 (judge: WRONG)
    models/v_default_min_lost.txt      reduced optimum 0, exact optimum -1                  (judge: tol, diff 1)
    models/v_default_obj_A2_13885.txt  all data integers, in the oracle class: reduced optimum
                                       -2.0000000025724418 for -2; the campaign's oracle fails it (judge: tol)
  The first three need integer singleton columns with coefficients that row tightening scales (k/512,
  three decimals): the residue (1e-9 to 1e-8 in the row) times that scale passes 1e-6. With the shift
  computed exactly (own control, and the triage's candidate A) all four are right.
  Candidate B (zero by rounding) leaves three of the four; A2 leaves residues of 1e-30; C and C2 (empty-row
  rule at extraction) turn 7 results of the catalogue and of the critics' models from exact to WRONG.

FILES
  src/gpu_presolve          git archive of afffe2113 (src, include, tests, tools, check)
  vsrc/gpu_presolve         the same with the OWN instrumentation and the OWN control (mk_vsrc.py):
                              VTRACE=1  every family call, the state after each call with a finding, the arithmetic of
                                        compare / core_drift / subtract / shifted_side / move_fixed_terms (stderr)
                              VSHIFT=1  CONTROL: the side shift of a subtraction from the cross products
                                        (side * E.first - rhs * T.first) / E.first, numerator as a pair
                              VCOUNT=1  at exit: subtractions that shifted a side, how many sides differ from the
                                        control, the largest difference in row units and in column units
                            without a variable = the engine: gprs_fuzz of it gives the same output as the campaign's
                            release build on 300,000 models (out/equal/)
  hand/gpu_presolve         afffe2113 + the triage's proto/hand.diff (its candidates A, A2, B, C, C2), rebuilt here
  tip/, tip_hand/           git archive of 033fca305 (the tip; gprs_numeric for the repository's judge), and the
                            same with hand.diff (applies cleanly)
  build/v, build/hand, build/tip, build/tip_hand     vbuild.sh of the four trees (+ vdrv, vbatch, gprs_numeric)
  vbuild.sh vcc.sh vbuild_drv.sh   own build scripts (release flags of the campaign, 3 compilers at a time)
  vdrv.cpp                  own driver: a campaign seed or a model file with option edits; `rate` mode
  vbatch.cpp                own batch tool: one model per input line, engine + oracle, reduced model dumped
  vexact.py                 own exact judge (Fractions) for the attack models: exact optimum of the model and of the
                            reduced model, also with sides relaxed by 1e-6
  vexact_chain.py           the chain of the seed in rationals and in replayed double arithmetic -> out/vexact_chain.txt
  vformula.py               the residue formula on 100,000 random models (other factors, sides, shapes, fixed columns)
  vformula_scan.py          the formula alone over every s0 for s1 = 999999, 1000003, 4166666
  vsettings_seed.sh         which setting is needed (own matrix) -> out/settings_seed.txt
  vperms.py                 row and column orders -> out/perms.txt
  vprototypes.sh, vproto_bits.sh   the prototypes of the design round (ready-made builds, read-only) on the seed, on
                            min3 and on the default-option failures -> out/prototypes.txt, out/proto_bits.txt
  vattack.py                own attack at the DEFAULT options: families A (integer singleton coefficients, scaled with
                            the row or not), B (singleton coefficients that row tightening scales), D (three and four
                            parallel rows), E2 (equation targets with two integer singleton columns)
  vclassify.py, vjudge_attack.py, vjudge_outputs.py   engine against control / candidates on the attack files, judged
                            by the campaign's oracle and by vexact.py
  vmin_default.py, vscan_default.py   hand-style minimal models at the default options; the size at which they fail
  vcandidates.sh            the triage's candidates on the seed, min3 (seven option sets) and the default failures
  vfuzz.sh, vfuzz_table.py  gprs_fuzz of build/hand, 15 profiles x 200,000 own seeds (9810000000000), plain and
                            --singletons, engine and five candidates -> out/fuzz/, out/fuzz_table.txt
  vcatalogue.sh             the 83 catalogue and 46 critics models through the repository's judge, tip against each
                            candidate -> out/catalogue/ (verdict_changes.txt)
  vrate.sh                  own rate runs -> rate/
  vtagged.py, vextract.py   model file conversions
  models/                   v_min3.txt (minimal model, scaled), v_min3_factors_3_7.txt, the default-option failures
                            v_default_*.txt (each with a .nocomment.txt copy for the earlier triage's driver)
  judge_models/             the same in the judge's tagged form; out/judge/ the judge's outputs
  attack/                   inputs (*.in), outputs and classifications of the attack families
  out/                      seed.run.txt, seed.vtrace.txt, vexact_chain.txt, settings_seed.txt, formula*.txt, perms.txt,
                            candidates.txt, prototypes.txt, proto_bits.txt, attack_candidates_*.txt, attack_vcount.txt,
                            min_default.txt, scan_default.txt, fuzz_table.txt, catalogue/, judge/, equal/

COMMANDS (from this directory)
  python3 mk_vsrc.py src/gpu_presolve vsrc/gpu_presolve && ./vbuild.sh $PWD/vsrc/gpu_presolve build/v
  ./vbuild_drv.sh vdrv.cpp $PWD/vsrc/gpu_presolve build/v build/v/vdrv   (the same for vbatch.cpp)
  build/v/vdrv seed 7100182910335 parallel_scale --singletons --draw 7100182910335 --dump
  VTRACE=1 build/v/vdrv seed 7100182910335 parallel_scale --singletons --draw 7100182910335 2> out/seed.vtrace.txt
  python3 vexact_chain.py; python3 vformula.py build/v/vbatch 40000; python3 vformula_scan.py
  ./vsettings_seed.sh; python3 vperms.py build/v/vbatch build/v/vdrv
  build/v/vdrv model models/v_default_min_dyadic.txt            (default options: status infeasible)
  VSHIFT=1 build/v/vdrv model models/v_default_min_dyadic.txt   (control: reduced_to_empty, oracle ok)
  python3 vattack.py B 100000 2 > attack/B.s2.in; python3 vjudge_attack.py build/v/vbatch attack/B.s2.in attack/B.s2j
  ./vcandidates.sh; ./vfuzz.sh; python3 vfuzz_table.py; ./vcatalogue.sh; ./vrate.sh

RESULTS (every number is in the named file)
  chain            out/seed.vtrace.txt (own trace) and out/vexact_chain.txt (own rationals): every line number, double and
                   exact value of the triage's chain is reproduced; factor -0x1.0c6f8ba2f9812p-1, new side
                   -681819/562949953421312 = -1.2111538438830394e-09, r1: 2.3100926282559192e-15.
  formula          out/formula.txt: 100,000 random models, 23,070 subtractions; all 14,169 sides whose exact value is 0
                   equal -(fl(f) - f) * rhs to the last bit and are within 2^-53 |f * rhs| (largest 5.43e-9); where the
                   exact side is not 0 the kept side is side - fl(f) * rhs rounded once (20,910 sides).
                   out/formula_scan.txt: first s0 500007 / 500002 / 520840 for s1 = 999999 / 1000003 / 4166666.
                   out/formula_limits.txt: 4166666 subtracts, 4166667 does not; |f| > 1 does not; f = 1/2 leaves 0.
  settings         out/settings_seed.txt, out/perms.txt: as the triage says, with one correction: with the row rules off
                   alone (tightening and propagation on) the seed and min3 fail too (propagation empties the row first).
  DEFAULT OPTIONS  refuted. out/min_default.txt, out/scan_default.txt, out/judge/v_default_*.txt, out/perms.txt (all 48
                   orders), attack/*.classified.txt, out/attack_candidates_*.txt:
                   family A (integer data), 70,404 models: 26 results with the optimum off by up to 2.6e-9 (5 fail the
                   campaign's oracle); family D, 53,390 models: 22 (2 fail the oracle); family E2: none;
                   family B (singleton coefficients k/64 to k/1024), 70,678 models: 657 "infeasible" for a model with a
                   point, 196 lost optima (reduced optimum worse by 1 to 3), 834 reduced models infeasible in exact
                   terms; with the exact shift (control): 0, 0 and 1. The repository's judge on a sample of 20 of
                   them: 12 of 12 WRONG, 8 of 8 tol with a difference of 1 to 3 (attack/judge_sample/).
  judge            out/judge/seed.txt, v_min3.txt, v_min3_factors_3_7.txt: the triage's verdicts hold.
  class            no alias in the stack; no catalogue entry names the factor of a subtraction.
  candidates       out/candidates.txt, out/judge/candidates.txt, out/formula_candidates.txt, out/fuzz_table.txt,
                   out/catalogue/verdict_changes.txt:
                   A   closes everything, the default failures included; kept side = the exact side rounded once on
                       14,675 of 14,675 sides; fuzz 6,000,000 models: failures 0, tightening findings -6
                   A2  as A on the seed and the default models; leaves 301 of 6,034 exact-zero sides not zero (up to 4e-25)
                   B   closes the seed forms; leaves v_default_min_lost and v_default_obj_A2_13885 (exact side not 0), and
                       457 of 657 "infeasible" and 156 of 196 lost optima of attack family B
                   C   closes only the empty-row forms; catalogue: 3 results exact -> WRONG, critics: 4
                   C2  closes the failing-option forms, not the default failures; 679 / 817 changed fixed points per
                       3,000,000 models; the same 7 results exact -> WRONG
  prototypes       out/prototypes.txt: none closes the seed or min3. out/proto_bits.txt: bit 16 of the exact prototype
                   (row tightening and integer ratios by rounding only) closes the four default-option models.
  rate             rate/: 0 oracle failures in 20,000,000 (--singletons) + 10,000,000 (plain) models at the options of the
                   failing run, and 0 in 20,000,000 campaign-style models (own seeds); the residue counter agrees with
                   the triage's. out/equal/: 1 failure in 300,000 models from seed 9800000000000 (--singletons --switches):
                   parallel_scale seed 9800000008335, a doubleton alias (B10), not this path.
