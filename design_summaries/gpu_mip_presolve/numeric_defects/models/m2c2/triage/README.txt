tri_m2c2/new_seed/triage: work files of the triage of ONE oracle failure of node campaign m2c2 (engine of
afffe2113, --switches): profile parallel_scale, seed 7100182910335, generator flag --singletons, variant 5,
drawn switch growth_ratio_continuous, "the reduced model is infeasible, the base model is optimal".
2026-11-29. Nothing in the repository was changed; nothing ran on a node. Everything ran on this Mac.
Processes: at most 3 at a time (the rate run: 2 processes for 902 s next to one foreground process; the fuzz
comparison: 2 processes next to one; builds with 3 compilers only while nothing else of this triage ran).

WHAT IT IS, IN SHORT
  The parallel rows subtract an equation E from a row T that is parallel to it up to singleton columns
  (rules.hpp (e); src/rules_parallel_rows.cpp subtract, 684-803). The core entries of T are deleted, which the
  exact cross products of core_drift (364-396) justify: the cores are exact multiples. The side of T is
  shifted by factor * rhs with factor = fl(T.first / E.first), one rounded double (line 701), in
  state_t::shift_row_sides / shifted_side (src/state_ops.cpp 419-437, 160-165), whose product and difference
  are exact here. So the new side is exactly side - fl(f) * rhs = -(fl(f) - f) * rhs where the exact row has
  0: the rounding of the multiplier times the right-hand side of the equation. A merge of two parallel rows
  computes the same quantity product first (image_of, 424-472) and is exact; the subtraction is not.
  Seed: f = -1572864 / 2999997 = -524288/999999, rhs = 23999976, side of T = -12582912: new side
  -1.2111538438830394e-09 for 0, on the row -1572864 x6 (x6 integer in [-1, 0]). With the row rules and row
  tightening off the row stays; the oracle's 1e-9 fails it; in exact terms the reduced model is infeasible.

FILES
  src/gpu_presolve          git archive of afffe2113 (src, include, tests, tools, check)
  trace/gpu_presolve        the same with trace prints: instrument.py (copied from the earlier triage) and
                            instrument2.py (own: compare, core_drift, subtract, shifted_side); GPRS_TRACE=1
  proto/hand/gpu_presolve   src + hand_patch.py (proto/hand.diff): the candidates, selected by environment
                            GPRS_SUB=1  A  "image": shift = rhs * T.first / E.first, product first, quotient with
                                           its remainder, as a pair; one rounding in the new side
                            GPRS_SUB=2  A2 "factor pair": the factor as hi + lo, the shift carried as a pair
                            GPRS_SUB=3  B  "zero by rounding": today's shift; a new side within
                                           2^-53 * (|old side| + |factor * rhs|) becomes 0
                            GPRS_EXTRACT=1  C  the empty-row rule before the extraction whatever the switches are
                            GPRS_EXTRACT=2  C2 the same with the singleton-row rule
                            GPRS_SUB_COUNT=1   counts, at exit, the subtractions whose side differs from A's
  build/trace, build/hand   build.sh + build_driver.sh of the two trees: libgprs_host.a, gprs_fuzz, tri_driver;
                            build/hand/tri_driver2 = tri_driver.cpp of this directory (adds --budget);
                            build/hand/attack = attack/attack.cpp
  tri_driver.cpp            the earlier triage's driver, with "--budget <family> <passes> <stall> <floor>" added
  exact_trace.py            every decisive double of the run recomputed (asserted against out/seed.trace.txt)
                            and in rationals -> out/exact_trace.txt
  options_matrix.sh         which setting is needed -> out/options_matrix.txt; out/options_budget.txt (budgets
                            of 0 with the families on); out/generator_flags.txt
  perms.py                  row and column orders -> out/perms_seed.txt, out/perms_minimal.txt
  scan_factor.py            both row factors from 1 to 1e9 and beyond, engine against the formula -> out/scan_factor.txt
  reduce.py                 greedy reduction (copied) -> out/reduce_seed_options.txt
  judge_reduced.py, judge/  reduced models solved exactly and relaxed by 1e-9 / 1e-6 -> out/judge_reduced*.txt
  judge_models/             models in the judge's tagged form; out/judge_seed.txt, out/judge_min_3col.txt,
                            out/judge_min_3col_factors_3_7.txt, out/judge_default_probes.txt
                            (tools/numeric/judge.py of the repository with the tip's gprs_numeric of s0_verify)
  candidates.sh             every candidate and every earlier prototype on the seed and the minimal models
                            -> out/candidates.txt; out/judge_reduced_candidates.txt
  fuzz_compare.sh, fuzz_table.py   gprs_fuzz of build/hand, 15 profiles x 200,000 seeds, three flag sets,
                            engine and five candidates -> out/fuzz/*.txt, out/fuzz_table.txt
  default_trace.sh          what the default options do with the residue row -> out/default_trace.txt
  attack/attack.cpp         models built around the path at the DEFAULT options, judged by the oracle
                            -> attack/out/mode0.*.txt, mode1.*.txt (3,000,000 seeds each, engine and A);
                            attack/classify_below.sh -> attack/out/mode*.below_classified.txt
  attack/judge_scan.py      535 models that the oracle cannot decide, through the exact judge at the defaults
                            -> attack/out/judge_scan.txt (model files in attack/judge_scan/)
  rate/run_rate.sh          the profile with the options of the failing run on own seeds, 2 processes, 902 s
                            -> rate/singletons.txt, rate/plain.txt, rate/timing.txt;
                            rate/path_count.*.txt: the residue counter on the first 6,000,000 seeds of each
  models/                   base.txt / seed_base.txt (the seed's base model; row scales 524288 1 1 1000 1 1 999999)
                            reduced_seed_options.txt  what reduce.py leaves: 2 rows, 4 columns, 7 nonzeros; scales 524288, 999999
                            min_3col.txt              minimal by hand: 2 rows, 3 columns, 5 nonzeros; scales 524288, 999999
                              r0 = 524288 * (-3 x0 + 2 x1 - 3 x2 = -24), r1 = 999999 * (3 x0 - 2 x1 = 24),
                              x0 free, x1 integer in [0, 2], x2 integer in [-1, 0]
                            d3_*.txt                  min_3col with other singleton columns (default_trace.sh)
                            default_*.txt             integer cores (row tightening removes the row factors first)
                            min_3col_cont.txt, min_allcont.txt   outside the oracle class (not used further)
  out/                      seed.run.txt, seed.trace.txt, seed.model.txt, seed.reduced*.txt, and the outputs above

COMMANDS (from this directory; T = the earlier triage directory with the release build)
  T/build/release/tri_driver run --seed 7100182910335 parallel_scale --singletons --draw 7100182910335
  GPRS_TRACE=1 build/trace/tri_driver run --seed 7100182910335 parallel_scale --singletons --draw 7100182910335 --quiet 2> out/seed.trace.txt
  python3 exact_trace.py
  T/build/release/tri_driver run --model models/min_3col.txt --row-scale 0 524288 --row-scale 1 999999 --variant 7100182910335
  T/build/release/tri_driver run --model models/min_3col.txt --row-scale 0 524288 --row-scale 1 999999 --defaults --off row_rules
  T/build/release/tri_driver run --model models/min_3col.txt --row-scale 0 524288 --row-scale 1 999999 --defaults --max-rounds 1
  GPRS_SUB=1 build/hand/tri_driver run --seed 7100182910335 parallel_scale --singletons --draw 7100182910335
  ./candidates.sh; ./fuzz_compare.sh; python3 fuzz_table.py
  GPRS_SUB_COUNT=1 build/hand/attack 1 3000000 [--mode 1]

RESULTS IN SHORT (every number is in the named file)
  chain            out/exact_trace.txt: all assertions pass; residue(r0) = -681819/562949953421312 = -1.2111538438830394e-09,
                   residue(r1) = 2.3100926282559192e-15; exact 0 in both
  formula          residue = -(fl(f) - f) * rhs; engine = formula on 171 of 171 grid points with a subtraction
                   (out/scan_factor.txt); |residue| <= 2^-53 * |f * rhs| <= 1.11e-8 (the step is refused above 1e8)
  settings         needs the parallel rows; the row rules AND row tightening not acting (both off, or max_rounds 1, or
                   budgets of 0 for row rules, tightening and propagation); dual fixing only for the seed's fixed column;
                   --singletons; not the drawn switch; every row and column order fails (out/perms_*.txt)
  defaults         no failure by this path: 2 x 3,000,000 attack models, the failing seeds are the same with and
                   without the residue; judge scan of 535 models: 442 exact, 93 tol (optimum off by up to 1.64e-8), 0 WRONG
  judge            seed and min_3col at the failing options: WRONG (reduced model infeasible in exact terms); also
                   WRONG with the row factors 3 and 7, where the oracle passes (residue 4e-15)
  rate             0 oracle failures in 28,000,000 (--singletons) + 52,000,000 (plain) models at the failing options
  candidates       A, A2, B close the seed and the minimal models with sides exactly 0 and change nothing on
                   3 x 3,000,000 fuzz models but 2 tightening findings; C closes only the empty-row forms;
                   C2 closes all tested forms and breaks 749 to 905 fixed points per 3,000,000 models
  prototypes       none closes the seed (out/candidates.txt): none touches the factor of the subtraction
