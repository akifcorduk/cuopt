The review of milestone M1 of the numerical repair ("columns exact, no state"): measurements.
Branch review-numeric-m1 on numeric-m1 (0ae6401af). "The base" is the engine of 2f83cdca4,
"the tip" the engine of 0ae6401af; the review changes no engine source, so the tip is the
engine of this branch as well. Everything ran on the Mac (Apple clang, build_host_local.sh from
exports of the two commits, git archive), release build unless a line says otherwise, at most
3 processes. Seeds are the review's own: none is a seed of results/numeric/m1.
"Today's position": --singleton-rounding column --column-crossing column-tolerance
--rest-error with-own-term.

gates/
  identity_240_and_17.txt     G1 and G2 on the dumps (tools of the milestone: identity_m1.sh,
                              identity_summary.py). Today's position against the base and the
                              tip as it is against the base, the 240 benchmark dumps and the 17
                              local dumps, default options and primal-only: 0 of 240 and 0 of
                              17 instances differ in any compared field (status, sizes, hash,
                              offset pair, rounds, rebuilds, fixed point, findings, calls,
                              work, records, removals), in all eight comparisons. Fixed points
                              234 of 240 (233 primal-only) and 17 of 17, reduced nonzeros of
                              the 240: 100,393,441 in all three engines; the six counters are 0.
  identity_random_480000.txt  G1 on random models (tools/run_ident.sh, first seed 8100000000,
                              4,000 seeds per profile, plain and with --singletons, --columns,
                              --probing, default and primal-only): 480,000 models, 0 lines
                              differ between the base and today's position of the tip.
  Unit tests: 806 in both builds of the tip, 0 failed, 55 pending; 794 and 74 in the base.
  fuzz_flag_sets.txt          G4 (tools/fuzz_sets.sh, fuzz_compare.py, fuzz_list_a.txt):
                              gprs_fuzz, 2,999,970 models per flag set, the same seeds for the
                              base and the tip, 20 flag sets: the eight of the gate and twelve
                              that the milestone did not run (--switches, --probing, the
                              pairs of --columns, --singletons, --switches, the skew options
                              with --switches and --columns, --probing-wide with --switches
                              and with --columns --singletons, --skew without the skew limit,
                              all four flags). Oracle failures base -> tip: 0 -> 0 in the ten
                              sets without a skew or wide option; --skew 106 -> 85,
                              --skew-singletons 1,198 -> 863, --skew-kept 86 -> 62, --skew
                              --switches 123 -> 93, --skew-singletons --columns 760 -> 553,
                              --skew-kept --switches 96 -> 80, --skew without the limit
                              111 -> 86; --probing-wide 45 -> 5 (structure failures 16 -> 0),
                              with --switches 57 -> 1 (22 -> 0), with --columns --singletons
                              18 -> 6 (3 -> 0). No seed fails at the tip alone, in any set;
                              0 structure failures and 0 changed second presolves at the tip
                              in all 20; no family has fewer than 99% of the base's findings.
  fuzz_family_off.txt         The same with one family off for every seed (GPRS_FUZZ_OFF,
                              fuzz_list_off.txt), 3,000,000 models per set, 17 sets (the row
                              rules off in five, bound propagation in three, the others in
                              one or two each): no seed fails at the tip alone; 0 structure
                              failures and 0 changed second presolves at the tip. With the row
                              rules off: plain 0 -> 0, --skew-singletons 1,361 -> 973,
                              --probing-wide 9 -> 9.
  fuzz_assertion_build.txt    The assertion build of the tip on the 20 flag sets, 999,990
                              models each: every process ended, no failing seed that the
                              release run of the same seeds does not have, 0 structure
                              failures, 0 changed second presolves.
  fuzz_pins_assertion_build.txt  The assertion build with one switch in today's position on
                              every model (--pin), 999,990 models in each of eight runs: no
                              assertion fails in a mixed position, 0 changed second presolves;
                              the failures are those of today's positions (12 with
                              singleton_rounding at column under --probing-wide, 379 with
                              column_crossing at column_tolerance under --skew-singletons).
  fuzz_without_allowance.txt  The tip with the oracle's allowance slack_in_objective taken
                              away (build_no_allowance.sh of the milestone) on the 20 flag
                              sets, all 15 profiles, 59,999,400 models: no seed fails that
                              passes with the allowance. The 13 seeds of class C1: without the
                              allowance the base fails 13, the tip 1 (bounded_continuous
                              1000427998608 --singletons, 1.999999997781327 for 2), as the
                              milestone reports.
  wrong_engines.txt           The 21 wrong engines of the milestone built and run again: the
                              stored table line by line. Eight more of the review, one side
                              or one guard of a rule each: three passed the 806 tests and one
                              was caught by generated models only; each has a named test now
                              (808 tests).
  Catalogue under the judge (judge.py catalogue, compare with results/numeric/s0/catalogue/
  tip.tsv): the tip gives the stored table m1.tsv byte for byte (exact 628, tol 128, WRONG
  117; base 517, 206, 150); 115 verdicts change, 113 for the better, two from exact to WRONG:
  A6 lost_head and lost_head_b with the row rules off. Measured: the reduced model is one row
  without an entry, 1.954e-14 <= 0 <= 1.954e-14, next to the right offset -10: a residue of a
  substitution that only the row rules delete (class B10). Today's position gives the S0
  table byte for byte; each switch alone 543/206/124, 526/206/141, 593/128/152; the critics'
  models 94/149/219 -> 106/167/189, none worse. All as the milestone reports.

planted/                      The planted-class campaign under the exact judge on new seeds,
                              the base and the tip in the ten option sets (tools/
                              planted_both.sh; planted_compare.py of the milestone).
  plain_240000_against_base.txt  Seeds 3001 to 3012, 240,000 models without a knob. Default
                              options: WRONG 32,202 -> 20,938, results with a point off
                              4,105 -> 172, verdict_hard 17,652 -> 10,219. Right in the base
                              and wrong at the tip: 1 result at the default options and 13
                              over the ten sets (one model in eight sets, five with bound
                              propagation off), all of them "infeasible": 12 for a model
                              that has a point with every row within 1e-6 and every bound
                              exact (verdict_hard), 1 soft. Of the 172 results with a point
                              off, 169 are off in the base by the same amount; 3 are new
                              where the base says a wrong "infeasible": two by 1e-6 plus
                              1e-15, one by 3.003e-4 (models/m_3002_17464.txt: the bound of a
                              deleted row with the coefficient 1000 goes through a doubleton
                              alias to an integer root, rounded in the units of the column;
                              class S1 of the design, milestone M2). Counters over the ten
                              sets: row_unit_bounds 47,502, rows_kept 1,727, crossings_row
                              290,630, crossings_propagation 61,994, crossings_explicit
                              36,495, rest_sums 0.
  plain_240000_regressed.txt  The 13 results, each judged again with one switch in today's
                              position (tools/regressed_triage.py): all go with
                              singleton_rounding.
  knobs_40000_against_base.txt  Seeds 4001 and 4002 with the eight knobs at 0.25, 40,000
                              models. Default options: WRONG 9,960 -> 7,959, results with a
                              point off 1,338 -> 511, verdict_hard 6,246 -> 5,055. Right in
                              the base and wrong at the tip: 17 results at the default
                              options, 140 over the ten sets. Counters: rest_sums 35,070
                              (32,265 results, all in models with knob k8), rows_kept 229.
  knobs_40000_regressed.txt   The 140 results (regressed_triage.py). 135 are a point off by
                              1.008e-6 to 1.907e-6 in 18 models where the base says
                              "infeasible" and is right; 5 are verdicts (4 hard, 1 soft, with
                              the doubleton rule or bound propagation off). The experiment
                              for a point: the row that the tip's point misses most is taken
                              out of the model. In all 135 the base still says "infeasible"
                              for what is left, which then has a point: the verdict of the
                              base did not come from the row that makes the model infeasible
                              ("hidden"); in none did it come from that row ("lost").
  s0_knobs_seed_41_regressed.txt  The same experiment on the 9 results of the stored knob
                              baseline (seed 41): 9 hidden, 0 lost; one of them is 7.08e-3
                              off a row whose side is 2.6e14 (a fixed term; M6).
  The two results at the default options that are verdicts, traced: models/m_3009_4873.txt
  (review seed) and results/numeric/m1/planted/models/m_23_14097.txt (milestone). In both a
  singleton row with a coefficient above 1 gives the bound that the row asks (x0 >= 4, where
  8 x0 >= 24.0000032 is 3.2e-6 off at 3; x0 <= 3, where 3 x0 <= 11.9999982 is 1.8e-6 off at
  4), and the engine then calls the model infeasible through bound propagation's integer
  rounding in the units of the column (propagation_rounding, which stays at column by
  decision). With that bound written into the model (models/m_3009_4873_x0_from_4.txt,
  models/m_23_14097_x0_to_3.txt) the base reports the same "infeasible": its wrong bound
  kept it from a verdict that it has as well.

boundary/summary.txt          1,033 hand-made models at the edges of the rules (tools/
                              boundary_models.py), ten option sets each, base and tip: no
                              result is right in the base and wrong at the tip. WRONG over all
                              sets: slack of the singleton row 844 -> 198, large bounds
                              710 -> 70, bounds next to a half 201 -> 22, crossings 874 ->
                              687. What stays wrong at the tip is listed there: points off by
                              1e-6 plus rounding where a row is off by the tolerance to its
                              last digits (largest 1.00024e-6), the side of a kept row that
                              row tightening scales at 2^53, and "infeasible" verdicts that
                              the base has too.

models/                       The models named above.
tools/                        The scripts of the review; each names its use in its head.
