numeric_design/synthesis: work files of the synthesis step (2026-11-29). Nothing in the repository
and nothing in the other work directories was changed. Everything ran on this Mac, at most 2 jobs.
ND = the directory numeric_design (one level up).

1. Checks of the critiques' models (binaries of the other steps, exact judge of ND/repro/tools)
   atk/atk.py, m_*.py          copies of ND/critique-validity (models S, T, P, VD, LD, UB, BCH, XL, VS)
   atk/out/m_a.txt ... m_h.txt  my reruns: S1, S1c, S1r, S1r2, S4, LD1, LD2, VD1, VD2, VS1-3, UB1, BCH6,
                               XL1, XL3, T2-T4 as the validity critique states them
   atk/m_s.py, atk_chk.py      ZONE_24_2600 (ledger says infeasible, right with GPRS_LEDGER_ZONE=1) and a
                               one-row form of seed 24 #3557
   chain model                 ND/critique-gpu-and-way/models/subtree_chain.txt through the four drivers
                               (structure check fails: engine 2 sets, ledger 2, units 2, exact 1279 10 of 11)

2. The stateless parts measured alone (existing prototypes, switch sets nobody had run)
   judge/exact201.*            exact prototype, GPRS_EXACT=201 (integer bounds in row units, crossings cut,
                               band of rounding, double-double maps): 83 models, 873 results:
                               WRONG 85 (engine 174), default 11 (engine 20)
   judge/units512, units4, units517, units549   units prototype, single switches and the stateless set:
                               default WRONG 18, 18, 13, 12
   judge/tally.py, table.py    counts and the table per model
   runs/summary.txt            exact prototype masks 200 and 201 on the 240 and the 17:
                               mask 200: 240 of 240 and 17 of 17 hashes equal to the engine;
                               mask 201: 1 hash (rocII-5-11, -25 rows, -11 columns, -125 nonzeros)
   atk/campaign2.py, atk_cfg.py, atk/out/camp2_11.txt   the validity critique's generator, seed 11,
                               10,000 planted models, nine switch sets, exact judge
   fuzz/exact200_noflag.txt, exact201_*.txt, exact1279_noflag.txt   gprs_fuzz 7200000 200000 of
                               ND/critique-cost/fuzz_exact (3,000,000 random models each)

3. A scratch variant of the engine: the transfer of bounds through an alias, verified by the undo
   tree/gpu_presolve           git archive of 897d43eb0 (copy of ND/repro/src897) with two edits:
                               src/alias_apply.hpp (GPRS_SYN bit 1: a bound transferred to a continuous
                               root is moved inward until the image of the root's bound under the stored
                               map keeps the child's bound; bit 2: an integer root is rounded with the
                               rounding of its candidate only and the value is verified by its image;
                               GPRS_SYN_COUNT=1 prints counters) and src/rules_rows.cpp (a counter)
   build/                      library, gprs_presolve, rp_driver_syn, gprs_fuzz (build_proto.sh of design-exact)
   run_syn.py, sum_syn.py, runs_syn_summary.txt   the 240 and the 17: GPRS_SYN=0 equals the engine on
                               all 257; GPRS_SYN=3: 1 hash differs (rocI-4-11, equal sizes)
   atk/atk_syn.py              S1, S1c, S1r, S1r2, S4: wrong at GPRS_SYN=0, exact at GPRS_SYN=3
   judge/syn0.*, syn3.*        the catalogue: 873 verdicts equal to the engine's
   fuzz/s0_noflag.txt, s3_noflag.txt, s3_columns.txt   2 x 3,000,000 random models: 0 and 1 failures
                               (the 1 is the engine's known seed 7302593); findings equal to the engine's
   Two first forms of the integer-root slack failed 6 of 3,000,000 random models each (slack 0; one
   slack from the larger of both child bounds). The form kept is per bound.

Not done: no build of the combined design, no node, no device, no timing, no HiGHS run, no unit tests
of the scratch variant, no campaign with --skew.
