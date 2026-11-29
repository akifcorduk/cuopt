numeric_design/critique-gpu-and-way: work files of the critique "fit and the way there" (2026-11-29).
Nothing in the repository was changed. Everything ran on this Mac, at most 2 jobs.
ND = the directory numeric_design (one level up).

What was run
1. mutant_anchor.py: the 159 wrong engines of check/make_mutants.py (tree of 897d43eb0) against the src of
   each prototype tree: text anchors that are no longer found exactly once.
     python3 -I mutant_anchor.py ND/inventory/tree/gpu_presolve base=... ledger=... exact=... units=...
   Result: base 1 (fs_ends, already broken at 897d43eb0), ledger 9, exact 5, units 18.
2. Unit tests of the tree (558) on each prototype.
   exact_tests/: build_exact_tests.sh compiles tests/*.cpp of the design-exact tree and links them with
     ND/design-exact/build/libgprs_host.a (the designer ran no unit test). t_<mask>.txt:
     GPRS_EXACT=0: 0 failed; 255: 57 failed; 1279: 65 failed; 1535: 67 failed.
   ledger_tests/: t_default.txt = the designer's binary at the defaults: 6 failed.
     The prototype reads its switches in presolve() only; a test that builds its own state and calls a
     rule runs with the ledger off. state_build_on.cpp = the prototype's state_build.cpp with the same
     switch block in the constructor; gprs_tests_on = the designer's objects with that one file replaced.
     t_on_default.txt: 25 failed; t_on_off.txt (GPRS_LEDGER=0): 0 failed.
   units_tests/t_2047.txt: the designer's binary with GPRS_NUM=2047: 9 failed.
3. Random models, the generator of 897d43eb0, seeds 7200000 to 7219999 (gprs_fuzz 7200000 20000, no flag),
   15 variants each = 300,000 results per run. reach/ (ledger, units), exact_tests/fz_<mask>.txt (exact;
   exact_tests/gprs_fuzz is tools/gprs_fuzz.cpp of the design-exact tree linked with its library).
     position                  oracle fail  structure fail  second presolves  changed  doubleton  parallel rows
     engine (switches off)          0            0              62,283           0      19,915      53,372
     ledger defaults                0            0              46,813           0      14,524      45,098
     ledger closures=account,
            freeze off              0            0              61,694           0      17,096      53,580
     ledger gate off                1            0              47,355           0      17,365      44,893
     units 2047                     0            0              59,673           0      19,757      53,536
     exact 255                      0            0              60,540         109      20,045      46,702
     exact 1279                     4           12              60,979         123      20,299      50,098
     exact 1535                     4           12              60,977         141      20,311      50,122
   reach/agg_ledger.py + err_*.txt: the ledger's own counters per presolve call (GPRS_LEDGER_STATS=1), four
   flag sets of 20,000 seeds each (381,060 to 644,952 presolve calls per set): close_refused and frozen in
   6.6% to 8.4% of the calls, unproven 1.7% to 3.7%, noise 2.0% to 4.0%, gate_refused 0.75% to 0.84%,
   outward 0.35% to 1.5%, cancelled 0.10%, transfer_cut 0.02% to 0.08%; dropped, dirty, take_refused,
   band_refused, zone: 0 events in all four sets.
4. models/ (format of ND/repro/tools/rp_driver.cpp), run through the drivers of the engine and of the
   three prototypes:
   fz_7202714.txt   -3 x1 - x4 = -5, x1 integer in [0, 3], x4 integer in [0, 1] (infeasible by an integer
                    margin; seed 7202714 of the run above). design-exact with GPRS_EXACT=1024 (the verdict
                    switch alone) and the seed's options (propagation off): reduced_to_empty, structure
                    check fails. The engine: infeasible in every set.
   subtree_chain.txt  a - 1e4 r = 0; r - c = 0; 1e4 c - d = 0; r in [-1, 0], c in [5e-7, 1]; a, d wide.
                    Structure check (10 option sets): engine 897 fails with the row rules off and with
                    the doubleton rule alone; ledger and units 2047 the same two sets; exact 255, 1279 and
                    1535 fail in all 10 sets, the defaults included. The point r = 0, c = 5e-7 of the reduced
                    model (off its kept row by 5e-7) postsolves to d = 0: row 3 is off by 5e-3.
   a1_two_stage_b.txt  catalogue A1 in the driver's format.
5. ledger_stepstart/: the ledger prototype with the drop test of the substitution reading row_off as the
   batch found it (src/alias_apply.hpp, three edits marked critique-gpu-and-way; two sources recompiled,
   the other objects are the designer's). judge/: ND/repro/tools/judge.py on the 83 models (873 results).
     floor on  (default):       873 results, 0 differ from the prototype (WRONG 28, exact 666, tol 179).
     floor off (GPRS_LEDGER_DROP=0): 6 differ; WRONG 45 -> 49: A1 two_stage_b and two_stage_a lose the
       optimum with the row rules off and with propagation off (0 for -3, 0 for -5).

Not done: no node, no device, no batch step of any design, no timing, no run on the 240 or the 17 (the
figures on them are the designers' stored files, recomputed where the critique says so), no campaign with
the --skew options (they exist only on the branch tip), no wrong engine built, no HiGHS run.
