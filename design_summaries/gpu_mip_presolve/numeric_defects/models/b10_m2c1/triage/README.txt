tri_m2c1/triage: work files of the triage of the one oracle failure of node campaign m2c1
(profile parallel_scale, seed 7000069906455, variant 5, --switches --probing). 2026-11-29.
Nothing in the repository was changed. Everything ran on this Mac, at most 4 processes.

src/gpu_presolve      git archive of 20f600536 (gpu_presolve), sources unchanged; results/ removed to save space
                      (the copies below hold src, include, tests, tools, check only)
trace/gpu_presolve    the same with trace prints (instrument.py); GPRS_TRACE=1 prints every call of a
                      family, every change of the state and the state after each call that found something
proto/exact           src + numeric_defects/design/material/design-exact/prototype.patch (1 of 6 hunks of
                      rules_parallel_rows.cpp rejected and applied by hand; proto/exact.patch.log); GPRS_EXACT=<mask>
proto/ledger          src + material/design-ledger/out/prototype.diff (1 of 8 hunks of rules_parallel_rows.cpp
                      rejected and applied by hand; proto/ledger.patch.log); GPRS_LEDGER, GPRS_LEDGER_WIDEN
proto/syn             src + material/synthesis/f6_alias_apply.diff and f6_rules_rows.diff (clean); GPRS_SYN
proto/units           src only: material/design-units/prototype.diff rejects 2 of 8 hunks of
                      rules_parallel_rows.cpp; not built
proto/m6_own          src + proto/m6_own_sketch.diff: OWN sketch of one sentence of REPAIR_DESIGN.md (the empty-row
                      rule at extraction whatever the switches are); GPRS_M6_SKETCH=0 is the engine
build/<name>          build.sh of each tree (release flags): libgprs_host.a, gprs_fuzz, tri_driver

build.sh              library, tests/oracle.o and gprs_fuzz of a tree, 4 compilers at a time
build_driver.sh       tri_driver.cpp against a tree that build.sh built
tri_driver.cpp        the engine on a campaign seed or a model file with the options of a seed or edits of them;
                      prints options, model, reduced model, records, the oracle's verdict, the crushed and
                      postsolved base optimum. It includes tools/gprs_fuzz.cpp (variant, draw_switches, profiles).
instrument.py         makes trace/gpu_presolve from a copy of src/gpu_presolve
exact_trace.py        every decisive double of the two traces recomputed with the engine's double operations
                      (asserted against the trace) and in rational arithmetic; judge/exact.py is a copy of
                      material/repro/tools/exact.py
options_matrix.py     which setting of the failing run is needed (one setting alone, one setting back, one family toggled)
reduce.py             greedy reduction of a model that keeps the oracle message
rate/run_rate.sh      the profile on own seeds, plain and with GPRS_FUZZ_OFF=row_rules; rate/classify.py judges
                      every failure of those runs
models/               the models (models/README.txt)
out/                  outputs: *.run.txt (driver), *.trace.txt (trace build), exact_trace.txt, *.options_matrix.txt,
                      *.proto_exact128.txt, highs_input.txt / highs_output.txt (stock HiGHS 1.16.0 driver of the
                      design round on the reduced models), rate_classified_*.txt, rate_<seed>.run.txt / .trace.txt
                      (the three failures of the run with the row rules off)
