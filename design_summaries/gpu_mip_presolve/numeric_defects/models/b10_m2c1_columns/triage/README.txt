tri_m2c1_columns/infeasible_reduced/triage: work files of the triage of one oracle failure of node
campaign m2c1 (--switches --probing --columns): profile parallel_scale, seed 7000268437029, variant 9,
drawn switch singleton_cols_early, "the reduced model is infeasible, the base model is optimal".
2026-11-29. Nothing in the repository was changed. Everything ran on this Mac.
Processes: the rate run took 2 processes for 767 s. While it ran, the build of the units prototype
(3 compilers at a time, about 10 s) ran next to it: 5 processes for that time, against the limit of 3.
The other foreground work during the rate run was one driver or one Python script at a time (a script
that calls the driver is a waiting parent plus one child).

src/gpu_presolve      git archive of afffe2113 (src, include, tests, tools, check); engine sources = 20f600536
trace/gpu_presolve    the same with trace prints (instrument.py); GPRS_TRACE=1 prints every call of a family,
                      every change of the state and the state after each call that found something (stderr)
proto/exact           src + numeric_defects/design/material/design-exact/prototype.patch (1 of 6 hunks of
                      rules_parallel_rows.cpp rejected, applied by hand; proto/exact.patch.log); GPRS_EXACT=<mask>
proto/ledger          src + material/design-ledger/out/prototype.diff (1 of 8 hunks of rules_parallel_rows.cpp
                      rejected, applied by hand; proto/ledger.patch.log); GPRS_LEDGER, GPRS_LEDGER_WIDEN
proto/units           src + material/design-units/prototype.diff (2 of 8 hunks of rules_parallel_rows.cpp
                      rejected, applied by hand; proto/units.patch.log); GPRS_NUM=<bits>
proto/syn             src + material/synthesis/f6_alias_apply.diff and f6_rules_rows.diff (clean, applied with
                      the file named: the diffs carry absolute paths of the design round's scratch); GPRS_SYN
proto/m6_sketch       src + proto/m6_own_sketch.diff: OWN sketch of one sentence of REPAIR_DESIGN.md (M6, the
                      empty-row rule at extraction whatever the switches are); GPRS_M6_SKETCH=0 is the engine
build/<name>          build.sh of each tree (release flags): libgprs_host.a, gprs_fuzz, tri_driver

build.sh              library, tests/oracle.o and gprs_fuzz of a tree, 3 compilers at a time
build_driver.sh       tri_driver.cpp against a tree that build.sh built
tri_driver.cpp        the engine on a campaign seed or a model file with the options of a seed or edits of them:
                      prints options, model, reduced model, records, the oracle's verdict, the crushed and
                      postsolved base optimum; "rate" mode: one fixed option set on a range of seeds.
                      It includes tools/gprs_fuzz.cpp (variant, draw_switches, profiles). Adapted from the driver
                      of the triage of seed 7000069906455 (scratchpad/tri_m2c1/triage).
instrument.py         makes trace/gpu_presolve from a copy of src/gpu_presolve (copied from that triage)
exact_trace.py        every decisive double of the trace recomputed with the engine's double operations (asserted
                      against the trace) and in rational arithmetic; judge/exact.py is a copy of
                      material/repro/tools/exact.py
judge_reduced.py      a model and reduced models of it solved exactly, and relaxed by 1e-9 and 1e-6
options_matrix.sh     which setting of the failing run is needed (one setting alone, one setting back, one family off)
scan_factor.sh        the factor of the scaled row from 1 to 1e9: verdict and the side of the kept row
reduce.py             greedy reduction of a model that keeps the oracle message (copied from that triage)
rate/run_rate.sh      the profile with the options of the failing run on every one of 2 x 30,000,000 own seeds
rate/classify.py      every failure line of that run again on the engine and on the exact prototype
models/               the models (models/README.txt)
out/                  seed.run.txt (driver, failing options), seed.trace.txt (trace build), seed.model.txt /
                      seed.reduced.txt (hexadecimal doubles), exact_trace.txt, options_matrix.txt,
                      defaults*.run.txt / *.trace.txt, scan_factor.txt, generator_flags.txt, fuzz_runs.txt (the
                      campaign binaries of early_build, GPRS_FUZZ_OFF per family), other_seeds.txt (the three
                      known seeds of the pattern), minimal.*.txt, reduce_*.txt, judge_reduced.txt,
                      proto_exact.*.txt, proto_exact128.*, proto_ledger.*, proto_units.matrix.txt,
                      proto_syn_m6.txt, rate_classified.txt

Commands (from this directory):
  ./build.sh $PWD/src/gpu_presolve build/release && ./build_driver.sh $PWD/src/gpu_presolve build/release build/release/tri_driver
  build/release/tri_driver run --seed 7000268437029 parallel_scale --probing --columns --draw 7000268437029
  GPRS_TRACE=1 build/trace/tri_driver run --seed 7000268437029 parallel_scale --probing --columns --draw 7000268437029 --quiet 2> out/seed.trace.txt
  python3 exact_trace.py
  ./options_matrix.sh build/release/tri_driver
  build/release/tri_driver run --model models/minimal.txt --row-scale 1 1000003 --defaults --max-rounds 1
  GPRS_EXACT=128 build/proto_exact/tri_driver run --seed 7000268437029 parallel_scale --probing --columns --draw 7000268437029

Results in short (out/ has every output):
  failing run          status reduced; reduced model: -1.7763621684707687e-09 <= -1000003 x5 - 3000009 x6 <= the same,
                       x5, x6 binary; the exact row has 0 (out/seed.run.txt, out/exact_trace.txt)
  defaults             reduced_to_empty, oracle ok; defaults + max_rounds 1 fails; defaults + row rules off fails with
                       an empty row of the same side (out/options_matrix.txt, out/defaults*.run.txt)
  family off           only doubleton off passes (out/options_matrix.txt, out/fuzz_runs.txt)
  row factor           the side is f * 2^-49 for every factor f; the oracle fails from f = 562950 on (out/scan_factor.txt)
  prototypes           design-exact GPRS_EXACT=128: side 0, oracle ok; design-ledger: fails, passes with
                       GPRS_LEDGER_WIDEN=1; design-units GPRS_NUM=2047: fails; synthesis F6 GPRS_SYN=3: fails;
                       own sketch of M6's empty-row rule: passes only the form with the row rules off
  rate                 0 oracle failures in 60,000,000 models at the options of the failing run (rate/, out/rate_classified.txt)
