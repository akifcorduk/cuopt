Triage of the oracle failure of node campaign m2c1: profile binary, seed 7000272996995, variant 5,
--switches --probing --columns ("the reduced optimum is 4., the base optimum 3.").
Everything here ran on the Mac, at most 3 processes. Nothing in the repository was changed.
T = this directory. Run the commands from T unless a line says otherwise.

Sources and builds
  src_tree/gpu_presolve      git archive of afffe2113 (engine sources of 20f600536), untouched
  trace_tree/gpu_presolve    the same with trace_patch.py applied (prints only; same hashes)
  proto_exact/gpu_presolve   design-exact/prototype.patch of the material applied (1 of 6 hunks of
                             rules_parallel_rows.cpp rejected: the drift share of bit 32, not used)
  proto_units/gpu_presolve   design-units/prototype.diff applied through units_prototype_normalized.diff
                             (2 of 8 hunks of rules_parallel_rows.cpp rejected: the subtraction, bits 64 / 256)
  proto_refresh/gpu_presolve one edit of my own: bound propagation calls refresh_activity before it reads
                             a row, with GPRS_PROP_REFRESH=1 (src/rules_propagation.cpp)
  build.sh <tree> <out> [define]          library, tests/oracle.o, gprs_fuzz; 3 jobs, flags of build_host_local.sh
  build_nowerror.sh                       the same without -Wall -Wextra -Werror (the prototypes)
  build_driver.sh <tree> <build> <out> [flags]   tri_driver.cpp against a build
  build/release, build/assert, build/trace, build/proto_exact, build/proto_units, build/proto_refresh
  build/tri_driver, tri_assert, tri_trace (-DTRI_TRACE), tri_exact, tri_units, tri_refresh

Tools
  tri_driver.cpp     the engine on one model (--model <file> or --seed/--profile/--columns/--probing) with
                     --opts default | seed:<seed> [--switches [--table 17]], --off/--on <family>, --only <list>,
                     --sub-off/--sub-on, --primal-only, --merge-integers, --pin <value>; prints options, findings,
                     the reduced model (decimal and hex), the record stack, the oracle's optima and verdict;
                     --trace --state (tri_trace) prints every state operation and the state after every call
  trace_patch.py     makes the instrumented copy
  exact_trace.py     every double of the trace recomputed with Python floats and checked against the trace,
                     next to its exact rational value; the stored model after each step solved exactly;
                     the judge's readings (judge/exact.py is the material's repro/tools/exact.py)
  to_rows_first.py   a model file in the "rows first" form of numeric_defects/models/triage
  rate/run_rate.sh, rate/classify.py     the rate runs and the classifier of their failures

Models (models/)
  lost_7000272996995.txt (= model_seed_7000272996995.txt), .rows_first.txt   the model of the seed
  min3.txt, min3.rows_first.txt        2 rows, 3 columns, 5 nonzeros: the smallest form found
  bound2.txt, bound2.rows_first.txt    2 rows, 2 columns: the bound 2/3 - 4.07e-12 given in the model

Outputs
  trace_failing_run.txt          tri_trace --model model_seed_7000272996995.txt --opts seed:7000272996995 --switches --table 17 --trace --state
  trace_default.txt              ... --opts default --trace --state
  trace_default_no_row_rules.txt ... --opts default --off row_rules --trace --state
  trace_min3.txt                 tri_trace --model models/min3.txt --opts default --off row_rules --trace --state
  exact_trace.out                python3 exact_trace.py
  result_*.txt                   tri_driver / tri_exact / tri_units / tri_refresh on the model (names say which)
  proto_exact_masks.txt          GPRS_EXACT=<mask> build/tri_exact --model model_seed_7000272996995.txt --opts seed:7000272996995 --quiet
  proto_units_masks.txt          GPRS_NUM=<bits> build/tri_units ... the same
  family_off_early_build.txt     GPRS_FUZZ_OFF=<family> of the early build on the seed (run in gpu_presolve of the repository)
  sweep_upper_bound.txt          min3 with other upper bounds of the continuous column
  bound2_sweep.txt               bound2 with other lower bounds, default options
  rate/seedopts.txt, .done       gprs_fuzz 9100000000000 40000000 --switches --probing --columns --profile binary
  rate/rowrules_off.txt, .done   GPRS_FUZZ_OFF=row_rules gprs_fuzz 9300000000000 40000000 --switches --probing --columns --profile binary
