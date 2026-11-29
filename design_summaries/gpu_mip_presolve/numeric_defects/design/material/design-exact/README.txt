numeric_design/design-exact: the angle "take nothing". Work files of the design step. Nothing in the repository was changed.

tree/gpu_presolve      git archive of 897d43eb0 (src, include, tests, tools, check) with the prototype applied
prototype.patch        the prototype as a diff against 897d43eb0 (src, include, tools/gprs_presolve.cpp); 
                       proto_patch.py, proto_patch2.py, proto_patch3.py are the steps it was made in (plus small edits)
src/exact_mode.hpp     (in the tree) the switches: environment variable GPRS_EXACT, a bit mask; 0 = the engine of 897d43eb0
                       1 integer bounds in row units   2 redundant rows within rounding   4 forcing rows / probing within rounding
                       8 crossings: cut maps and rows stay   16 tightening and integer aliases within rounding
                       32 parallel rows within rounding   64 implied-bound band of rounding   128 double-double maps, zero by rounding
                       256 final pass (row tightening and row rules with the tolerance, once)   512 redundancy with no allowance
                       1024 verdict rule (no "infeasible" inside the tolerance of the relaxed model)
                       255 = all strict, 1279 = 255 + verdict rule, 1535 = 1279 + final pass
build_proto.sh         library + gprs_presolve + tests/oracle.o, release flags, 2 jobs  ->  build/
run_set.py             python3 run_set.py build/gprs_presolve <dump dir> runs/<set>/m<mask> <mask> 2
summarize.py           python3 summarize.py runs/b240   (every mask against mask 0)   -> summary_runs_final.txt
runs/b240, runs/l17    the 240 benchmark dumps and the 17 local dumps, one run per mask (json report + counter line)
runs_first/            the first form of the strict side rounding (relative to the side alone): lectsched-5-obj infeasible
bin/rp_driver_proto    the model driver of the reproduction step (repro/tools/rp_driver.cpp) linked against the prototype
judge/                 repro/tools/judge.py on every catalogue model, masks 0, 255, 1279, 1535 (json, txt), judge/table.txt
judge_table.py, judge_own.py   tables of the judge's verdicts
Not run: the unit tests of the tree, gprs_fuzz, the structure check, any campaign. Mask 0 gives the stored hash on 240 of 240.
runs_output_only/      mask 1535 with GPRS_EXACT_OUTPUT_ONLY=1: the final pass as the last step, no round after it
GPRS_EXACT_DEBUG=1     prints the sides, coefficients and sums that the strict switches treat otherwise (stderr)
GPRS_EXACT_SIDE_ALONE=1  the first form of the strict side rounding of row tightening (relative to the side alone)
summary_runs_final.txt every mask against mask 0 on the 240 and the 17 (one run each, 2 jobs at a time, Mac)
judge/table.txt        every catalogue model, masks 0, 255, 1279, 1535
