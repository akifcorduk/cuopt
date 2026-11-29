numeric_design/repro: every catalogued model on the engine of 897d43eb0, counts on the dumps, HiGHS.
All of it ran on this Mac (Apple clang, no CMake), at most 2 jobs. Nothing in the repository was changed.

src897/            git archive of 897d43eb01b18b378ec2f36c0d45051e53a7a4e7 (gpu_presolve)
build897/          build_host_local.sh of that tree: assert and release, 558 tests pass in each (build897.log)
src5611/, build5611/  the generator of 5611b07df (engine of the second node campaign), gen mode only
c28f/, cfcf/       the attack directories of commits 28f44bbc6 and fcf572dae (models, tools)
instr/, build_instr/  the engine with counters (tools/instrument.py, tools/numcount.hpp, tools/numcount.cpp)
bin/               rp_driver_release, rp_driver_assert, rp_gen_5611, hs_driver_stock

Part 1, the models:
  tools/rp_driver.cpp      the engine on small models (default, primal-only, each built family off, own sets);
                           gen mode prints the model of a campaign seed. tools/build_driver.sh builds it.
  tools/exact.py           exact simplex method and branch and bound, readings within a tolerance, violations
  tools/catalogue.py       the models of CATALOGUE.md by entry (files, hand-written models, seeds)
  tools/judge.py           runs all of it:  cd tools && python3 judge.py ../bin/rp_driver_release ../out/release
  tools/summary.py, tools/table.py   short forms of the judge's JSON
  seeds/seeds.txt, seeds/run_fuzz.sh, seeds/fuzz_897.txt   gprs_fuzz of 897d43eb0 on the 34 seeds, both builds
  out/release.txt, out/release.json, out/assert.*   every model, every option set (the two builds agree)
  out/table.txt            one line per model, with HiGHS
Part 2, the counts:
  tools/run_counts.py      python3 tools/run_counts.py build897/release/gprs_presolve build_instr/gprs_presolve <dumps> <out> [stored summary.json]
  tools/show_counts.py     python3 tools/show_counts.py counts240/total.json counts17/total.json
  counts240/, counts17/    per instance and total.json; counts_log/ the events of 13 instances (GPRS_NUMCOUNT_LOG=1)
Part 3, HiGHS:
  tools/hs_driver.cpp, tools/build_hs_driver.sh   linked against the stock library of an earlier work
                           (s1c_highs_review/hb/stock/libhighs.a, HiGHS 1.16.0, githash 283bfc859); HiGHS was not built
  tools/highs_run.py       cd tools && python3 highs_run.py ../bin/hs_driver_stock ../out/highs
  out/highs.txt, out/highs.json
