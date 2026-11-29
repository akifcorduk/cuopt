numeric_design/design-ledger: work files of the design "account for what is owed" (2026-11-28/29).
Nothing in the repository was changed. Everything ran on this Mac, at most 2 jobs.

tree/     git archive of 897d43eb01b18b378ec2f36c0d45051e53a7a4e7 (gpu_presolve: src, include, tests, tools, check)
proto/    the same tree with the prototype of the ledger (out/prototype.diff is the difference);
          proto/build/{assert,release}: build_host_local.sh of that tree
          switches of the prototype are environment variables read in presolve() (src/presolve.cpp):
          GPRS_LEDGER (1), GPRS_LEDGER_CLOSE (0), GPRS_LEDGER_FREEZE (1), GPRS_LEDGER_UNITS (1),
          GPRS_LEDGER_OUT (1), GPRS_LEDGER_GATE (1), GPRS_LEDGER_RELAXED (1), GPRS_LEDGER_REDUNDANT (0),
          GPRS_LEDGER_ZONE (0), GPRS_LEDGER_WIDEN (0), GPRS_LEDGER_DROP (1e-3), GPRS_LEDGER_THETA (2^-10),
          GPRS_LEDGER_STATS (prints the counters to stderr)
bin/rp_driver_ledger   the driver of numeric_design/repro built against proto
tools/run_dumps.py     every *.csr of a dump directory through a gprs_presolve, compared with a stored run
tools/compare_judge.py verdicts of two outputs of repro/tools/judge.py
tools/one.py           one catalogue model through the driver with the counters
tools/custom.py        own models L1 to L6 through the judge
out/f240_*.json, out/f17_*.json   the 240 and the 17 local dumps per switch setting (final prototype)
out/j_*.json, out/cmp_*.txt       the catalogue models per switch setting, and against the engine
out/custom_*.txt|json             the own models on the engine of 897d43eb0 and on the prototype
Commands:
  python3 tools/run_dumps.py proto/build/release/gprs_presolve <dumps> out/x.json <stored summary.json> [NAME=VALUE ...]
  cd ../repro/tools && [NAME=VALUE ...] python3 judge.py <this dir>/bin/rp_driver_ledger <this dir>/out/j_x
  REPRO_TOOLS=../repro/tools python3 tools/custom.py bin/rp_driver_ledger out/custom_x   (run from ../repro/tools)

Final state of the prototype (after the last rebuild, 2026-11-29):
  out/f240_{off,final,default,noout_nounits,account}.json, out/f17_*.json   dumps; "final" is the default plus GPRS_LEDGER_REDUNDANT=1
  out/j_{final,default,account,nofreeze,hardbox,nounits,nogate,noout,nodrop,widen,off}.{json,txt}, out/cmp_*.txt   catalogue
  out/custom_base.*, out/custom_final.*   own models L1 to L6 on the engine and on the prototype
  out/fuzz/f{1,2,3,4}_{off,final}.txt     gprs_fuzz 7200000 200000 with no flag, --singletons, --columns, --probing --switches
  out/fuzz/f{1,3}_final_show.txt          the same with GPRS_FUZZ_SHOW=20 (the structure-only lines)
  out/seeds_on.*                          three of those seeds through the exact judge (tools/seeds.py)
  out/prototype.diff                      the prototype against the tree
Unit tests of the tree with the prototype (both builds): 558 pass with GPRS_LEDGER=0 and with
GPRS_LEDGER_CLOSE=1 GPRS_LEDGER_FREEZE=0; 6 fail at the prototype's defaults (they assert that a crossing is closed).
