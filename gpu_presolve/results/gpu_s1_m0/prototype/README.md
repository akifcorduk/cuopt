# Milestone M0 of the Stage 1 GPU plan, task "prototype": results

Branch `m0/prototype` on the fork, started from the project branch `feat/gpu-presolve` at
`aa757b81f`. The C++ sources are final at commit `369727fc9`; the commits after it add results
and scripts only. Every figure here is measured. Instance sets: "the 240" are the MIPLIB
benchmark dumps, "the 17" the local dumps of the Mac, "the 31" the testbed below 1e7 nonzeros
(on the node with the four status instances: 35 dumps). Seconds from the Mac and from the node
are never mixed.

What the branch adds, all scratch code behind switches (with every switch off the engine is
the one of the project branch):

- `GPRS_BATCH` (environment, a sum of bits; `include/gprs/batch_proto.hpp`): the batch
  prototype of the design round. 1 propagation as batch rounds, 2 row rules as batch rounds
  with the repair of the crossing rule, 4 lists in ascending index, 8 amendment AM-1,
  16 amendment AM-2, 32 row rules without the repair. 7 is the form the design round measured:
  on the 240 it equals the run of the repaired prototype (`runs_fix7` of the validity critique)
  in every hash, size and count; 39 equals the designer's run (`runs/m7`) the same way, and the
  two differ only in counts of six instances.
- `GPRS_STEP_DUMP=<dir>` with `GPRS_STEP_SELECT`, `GPRS_STEP_AFTER_STORES`,
  `GPRS_STEP_INSTANCE` (environment; `include/gprs/step_dump.hpp`): step files of the batch
  rounds; `gprs_step` reads, replays, compares and digests them.
- `GPRS_TRACE` (compile flag; `include/gprs/trace.hpp`): the instrumentation of the measurement
  step. In such a build the environment variable `GPRS_TRACE=1|2` of `gprs_presolve` writes the
  trace next to the JSON report.

## `mac/` (Apple M3 Pro, 11 cores, `build_host_local.sh` at `369727fc9`, three jobs; other agents kept the load average between 40 and 60)

- Tests: 508 pass in the assertion, release and trace builds (502 of the project branch and 6
  of `tests/test_batch_proto.cpp`). With `GPRS_BATCH` set to 7, 31 or 39 seven of them fail, as
  the plan says: `engine_fixed_point_and_the_step_limit`, `propagation_budget_stop`,
  `propagation_continuous_records`, `propagation_explicit_steps_are_limited`,
  `propagation_property_feasible_set`, `rows_budget_stop`, `state_build_lists`. They assert the
  order of a list, a stop inside a list, the number of records or of explicit steps of today's
  loop, or today's verdict: in `propagation_property_feasible_set` the batch round calls 21 of
  1,000 models infeasible that the test's own propagation does not, and each of them has no
  feasible point on the test's grid (the check of the test passes).
- `bench240_<position>.csv`, `local17_<position>.csv`: one row per instance (status, hash,
  sizes, rounds, calls, work, findings and records of every family, seconds, the counters of the
  prototype) for the positions `off` (unset), 0, 7, 15 (7 + AM-1), 23 (7 + AM-2), 31 (both),
  39 (7 without the repair). Written by `tools/m0_proto_check.sh`. The seconds are of one pass
  under load and are not a timing.
- `bench240_compare.txt`, `local17_compare.txt` (`tools/m0_proto_compare.py`). The position
  off equals the stored runs of the project branch in status, hash, sizes and every count on
  240 of 240 (node run `results/bench240/s1c_m1sw/release_all` and Mac run `s1c_m1_mac`) and on
  17 of 17 (`results/stage1/host/s1c_m1sw/release_dev` and `assert_status`); compared value by
  value, the reports hold 44,640 values of the stored node run of the 240 and none differs.
  Position 7 against 0: 234 of 240 hashes equal, no instance larger, momentum1 65 rows smaller
  (24,254 to 24,189), neos-1122047 2 rows smaller (57,609 to 57,607); 17 of 17 hashes equal on
  the 17. Positions 15, 23 and 31 against 7: no hash, size or count differs on the 240 and the
  17, and the counters `kept_givers` and `crossings_cut` are 0 on every instance, so these
  sets hold no crossing between two row-rule candidates of one round. Position 39 against 7:
  the hashes are equal, six instances differ in counts.
- `random_models.txt`: random models of the campaign generator. The library of the project
  branch against this branch with the switch off: 540,000 models, no result line differs
  (reduced model, record stack, statistics). The positions against each other on 120,000
  models: AM-2 (23 against 7) changes nothing; AM-1 (15 against 7) changes 7,600 results, all
  of models that position 7 calls infeasible: 7,556 stay infeasible by another route and 44
  become "unbounded or infeasible"; no reduced model changes. Position 7 against 0: the status
  differs on 504 results and the hash of the reduced model on 460; among the results that are
  "reduced" in both positions 32 are larger and 47 smaller in rows plus columns plus nonzeros,
  so "no instance larger" holds on the 240 and not on random models. The exact oracle: 480,000
  models per position, no failure in any position.
- `steps/`: step files of unitcal_7, rd-rplusc-21, neos-5116085-kenana (three of the 17) and
  momentum1 (`tools/m0_step_dump.sh`): the index of every batch step
  (`<instance>.steps.csv`), the replay of every step file (`<instance>.replay.txt`: 27 files,
  174 or 178 arrays each, none differs; the host seconds of the step are Mac seconds), the
  digests (`<instance>.digests.txt`) and the sizes of the files (`file_sizes.txt`). The step
  files themselves are not stored.
- `trace_bench240_*`: the instrumented engine on the 240 (`tools/m0_trace_check.sh`): the CSV
  files of `analysis/gpu_s1_measure` (the table file is not stored: a pre-commit hook takes a
  figure in it for a version number) and `trace_bench240_reproduction.txt`: every cell of the
  four CSV files of the measurement step is reproduced but the seconds, 10 of its 19 tables are
  equal as text, and three rows of three tables are printed from both runs.

## `node/` (host only, no GPU used)

Two machines had slot a during this work, and their seconds are kept apart. Builds, tests,
checks and step files: ipp2-0047 (container 94f8d6209d22, 48 CPUs, AMD EPYC 7413, one H200
with 143 GB, GCC 14.4.0, CMake 4.4.4 with Ninja), written by `tools/m0_proto_node.sh` at
`369727fc9` (`node.txt` has the host and the load, 4.2 to 5.5). The host seconds in
`steps/*.replay.txt` are of that machine. The timing (`time240*`): viking-cr-194 (container
60e1dd75aaed, 28 CPUs of a shared machine, Intel Xeon Platinum 8480CL, one H200 with 143 GB),
with the binaries that were built on ipp2-0047. Seconds of one machine are never compared
with seconds of the other or with stored seconds of the engine or of HiGHS.

- `tests.txt`: 508 tests pass in the release, assertion and trace builds.
- `bench240_*`: as on the Mac. The position off equals the stored node run on 240 of 240;
  position 7 gives the same six hashes that differ and the same two smaller instances.
- `dev31_*`: the 35 dumps of the testbed directory. The position off equals the stored runs
  (31 of 31 and 4 of 4). Position 7 against 0: 33 of 35 hashes equal (satellites2-60-fs and
  supportcase12 differ), no size differs. Positions 15, 23 and 31 against 7: nothing differs.
- `steps/`: unitcal_7 and momentum1: 16 step files, every replay without a difference; their
  digests equal those of the Mac, so the step files of an arm64 clang build and of an x86-64
  GCC build are the same in every array. The step files stay on the scratch for the device
  task: `/home/scratch.acoerduek_sw/gpu_presolve_deps/results/gpu_s1_m0/prototype/369727fc9bd7/steps`
  (387 MB).
- `time240_369727fc9.txt`, `time240_369727fc9_instances.txt` (`tools/m0_proto_node_time.sh`,
  viking-cr-194, load average 43 on 28 CPUs, the 240, five alternating passes, one process at
  a time, minimum per instance, summed): the stored build of the project branch 16.943 s, the
  build of `369727fc9` with `GPRS_BATCH` unset 17.372 s (+2.5%), with `GPRS_BATCH=7` 20.886 s
  (+23.3%). Per pass the sums are 17.23 to 17.46 s, 17.67 to 17.84 s and 21.25 to 21.38 s.
  The switch-off position was slower in bound propagation by 20.2% (2.151 to 2.585 s) and in
  the row rules by 1.2%; every other part is within 1.1%. Cause (read from the symbols of the
  two object files): with the batch rounds in the same source file GCC no longer inlines
  `candidate_of_finite_rest` into `propagate_entry` and `singleton_row` into the row loop. In
  the position 7 the families that the prototype does not touch are slower too (dual fixing
  0.085 to 0.234 s, the three stub families 0.009 to 0.19 to 0.27 s each): bit 4 sorts every
  list that is taken.
