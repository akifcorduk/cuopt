Hybrid step 8: parallel rows as a bulk sub-step of the device phase
===================================================================

State     RUN ON A DEVICE on 2026-11-30 (sections 7 and 8; sections 1 to 6 are the notes
          written before, without a device). Branch hybrid/step8 of the fork (base c1b3c8044,
          hybrid/main), tools built from d852e8561. The sub-step compiles, its device test
          passes, the checks pass, the results equal the base with the switch off, and it
          gains about half a second on the nine largest instances (5%).
          NOT MERGED into hybrid/main: in the runs of this step a rare SIGSEGV showed, in the
          helper of the transfer layer of step 7 that makes the pages of the block of the
          state (section 8). The code of that helper is not changed by this step, but all
          five crashes were runs of the new build.

Files     node_chain.sh, node_runs.sh   the build on the node and the steps (restartable)
          step8_before.py   what the parallel rows of the host did, per instance, from the
                            reports of a side (rule seconds, calls, work, merges, subtractions)
          step8_equal.py    results against the base, determinism, transfer modes
          step8_table.py    the tables of the timed passes (sides a, e2, p0, p)
          vp648/            the run on viking-prod-648: tables, result comparison, checks,
                            the driver and its log, the part "block" on and off
          crash/            the runs after the SIGSEGV: scripts, logs, the handler, a backtrace

1. What the sub-step does (device/src/rounds.cu, kernels par_*; options_t::device_parallel_rows,
   --no-device-parallel-rows, GPRS_DEVICE_PARALLEL_ROWS in the environment of the check tool)
   Place: after the cascade of a round (rows, forcing rows, integer bounds, row tightening,
   dual fixing) and its compaction, before the doubleton equations: where a round of the
   engine has the rule. On a model without dead rows:
   - Keys. One walk over the entries gives every row with two entries or more whose entries
     are all in live columns the hash of the engine (parallel_key::core_hash: every
     coefficient divided by the first one, which is that of the smallest column, rounded to
     20 bits) and the count of its entries, as order-free integer sums over the parts of the
     row. The key is hash + mix(length); 0 stands for "no key". A row with a term of a fixed
     column has none. A row with a singleton column needs no test: no other row has its
     columns, so it meets no partner in the comparison.
   - Order. One stable radix sort of (key, row) (64 bits): a bucket is a run of equal keys
     with its rows in increasing index. The first row of a bucket is the partner of the
     others.
   - Comparison. A walk over the entries compares every row that has a partner with it, part
     by part: equal length, equal columns, and every coefficient b against the partner's a
     with the ratio of the two first coefficients: the tolerance test of the engine's
     compare() (parallel::entry_parallel) and b * af = a * bf without rounding
     (parallel::exact_multiple, the test inside the engine's core_drift). A part that fails
     marks its row. What passes are rows that are multiples of each other as stored: for
     them the drift and the skew of the engine are zero.
   - Merges. One thread per bucket walks its rows in index order (parallel::merge_bucket):
     the kept row so far and the next row are a pair, the engine's merge_pair decides it
     (which row stays: the larger coefficients, then the smaller index; the images of the
     sides, also for a negative ratio; rows of unequal size only where the kept row stays as
     it is; the limits; infeasible), and the row that the pair keeps goes on. That is the
     order in which the engine's rule merges a bucket that it visits from its first row.
     A first launch counts; when the merges reach the share of the round
     (device_round_share times the rows and columns, as for the doubleton equations) a
     second launch writes: the removed rows are dead, the last kept row gets its sides, the
     records (removed row, kept row, ratio) are written by position in the order and
     gathered by a prefix sum, in the indices of the input. The compaction of the phase
     removes the rows.
   - An infeasible pair drops the phase, as every infeasible finding of the phase does: the
     engine reports it on the input model.
   - Repeat rule: after its first call the sub-step is called in a later round only when the
     findings since its last call that change entries or sides of rows (edits, fixed
     columns, substitutions, columns by saved rows, its own merges), with the merges it
     found then and did not make, reach the share of the round. A finding can change many
     rows, so this is a rule of thumb and no bound: what it misses, the engine merges.
   Determinism: integer sums and constant stores as the only concurrent writes, a stable
   sort, one thread per bucket for everything that depends on an order, positions by a
   prefix sum. No floating-point sum over threads.

2. One source for host and device (src/parallel_tests.hpp)
   The host rule (src/rules_parallel_rows.cpp) now calls, and the kernels call: pair_ratio,
   ratio_usable, entry_parallel (the comparison of two coefficients), exact_multiple,
   first_is_kept, keeps_sides, image_of (the image of a side with its error), merged_sides
   (the merge with every limit, formerly the body of merge()), carried_after and merge_pair
   (the sequence: who stays, fixed terms, drift, merge). The host rule keeps what reads its
   state: the scatter of a row, the comparison loop, core_drift over the bounds, the budget,
   the buckets, the writes and the whole subtraction.
   merge_bucket is the one function there that the host rule does not call. The host loops
   of tests/test_parallel_bulk_support.hpp call it with the functions of the kernels and are
   the reference of the device test.
   The CPU tool of this build against the CPU tool of the base (c1b3c8044) on the 17 dumps
   that are on the Mac, with five settings (default, --start-filters,
   --exact-parallel-rows, --parallel-unequal-sides with --start-filters, --primal-only):
   status, reduced sizes, hash and the counts of merges and subtractions equal in 85 of 85.

3. What stays on the host, and why
   - Rows that are parallel within tol.zero and not as stored. Their merge reads the drift
     over the bounds of the columns (a sum over the entries) and the skew.
   - A merge that takes from the tolerance: a crossing of two sides that is closed, an image
     of a side that is rounded (a side of a row that is 0.3 of the other). The engine keeps
     an account per row of what such merges took (carried_t) and limits its sum; the phase
     keeps no such account, so it makes only merges that take nothing, and the engine,
     which starts its account at zero on the model that the phase leaves, makes the others.
   - A row with a term of a fixed column that its row cannot take.
   - The subtraction of an equation from a row that is parallel to it up to singleton
     columns (row_addition records): it rewrites the entries of the target.
   - In a bucket the device compares with the first row only, and a pair that is left does
     not start a chain of its own in the same call: the engine does both.
   - The keys of the rows that change in the engine after the phase: the engine reads them
     again as before.

4. Where the parallel rows of the host spent their time before (stored runs, not this step)
   Seconds of the rule in the full hybrid on 2u2g-spr-0417, stored combined run of the build
   of steps 5 and 6 with the malloc setting of that tool (results/hybrid/combined/timing.csv,
   side "rounds", fastest of three passes; step 7 reports 1.158 for its e2): nine 1.135
   (hawaiiv10-130 0.618, t11nonreg 0.210, usafa 0.170, dlr2 0.072, neos-3740487-motru 0.050,
   waipa 0.011, sesia 0.005, a2864-99blp and square47 0.000); the 35: 0.145
   (neos-5052403-cygnet 0.044, neos-4647030-tutaki 0.030, neos-3230511-yuna 0.027); the 240:
   0.279 (cygnet 0.043, highschool1-aigio 0.036, tutaki 0.030, neos-3402294-bobin 0.018).
   Merges against the rest: the stored CPU runs of the engine of Stage 1 (results/stage1/host/
   v4/release_large, an older engine without the device phase and the filters; findings, rows
   removed, nonzeros removed): usafa 1,158,079 merges and nothing else (13.45 million
   nonzeros); hawaii 4,222 findings of which 3,667 remove a row (158,801 nonzeros);
   t11nonreg 97 findings, no row removed, 855,717 nonzeros removed: subtractions from rows
   of about 8,800 entries; dlr2 231,922 findings of which 29,163 remove a row; sesia 9,951
   merges; motru 62; a2864-99blp 224; waipa and square47 none. So of the 1.135 s only
   usafa (0.170) is plainly merges; t11nonreg is subtractions, and for hawaii the removals
   are too few for 0.6 s: there the rule reads rows (keys of rows that changed after the
   build, comparisons of rows that share a key). Not measured in this step: the split of
   the rule's seconds into keys, comparisons and removals in the full hybrid. The reports
   of the timed passes of step 7 hold calls, work, merges and subtractions per instance
   (node_runs.sh before reads them), and the split into seconds needs a clock in the rule.

5. Tests so far
   - Mac, both host builds (with and without assertions) and their unit tests: 872 tests, 0
     failed, 74 pending each (868 at the base; four are new, tests/test_device_rounds.cpp:
     merge_pair on equal rows, a negative, a larger row, unequal sizes, a crossing within
     and beyond the tolerance, a rounded image, a side -0, exact_multiple; the merges of the
     host loops against the engine's rule on a model with four buckets: same rows, sides and
     records; what the sub-step leaves to the engine; the composition with a batch of
     parallel_row records, with the structure check and points both ways).
   - The host loops on the 17 dumps of the Mac, as a look and no test of the branch: on the
     input model, and on the model that the cascade leaves against the engine's rule there.
     After the cascade the sub-step merges what the engine's rule merges on 15 of 17 (for
     example rd-rplusc-21 71,300 of 71,300, neos-4306827-ravan 10,088 of 10,088, kenana
     2,660 of 2,660); on unitcal_7 2,182 of 2,849 and on wachplan 26 of 46, where the rule
     goes on within its call as columns become singleton columns. No row with a key of
     another row failed the comparison, and no merge took from the tolerance, on any of the
     17. The structure check of the composed result (the sub-step on the input, then the
     engine) passes on all 17.
   - The same on 8,000 small generated models with buckets of proportional rows (a look, not
     a campaign of the branch): no status differs from the engine's, no structure check
     fails; of the 6,462 with a model, 6,423 end with the reduced model of the engine alone,
     39 with another one (a pair that one order leaves and another merges).
   - device/src/rounds.cu parses with the local clang in CUDA mode against stub headers of
     the runtime and of CUB (host side and device side). It has NOT been compiled by nvcc.
   - device/test/rounds_parallel_test.cpp (the phase with the sub-step alone against the host
     loops on three generated models: records in order, the model that is left, a second
     run, staged transfers, one helper thread) has NOT run. Its logic ran on the Mac against
     a stand-in of the device library that plays the phase with the host loops: 54 checks.

6. Not done, not verified
   - Everything on a device: the build with nvcc, the device CTest (12 tests with the new
     one), gprs_check on the 284 dumps, the solver checks on the 31, the result comparison
     against the base, determinism, staged against locked, every second.
   - Whether the sub-step pays. What the stored runs say: of the 1.135 s of the host rule on
     the nine, 0.170 s (usafa) are merges of the kind it makes. Its own cost is a walk over
     the entries and a sort of the rows in the first round of every instance and in the
     later rounds that the repeat rule lets through; not measured.
   - No account of the tolerance in the phase (section 3), no chain for a pair that is left,
     no merge of rows that are parallel within the tolerance only, no subtraction.
   - One thread walks a bucket: a bucket of very many rows is slow (each step is a few
     hundred operations). Not measured.
   - The device test covers the sub-step alone; with the other sub-steps it is checked only
     by the runs on the dumps.

Repeat
   On the node (inside the dev container), with the scripts of this directory copied to
   $DEPS/results/hybrid/step8: node_chain.sh <node tag> <commit> before ctest equal check
   time tables, then node_runs.sh <node tag> solver.

7. The run on a device (viking-prod-648, 2026-11-30 22:04 to 2026-12-01 00:19 UTC)
   Node: a shared machine, Xeon Platinum 8480C, 28 CPUs of it for the job, one H200 on PCIe
   gen 5 x16; load average 2 to 23 with the runs of this step (other jobs run on the
   machine). The build ran before on ipp2-0708 (Xeon Silver 4314), where the reservation
   ended nine minutes later: nvcc compiled rounds.cu at the first try, the host tests gave 872
   tests, 0 failed, 74 pending, and the new device test passed. No second of this section
   compares with a second of another node, and no ratio against the HiGHS reference is given.
   - Device CTest (vp648/ctest_vp648.txt): 12 tests, 11 passed, warm_up_test skipped (as at
     the base, where it is the eleventh).
   - Results (vp648/equal_vp648.txt; one pass with the hash, four instances side by side):
     switch off against the base: equal (status, sizes, hash) on 283 of 284; the one left is
     usafa, whose run ended with SIGSEGV (section 8) and whose repeat is equal.
     Switch on against the base: nine 8 of 9 the same hash (the ninth is square47: SIGSEGV,
     its repeat is equal); dev 35: 28 the same hash, 33 the same sizes, fewer nonzeros 1,
     more 1; bench 240: 213 the same hash, 233 the same sizes, fewer nonzeros 6, more 1
     (rd-rplusc-21, +10 of 352,274); nonzeros of the 240 in sum -26,200 (-0.026%). Above
     0.5%: lectsched-5-obj 46,173 against 71,848 (-35.7%; not looked into), rocI-4-11
     -0.9%. Rows merged by the sub-step: nine 1,400,173 on 4 instances, dev 116,951 on 17,
     bench 425,637 on 69; no row with the key of another row failed the comparison.
     A second run, --transfer staged and --transfer-threads 1: equal to the first on all
     instances that ended (283 of 284 each; square47 is the run above).
   - Checks without a solver, the sub-step on (vp648/check_*.txt): nine 9 instances, 8 with
     a usable point, hawaiiv10-130 without one (the known exception); dev 31 instances, 0
     failed; bench 240 instances, 0 failed (184 with a usable point). The dev list of the
     check has 31 of the 35 dumps; of the other four, three are in the 240 and
     neos-3230511-yuna is in no list. Solver checks on the 31 (vp648/check_solver_dev.txt):
     31 with a usable point, 0 failed.
   - Seconds (vp648/tables_vp648.txt; result_t::seconds, no hash, one process at a time,
     the smallest of three alternating passes; a = CPU tool of the new build, e2 = base,
     p0 = new build with --no-device-parallel-rows, p = new build):
       set                    a       e2       p0        p   p vs e2
       nine (9)          76.693    9.707    9.877    9.176   1.058x
       dev (35)          13.277    3.481    3.495    3.272   1.064x
       bench (240)       16.288    6.876    6.952    6.683   1.029x
       bench from 1e6    11.576    3.241    3.260    2.969   1.091x
     A second measurement of e2 and p in the passes of vp648/parts_vp648.txt: nine 9.425
     and 8.942, dev 3.463 and 3.248, bench 6.862 and 6.640.
     On the nine the gain is usafa (0.552 to 0.122: the engine gets 3.0 instead of 16.5
     million nonzeros) and dlr2 (2.159 to 2.047); the kernels of the sub-step take 0.048 s.
     The host rule goes from 1.603 to 1.314 s there: hawaiiv10-130 0.913 (3,667 merges and
     555 subtractions that the sub-step does not make) and t11nonreg 0.282 (subtractions)
     stay. On the 240, p against p0: 202 instances slower (+0.197 s in sum), 38 faster
     (-0.466 s); below 1e5 nonzeros (114) 0.985 to 1.063 s, from 1e5 to 1e6 (96) 2.706 to
     2.651, from 1e6 (30) 3.260 to 2.969.
     p0 against e2: 198 of the 240 slower, +0.076 s in sum (nine +0.17 s). Not looked into.
   - A first single pass on the nine (vp648/quick_vp648.txt) is no measurement: on waipa
     and hawaiiv10-130 the device sides took 10 to 123 s, in the output and in the host
     rule (the phases that write large fresh arrays with huge pages); the CPU tool, which
     asks for none, was not slower. Ten minutes later the same run took 4.0 s (6.9 s with
     --no-huge-pages) and the compaction counters of the kernel did not move. The node
     gives huge pages on request only (enabled and defrag: madvise). Reading, not shown:
     the request stalled while the free memory of the node was fragmented.

8. A SIGSEGV in the transfer layer (crash/)
   - Seen: 5 runs ended with signal 11 and no report: in the equality pass usafa (switch
     off) and square47 (switch on), in crash/stress_vp648 square47 (off and on, one after
     the other), in crash/stress3_vp648 square47 (off). All five are runs of the new build
     with the hash, by the runner with four instances side by side on the nine: 5 of 513
     such runs of the new build, 0 of 243 of the base. No crash in any other run: the
     other two sets of the equality pass (1,375 runs of the new build, 275 of the base),
     the timed runs with the part on (2,556 of the new build, 1,704 of the base, one
     process at a time), the two small instances alone (48 and 24), with ten processes
     side by side (1,000 and 500, stress2), with all threads on one CPU (60 and 30,
     starve), beside loops of the three largest instances (160 and 80, stress4), and 108
     runs of the new build under gdb.
   - The one backtrace (crash/backtrace_stress3.txt, by the preloaded handler segv_bt.c):
     a helper thread, in the work that link_t::make_pages(void*, size_t) hands to the
     helpers (device/src/transfer.cu: the pages of the whole block of the state, the part
     "block" of the locked mode), at a write to a page-aligned address. So a page of the
     block was not writable or not mapped any more when the helper reached it.
   - Not found: what unmaps the block before state_source_t::settle (the engine's rebuild
     works in place; src/memory.cpp unmaps a block when its last array is given back, or at
     a new reserve when no array was taken). Not shown: that the base is free of it (its
     code there is the same; 0 of 243 against 5 of 513 is no proof).
   - The part has a switch, --transfer-parts 15. Without it (vp648/parts_vp648.txt, three
     passes): base nine 9.425 to 10.469 s, dev 3.463 to 3.826, bench 6.862 to 7.192; new
     build nine 8.942 to 9.914. So the part is worth about a second on the nine and is no
     default to turn off.
