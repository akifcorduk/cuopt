Hybrid step 5: doubleton equations and singleton columns as bulk sub-steps of the device phase
==============================================================================================

Code      branch hybrid/step5 of the fork (base 46836d976, hybrid/main). The tools that ran were
          built from 56791958d0b07ca381b4922208bce67331bd70de (tools/m2_build.sh hy5, parts
          release and device, into $DEPS/build/m2_hy5), once, on ipp2-0047; the same binaries
          ran on both nodes. The later commits of the branch change scripts, the table tool and
          this directory only; the node ran those scripts from the fork without a new build.
Machines  Two nodes, because the reservation of slot b ended in the middle of the step
          (2026-11-30 04:06 UTC), both inside the dev container of slot b, CUDA 12.9.86,
          g++ 14.4.0:
          ipp2-0047  48 CPUs (no model line was recorded in steps 1 to 4), one NVIDIA H200
                     (144 GB): the build, the checks without a solver (default and both
                     shares 0), the reduced sizes, the determinism passes, the runs by
                     column length of section 3.
          ipp2-0708  Intel(R) Xeon(R) Silver 4314 CPU @ 2.40GHz, one socket, 16 cores, 32
                     threads (lscpu), 251 GB, one NVIDIA H200 (144 GB, driver 615.71.10):
                     EVERY second of sections 4 to 6 (all five sides and the HiGHS
                     reference, which was run again here), and the solver checks.
          No table mixes seconds of the two nodes; the seconds of step 4 (ipp2-0047) are not
          comparable with those below, side d is the phase of step 4 run again on ipp2-0708.
Sets      nine  = $DEPS/csr_dumps (the nine largest, 16e6 to 257e6 nonzeros)
          dev   = $DEPS/csr_dumps_dev (35 dumps; 31 of them are the dev set of the checks)
          bench = $DEPS/csr_dumps_bench (the 240)
          "from 1e6" = from 1e6 nonzeros: all nine, 30 of the 240, 12 of the 35.
Sides     a  CPU        gprs_presolve (host tool), default options
          b  CPU huge   gprs_presolve --huge-pages
          c  hybrid     gprs_presolve_device --state-build device --start-filters (step 3)
          d  step 4     c with --device-rounds --no-device-doubleton --no-device-singleton-cols
                        --device-continuous-min-entries 8 (the phase as step 4 left it)
          e  all        c with --device-rounds (the two new sub-steps, every continuous column)
          Every timed side runs with --no-hash: the hash of the reduced model is a test
          instrument. The passes for sizes and determinism keep it.
          for the reduced sizes only: cpu_filters = gprs_presolve --start-filters
Times     seconds of the engine (result_t::seconds; for d and e the phase from the upload of
          the model plus the engine on what it left; without reading the dump), the smallest
          of three passes per instance and side; a pass runs a, b, c, d, e in turn on each
          dump, one process at a time, GPU idle (node_runs.sh time, tools/hybrid_step4_run.py).
          A split is that of the fastest pass of the instance.

Files
  tables.txt        every table below in full (tools/hybrid_step5_table.py)
  timing.csv        per set, instance and side: every item of the split
  sizes.csv, sizes_forced.csv   per instance: reduced sizes of the CPU tool with
                    --start-filters and of e, at the default shares and with both shares 0
  correctness.csv   per set, instance and pass of e with the hash: status, sizes, hash, phase
  check_*.txt       the lines of check/run_check.py (one per instance, then the counts):
                    large, dev, all = default shares; forced_* = both shares 0; solver_dev and
                    forced_solver_dev = the solver checks at the two settings
  check_phase.txt   per check set: statuses, what the phase did, checks passed and failed
  entries.txt       the continuous bounds by column length: sizes and seconds
  highs/*.csv       the summaries of the HiGHS reference runs on ipp2-0708 (nine: one pass;
                    the 30 of the 240 from 1e6 nonzeros: three passes)
  build_m2_hy5.txt  the build report of the tools that ran (checksums, compile lines)
  node_runs_log.txt the log of the node runs
  node_runs.sh, make_tables.sh   what ran on the node, and how the tables are made

1. What runs on the device now
   The phase of step 4 (device::presolve_rounds, device/src/rounds.cu) has two more sub-steps,
   each with its own switch (options_t::device_doubleton, device_singleton_cols; the flags
   --no-device-doubleton, --no-device-singleton-cols; GPRS_DEVICE_DOUBLETON and
   GPRS_DEVICE_SINGLETON_COLS in the environment of the check tool), on when the phase is on.
   A round has the order of a round of the engine:
       start, rows, forcing rows, propagation of the integer columns, row tightening,
       dual fixing, [compaction], doubleton equations, [compaction], singleton columns,
       propagation of the continuous columns, compaction
   - Doubleton equations. Every live equation with two entries in live columns names the
     column that leaves: the root choice of the alias forest for a tree of that one edge
     (integer above continuous, then the admissible direction, then more entries, then the
     smaller index) and the map of the edge with its integrality and drift tests. A column
     leaves by the smallest row that names it (atomic minimum), which makes every column
     point at most at one other; pointer jumping gives each column the parity of its distance
     to the end of its chain, and the columns at an odd distance leave. So no leaving column
     is the target of another substitution of the sub-step, a column can be the target of
     many, and a chain of n columns is gone after about log2(n) rounds. A cycle (columns
     whose chain has no end) is left to the engine.
     Applying: the bounds of the leaving columns go to their targets as candidates (largest
     lower, smallest upper, then bulk_bounds as for every sub-step); the costs are added per
     target in increasing index of the leaving column (a stable sort of the pairs by target,
     one thread per target, the cancellation rule of the engine); the offsets leave the
     sides as one compensated sum per row (the fold on the offsets); every entry gets the key
     (row, column after the substitution), one stable radix sort orders the entries of every
     row by column again, and the entries that meet in one column of a row are joined one
     after the other in their old order with the cancellation rule of the engine (two that
     cancel leave the row). Then the model is built again without the equations and the
     leaving columns (the compaction of step 4, which now takes a list of columns that leave
     without a fixed_col record and a list of live entries).
   - Singleton columns. One decision per row that holds a column with one entry, as visit()
     of the engine with its default order: the free singleton column of an equation with the
     smallest index that passes (cost quotient, implied_free on activities that were just
     summed, the integral form of an integer column, the growth tests with a growth factor
     per column that the phase carries through its compactions, finite new costs), else the
     zero-cost continuous singleton columns of a row with two finite sides together (the row
     keeps its other entries with the widened sides, or leaves when no side is left). The
     costs that pivots move are listed per entry in the order of the rows, sorted by column
     (stable) and added per column by one thread with the cancellation rule of the engine.
     Not built, and left to the engine: the free singleton column of an inequality
     (free_singleton_dual; an inequality with a singleton column that has a cost is not
     touched, so that the engine finds it as it would), the forcing column, a row that holds
     a term of a fixed column, and a row above 100,000 entries after three columns that
     failed in the part of the test that reads the row. The sub-step is off with any option
     of the family away from its default (singleton_order, zero_cost_one_sided,
     zero_cost_whole_row, growth_ratio, interval_start, side_guard_scale).
   - Continuous bounds last, and for every column. Step 4 tightened continuous columns from
     8 entries on, because an explicit bound that another row gave a column kept the
     singleton-column rule of the engine from taking it later (dlr2 +28.9% nonzeros). With
     the singleton columns in the phase and before the continuous bounds of a round, the
     reduced sizes are the same with 8, 3 and 1 entries (section 3), and 1 is the default now
     (options_t::device_continuous_min_entries).
   - The rounds go on after a compaction that keeps fixed columns (rows that cannot take
     their terms); step 4 ended them there. The two new sub-steps leave such rows alone.
   - A round also goes on when few findings took many entries out (the share of the entries
     in place of the share of the rows and columns), and the singleton sub-step applies when
     the entries that leave reach the share: two free singleton columns of sesia are two
     findings and 7.5 million entries.
   - The blocks of the input stay on the device until the first round has decided that the
     phase is kept, whatever was compacted before: a dropped phase still hands them to the
     state build.
   - Row tightening of the phase reads rows up to 2^24 entries (100,000 in step 4).
   One source for host and device: src/bulk_tests.hpp now also holds edge_map, better_root,
   transferred_bounds and merged_entry (called by src/alias_forest.cpp and alias_apply.hpp)
   and free_side_readable, pivot_cost, pivot_growth, interval_term_readable and
   preferred_value (called by src/rules_singleton_cols.cpp); row_rest, rest_guarded,
   implied_upper_end and implied_lower_end (implied.hpp) and integral_for, integral_term,
   integral_side, drift_within (integral.hpp) are GPRS_HD functions or templates over a state
   or a view. The host rules call them and do what they did. Not one source: the walk of the
   zero-cost columns of a row with its new sides (sgl_interval_of in rounds.cu follows
   zero_cost() of the engine line by line), and the order of the tests of a pivot (the device
   makes the tests that read the row last).
   Determinism: atomic minimum, maximum, or and integer sums; floating sums either one
   compensated sum per row (the fold) or one thread over a range that a stable sort ordered;
   positions by prefix sums.

2. Result and postsolve
   The phase writes its records in the layout of postsolve_t, in application order:
   pre_reduction_t (include/gprs/device_rounds.hpp) holds batches (kind, count) and per kind
   the arrays: fixed columns (with the cost that the column had when it was fixed: the phase
   moves costs now), aliases of origin doubleton (column, target, equation, scale, offset, in
   increasing index of the leaving column within a sub-step), and col_from_rows records
   (defined for a pivot, interval for the zero-cost columns) with their columns,
   coefficients, saved rows and saved entries, one record per row in the order of the rows,
   all in the indices of the input model. The singleton records are downloaded after each
   sub-step as arrays of the structs of postsolve.hpp. compose_result pushes the batches in
   order and then the records of the engine, mapped, with the ranges of its col_from_rows
   records behind those of the phase. The objective offset is one compensated sum over the
   records in order (fixed_offset): cost times value, cost times alias offset, cost quotient
   times side.
   Dual side: the new sub-steps add no finding that rests on a cost or lock argument
   (result_t::dual_findings counts the dual fixings of the phase as before). In primal-only
   mode the doubleton equations and the free singleton columns of equations run, the
   zero-cost columns only with options_t::primal_projections, as in the engine.
   gprs_check reads the composed stack as it reads the engine's (section 3).

3. Results (284 dumps: 9 + 35 + 240), all with the tools of the commit above
   - gprs_check_device with the device phase behind every presolve of the tool (default mode,
     primal-only mode and the cost variants; presolve status, structure check, crush check
     with the stored solution files; the recipes of tools/stage1c_engine_runs.sh), without a
     solver, twice (ipp2-0047):
       default shares   nine: 9 reports, 1 failure; dev: 31 instances, 0 failures; the 240:
                        240 instances, 0 failures.
       both shares 0    nine: 9 reports, 1 failure; dev: 31, 0 failures; the 240: 240,
                        0 failures.
     The one failure, in both passes, is hawaiiv10-130 "solution_points, no usable point":
     its stored solution file has no usable point, as in every chain before; its 21 other
     checks pass. Passed checks in each of the two passes: 274 on the nine, 975 on the 31,
     6,992 on the 240 (81, 248 and 2,480 skipped: no solver, no point). The phase was kept
     in 7, 21 and 149 of the reported presolves at the default shares and in 9, 28 and 202
     with both shares 0 (check_phase.txt).
   - Solver checks of the recipe on the 31 of the dev set (LP relaxations 120 s, MIP of the
     reduced model 300 s with four threads, postsolve of its solution into the original
     model, optimum against the known one), twice:
       default shares   31 instances, no failed check (1,170 checks passed, 53 skipped); the
                        phase was kept in 21 of the 31 presolves. 12 of the 31 results are
                        those that had ended on ipp2-0047 when its reservation ended, the
                        other 19 ran on ipp2-0708 (the runner reuses a result only with the
                        same binary, command and files).
       both shares 0    31 instances, no failed check (1,168 passed, 55 skipped); the phase
                        was kept in 28 of the 31 presolves; all on ipp2-0708.
     In both: LP relaxations optimal on both models on 25 instances, one or both at the time
     limit on 6 (triptim1, rd-rplusc-21, savsched1, neos-5114902-kasavu, supportcase19,
     neos-5052403-cygnet). MIP of the reduced model: optimal on 6 (ns1208400, wachplan,
     ns1830653, unitcal_7, piperout-d27, supportcase7), at the time limit on 22, and on 3
     HiGHS ran far past its limit and was left behind, as the tool does (var-smallemery-m6j6,
     neos-5116085-kenana, neos-5114902-kasavu). Every solution that the reduced MIP gave was
     postsolved and tested in the original model.
   - Reduced sizes of e against the CPU tool with --start-filters (one run each; sizes.csv,
     sizes_forced.csv):
       default shares
         nine   CPU rows 10,210,028, columns 10,332,257, nonzeros 521,462,905; e 10,207,148 /
                10,329,377 / 521,448,517 (-0.003%); 8 of 9 equal, dlr2 with 14,388 nonzeros
                fewer in e (10,885,155 against 10,899,543)
         dev    22,356,270 / 3,976,951 / 92,389,835 on both sides; 35 of 35 equal
         240    CPU 10,430,429 / 9,389,683 / 100,393,441; e 10,430,391 / 9,389,690 /
                100,393,694 (253 nonzeros more, +0.0003%); 235 equal, 2 with fewer nonzeros
                in e, 3 with more
       More than 0.5% more nonzeros: one instance, rocI-4-11 (11,726 against 11,658, +0.58%;
       rows 4,291 against 4,267, columns 2,358 against 2,354), as in step 4.
       both shares 0 (the phase kept on 9 of 9, 32 of 35 and 202 of the 240)
         nine   as above; dev 35 of 35 equal
         240    e 10,430,396 / 9,389,691 / 100,397,800 (+4,359 nonzeros, +0.004%); 233
                equal, 2 fewer, 5 more
       More than 0.5% more nonzeros: blp-ar98 (182,142 against 179,704, +1.36%), blp-ic98
       (176,409 against 174,745, +0.95%), rocI-4-11 (+0.58%).
     Why, for the largest (variants of the phase on the instance, one run each):
       blp-ar98  The engine strengthens 21,242 coefficients (row tightening) in its cascade
                 before it takes its 207 singleton columns. The row tightening of the phase
                 finds nothing on that state, in its first round and also with continuous
                 bounds from the phase (new sub-steps off: 82 bounds, 0 edits); the singleton
                 sub-step then takes 212 columns, and the tightening that follows (22,182
                 edits, on the device) works on rows without their slack columns and leaves
                 other coefficients: 2 of the 4 parallel rows are not found, 2 rows and 2,438
                 nonzeros stay. Without row tightening (--off tightening) e has the sizes of
                 the CPU tool, and so has the phase without the new sub-steps and without
                 continuous bounds. With the new sub-steps off and continuous bounds for
                 every column the same model keeps 195,511 nonzeros (+8.8%, the loss that
                 step 4 reported for that setting). Why the tightening of the phase finds
                 nothing where the engine's finds 21,242 was not looked into: the engine has
                 the bounds that rows imply for continuous columns at that point, the phase
                 has explicit bounds only. At the default shares the first round stands for
                 too little on this model, the phase is dropped and the sizes are equal.
                 blp-ic98 is the same model family (90 columns by saved rows).
       rocI-4-11 The loss of step 4, unchanged (11,726 nonzeros with and without the new
                 sub-steps). With the new sub-steps off: with the continuous bounds of the
                 phase its row tightening makes 5,873 edits against 1,814 with integer bounds
                 only, the engine then has 648 parallel-row findings against 707, and 20 rows
                 and 60 nonzeros more stay; the other 4 rows, 4 columns and 8 nonzeros come
                 with the first round of the phase in every variant.
     Both are orders of reductions, not wrong reductions: the checks pass on these models.
   - Determinism: four runs of e with the hash per instance (three passes, node_runs.sh det,
     and the pass of the sizes), four instances side by side: status, sizes, hash, phase,
     rounds and the counts of aliases and saved-row columns are equal on every one of the
     284 instances (1,136 runs). Every state was built by the device. The phase was kept on
     7 of the nine, 24 of the 35 and 149 of the 240; it wrote aliases on 2, 5 and 47
     instances and saved-row records on 2, 4 and 27 (with both shares 0, one run: kept on 9,
     32 and 202; aliases on 5, 12 and 75; saved-row records on 5, 11 and 60).
   - The host rules call the shared functions now, and their results did not change: the CPU
     tool with --start-filters of this build has the status, the sizes and the hash that step
     4 stored for it on all 284 dumps (its sizes_f3 against sizes_f1 of this step).
   - Device project with the build that ran: ctest -LE device_alone, 8 of 8 passed (250 s;
     ipp2-0708).
   - Host, on the Mac: both builds (with and without assertions) and their unit tests, 868
     tests, 0 failed, 74 pending each (864 at the base; four are new, tests/
     test_device_rounds.cpp: the composition with an alias batch between two batches of
     fixed columns and with a col_from_rows record in front of the engine's; the shared
     decisions of the doubleton equations and of the singleton columns).
   - The continuous bounds by column length (entries.txt; commit ba265d38, where the default
     was 8, the same kernels):
       reduced sizes against the CPU tool with --start-filters, default shares, one run
       each: the nine and the 35 are equal in all three settings (dlr2 with 14,388 nonzeros
       fewer); the 240: from 8 entries 236 equal, 2 fewer, 2 more (+271 nonzeros), from 3
       and from 1 entry 235 equal, 2 fewer, 3 more (+253); above 0.5% rocI-4-11 only, in
       all three.
       seconds on the nine, one pass, one process at a time, --no-hash (ipp2-0047): from 8
       entries 16.199, from 3 entries 14.485, every column 13.775 (hawaii 5.009, 3.752,
       3.447; dlr2 3.691, 3.224, 2.851).
     With the sub-steps in the other order (doubleton and singleton columns before the
     cascade; commit a8fa75f6) the 240 kept 4,406 nonzeros more at the default shares
     (blp-ar98 and blp-ic98, which that order does not drop); the order of the engine is the
     one that was kept.

4. Times (seconds; ipp2-0708; smallest of three alternating passes; no side computes the hash)

   set                         a CPU  b CPU huge  c hybrid  d step 4   e all  e vs a  e vs b  e vs c  e vs d  HiGHS this node  HiGHS / e
   nine (9)                   90.864      71.441    49.452    39.683  17.196   5.28x   4.15x   2.88x   2.31x          814.160      47.3x
   dev (35)                   15.635      12.793     6.227     6.141   5.648   2.77x   2.27x   1.10x   1.09x                -          -
   dev from 1e6 (12)          14.721      12.023     5.724     5.574   5.070   2.90x   2.37x   1.13x   1.10x                -          -
   bench (240)                20.104      17.080    11.272     9.236   8.403   2.39x   2.03x   1.34x   1.10x                -          -
   bench from 1e6 (30)        13.809      11.698     7.480     5.201   4.453   3.10x   2.63x   1.68x   1.17x          162.949      36.6x

   HiGHS: the Stage 1 reference of step 1 (build diag2, variant stage1c, presolve seconds of
   baseline_tool, one process at a time) run again on ipp2-0708 after the timed passes
   (node_runs.sh highs9, highs30): one pass on the nine (814.160 s; 25 minutes with the
   reading of the MPS files) and three passes on the 30 of the 240 from 1e6 nonzeros (the
   smallest per instance: 162.949 s; the passes took 292, 268 and 269 s). The figures of
   step 1 (673.820 s and 130.690 s) are from ipp2-0047 and are in no table here. The 35 have
   no reference run.
   The seconds of d and e are those of the phase (from the upload of the model to the reduced
   model on the host, with the records and the composition) and those of the engine on the
   model it left. The one-off cost of a device process (context, warm-up) is in no figure, as
   before. A pass took 903, 829 and 838 s.

   The phase of e was kept on 7 of the nine, 24 of the 35 and 149 of the 240 (22 of the 30).
   It fixed 43.1 million columns on the nine, took 7.06 million by an alias and 7.47 million
   by saved rows (dlr2 and sesia); on the 240: 1.84 million fixed, 457 thousand by alias,
   99 thousand by saved rows.
   Where e is slower than d: the two sub-steps look for findings on every model and apply
   them where they reach the share. On the nine 5 instances lose 0.041 s together
   (t11nonreg +0.024, usafa +0.009); on the 35: 23 instances, 0.073 s; on the 240: 193
   instances, 0.573 s (3 ms each on the mean, the largest nw04 +0.019 s), against 1.41 s
   that the other 47 gain. e is slower than c, the hybrid without a phase, on 2 of the nine
   (0.099 s: the two dropped phases, waipa +0.060, motru +0.038), 24 of the 35 (0.245 s) and
   183 of the 240 (1.142 s; bab2 +0.071, bab6 +0.053).

5. The nine per instance (seconds; ipp2-0708)

   instance                  nnz   a CPU  b CPU huge  c hybrid  d step 4  e all  e vs a  e vs d    HiGHS  HiGHS / e        phase  rounds
   neos-4535459-waipa  256963402  17.136      10.509     4.076     4.131  4.136   4.14x   1.00x  133.299        32x  below_share       1
   hawaiiv10-130       183263061  16.611      13.101     6.867     6.654  4.663   3.56x   1.43x  216.102        46x         kept       4
   dlr2                 78091589  17.622      14.328    12.727    12.188  3.221   5.47x   3.78x   95.006        29x         kept       5
   neos-4332810-sesia   47513027  21.484      18.605    16.621    12.507  0.938  22.90x  13.33x  169.057       180x         kept       4
   t11nonreg            46841437   7.041       6.016     4.586     1.632  1.656   4.25x   0.99x   70.797        43x         kept       2
   square47             27329856   2.302       1.941     1.392     0.208  0.208  11.07x   1.00x   30.263       146x         kept       2
   neos-3740487-motru   26433474   5.097       3.957     1.501     1.539  1.539   3.31x   1.00x   43.543        28x  below_share       1
   a2864-99blp          20078717   1.604       1.313     0.867     0.072  0.074  21.62x   0.97x   37.023       499x         kept       2
   usafa                16485102   1.967       1.672     0.815     0.752  0.761   2.59x   0.99x   19.070        25x         kept       2

   what the device phase of e removed, and what the engine got (model) and left (reduced)
   instance            rows removed  cols fixed  aliases  cols by saved rows  records  nnz removed  model rows  model cols  model nnz  reduced rows  reduced cols  reduced nnz
   hawaiiv10-130             139625        6787        0                   0        0      2127202     1248427      678343  181135859       1234274        665838    180919548
   dlr2                     3638630    27618761   531446             7470346  1028750     66401527     3494296     3247554   11690062       3245851       3232458     10885155
   neos-4332810-sesia      19472495    13875284  6531927                   2        2     46409950      439616      275274    1103077        365798        236973       937449
   t11nonreg                   4437     1314476        0                   0        0     13536127       22938     3282429   33305310         22605       3269027     32435856
   square47                   59297       59297        0                   0        0     18858854        2294       35733    8471002          2294         35733      8471002
   a2864-99blp                 1224      186963        0                   0        0     18696317       20893       13824    1382400         20669         13824      1378816
   usafa                          1           3        0                   0        0            3     1377560      228645   16485099        216408        225572      3025062

   findings of the device phase of e by sub-step
   instance            start      rows  forcing  propagation  tightening  dual fixing  doubleton  singletons
   hawaiiv10-130           0    142564     1242        93274         954         4610          0           0
   dlr2                    0   5776353    88383      2161470       33072     26008007     572045     8148142
   neos-4332810-sesia      0  12940566        0         3436    13001738     13875284    6531929           4
   t11nonreg            4548     12276  1306177         4218           0            0          0           0
   square47                0    177891        0           43           0            0          0           0
   neos-3740487-motru      0         0        0            0        5028            0          0           0   (dropped)
   a2864-99blp             0        67   188137            0           0            0          0           0
   usafa                   0         1        0            0      226919            3          0           0
   (doubleton: the substitutions and the bounds and fixings that they hand on; singletons:
   the columns that leave and the rows that leave with them)

   what e spends
   instance            phase  upload  kernels  compact  download  compose  state  filters  rules  storage  finish  total
   neos-4535459-waipa  0.333   0.291    0.037    0.000     0.000    0.000  2.026    0.035  0.081    0.000   1.658  4.136
   hawaiiv10-130       0.952   0.211    0.155    0.030     0.544    0.004  1.439    0.073  1.018    0.000   1.176  4.663
   dlr2                1.817   0.189    0.307    0.081     0.840    0.318  0.293    0.173  0.746    0.003   0.171  3.221
   neos-4332810-sesia  0.814   0.151    0.143    0.049     0.165    0.276  0.036    0.021  0.033    0.016   0.016  0.938
   t11nonreg           0.287   0.064    0.063    0.007     0.122    0.022  0.318    0.037  0.730    0.001   0.272  1.656
   square47            0.072   0.032    0.007    0.002     0.027    0.001  0.066    0.002  0.001    0.000   0.067  0.208
   neos-3740487-motru  0.069   0.046    0.017    0.000     0.000    0.000  0.418    0.202  0.493    0.000   0.343  1.539
   a2864-99blp         0.049   0.024    0.008    0.003     0.008    0.002  0.014    0.002  0.000    0.000   0.010  0.074
   usafa               0.115   0.023    0.013    0.006     0.065    0.003  0.183    0.067  0.292    0.074   0.026  0.761

   the largest items of e
   neos-4535459-waipa  state build 2.026, finish 1.658, device phase 0.333
   hawaiiv10-130       state build 1.439, finish 1.176, device phase 0.952, parallel_rows 0.797
   dlr2                device phase 1.817, propagation 0.412, state build 0.293, finish 0.171
   neos-4332810-sesia  device phase 0.814, state build 0.036
   t11nonreg           state build 0.318, device phase 0.287, parallel_rows 0.277, finish 0.272, propagation 0.213
   square47            device phase 0.072, finish 0.067, state build 0.066
   neos-3740487-motru  state build 0.418, finish 0.343, propagation 0.222, doubleton 0.128
   a2864-99blp         device phase 0.049, state build 0.014, finish 0.010
   usafa               parallel_rows 0.277, state build 0.183, device phase 0.115, storage 0.074

   What happened where:
   - sesia (12.507 to 0.938 s): the round order of the engine on the device does the whole
     model. Round 1: 13.0 million rows tightened, 6.53 million doubleton substitutions (0.03 s
     of kernels with the sort of 47.5 million entries), then the two free singleton columns
     of the two rows with 3.7 million entries each; without those rows 13.9 million columns
     lose their locks, and dual fixing and the row rules of the following rounds take them.
     The engine gets 1.10 of 47.5 million nonzeros and needs 0.12 s. Of the 0.81 s of the
     phase 0.28 s are the composition (20.4 million records pushed one by one).
   - dlr2 (12.188 to 3.221 s): 572 thousand substitutions, 7.47 million columns by 1.03
     million saved-row records (1,028,750 rows decided in five rounds), 27.6 million columns
     fixed, 66.4 of 78.1 million nonzeros gone before the engine starts; reduced model 14,388
     nonzeros smaller than the CPU tool's. Of the 1.82 s of the phase 0.84 s are downloads
     (the records of 7.47 million columns with their saved rows, and 27.6 million fixed columns) and 0.32 s the composition.
   - hawaii (6.654 to 4.663 s): no column family; the gain is the continuous bounds for
     every column (host propagation 1.979 to 0.065 s), which the singleton sub-step makes
     safe for the sizes.
   - waipa, motru: dropped after one round, as in step 4. t11nonreg, square47, a2864, usafa:
     nothing for the new sub-steps; e is d within 0.03 s.

6. The split of e (seconds; ipp2-0708; each side its fastest pass per instance)

                                  nine (9)                             bench from 1e6 (30)                  bench all (240)
                                  b huge  c hybrid  d step 4    e all   b huge  c hybrid  d step 4   e all   b huge  c hybrid  d step 4   e all
   device phase                                        3.991    4.510                        0.742   1.034                        1.835   2.831
     upload                                            1.007    1.030                        0.168   0.168                        0.250   0.249
     kernels                                           0.464    0.750                        0.232   0.337                        0.684   1.216
       start                                           0.014    0.014                        0.023   0.023                        0.164   0.166
       free sizes, activities                          0.171    0.159                        0.029   0.037                        0.104   0.136
       rows                                            0.003    0.003                        0.002   0.002                        0.011   0.013
       forcing rows                                    0.030    0.030                        0.016   0.016                        0.027   0.028
       propagation                                     0.096    0.074                        0.027   0.031                        0.130   0.164
       tightening                                      0.064    0.076                        0.126   0.131                        0.213   0.232
       dual fixing                                     0.087    0.074                        0.009   0.010                        0.036   0.046
       doubleton equations                             0.000    0.076                        0.000   0.026                        0.000   0.121
       singleton columns                               0.000    0.244                        0.000   0.061                        0.000   0.309
     compaction                                        0.106    0.177                        0.046   0.110                        0.154   0.338
     download                                          1.703    1.771                        0.199   0.286                        0.340   0.475
     composition                                       0.657    0.626                        0.014   0.021                        0.025   0.036
     rest                                              0.054    0.156                        0.084   0.112                        0.381   0.516
   state build                    20.143     9.077     7.567    4.791    3.483     1.539     1.061   1.049    4.722     2.448     1.797   1.752
     kernels                                 0.129     0.122    0.088              0.019     0.015   0.014              0.053     0.046   0.046
     transfers                               5.331     4.018    2.989              0.922     0.565   0.559              1.364     0.889   0.869
     device memory                           0.061     0.047    0.041              0.072     0.046   0.045              0.260     0.156   0.149
     host part                    20.143     3.556     3.380    1.674    3.483     0.525     0.435   0.430    4.722     0.770     0.706   0.688
   filter kernels                            0.113     0.102    0.067              0.139     0.132   0.131              0.237     0.222   0.219
   filter download                           0.554     0.527    0.179              0.127     0.124   0.124              0.214     0.232   0.224
   applying the filters                      1.419     1.233    0.366              0.239     0.216   0.211              0.404     0.359   0.342
   start step                      0.251     0.246     0.224    0.046    0.032     0.032     0.028   0.026    0.058     0.057     0.047   0.044
   row_rules                       2.962     2.475     0.909    0.026    0.768     0.629     0.114   0.061    1.023     0.816     0.155   0.078
   propagation                    10.684     6.769     4.109    0.916    2.529     1.541     0.895   0.264    3.699     2.144     1.346   0.510
   tightening                      6.156     4.143     0.938    0.127    1.130     0.558     0.171   0.114    1.702     0.810     0.287   0.177
   doubleton                       4.215     4.192     4.181    0.234    0.220     0.188     0.181   0.101    0.614     0.554     0.536   0.211
   parallel_rows                  11.830     5.432     3.243    1.584    1.573     0.581     0.361   0.298    2.414     0.898     0.579   0.438
   dual_fixing                     2.186     2.150     1.888    0.019    0.065     0.047     0.035   0.033    0.126     0.089     0.046   0.038
   simple_probing                  0.220     0.174     0.126    0.025    0.209     0.175     0.174   0.153    0.281     0.232     0.224   0.196
   singleton_cols                  5.496     5.313     5.074    0.450    0.141     0.124     0.105   0.064    0.295     0.250     0.217   0.148
   dual_cols, parallel_cols        0.140     0.184     0.118    0.015    0.013     0.013     0.010   0.008    0.023     0.023     0.018   0.014
   storage                         3.042     3.025     1.562    0.094    0.886     0.883     0.184   0.106    1.130     1.124     0.342   0.177
   finish (output)                 3.830     3.873     3.864    3.739    0.633     0.647     0.663   0.672    0.969     0.945     0.983   0.996
   other                           0.286     0.312     0.026    0.009    0.016     0.018     0.005   0.004    0.026     0.029     0.011   0.009
   total                          71.441    49.452    39.683   17.196   11.698     7.480     5.201   4.453   17.080    11.272     9.236   8.403

   transfers = upload + download of the state build; rest of the phase = the work arrays, the
   copies of the bounds, the read-backs of the counters; the calls that allocate and free
   device memory for the phase (0.182 s on the nine, 0.609 s on the 240) are inside
   compaction, kernels and rest. The 35 are in tables.txt.

   What the numbers say:
   - The host rules of the nine fall from 20.6 s (d) to 3.4 s (e): singleton columns 5.07 to
     0.45, doubleton 4.18 to 0.23, propagation 4.11 to 0.92, dual fixing 1.89 to 0.02,
     parallel rows 3.24 to 1.58, row rules and tightening 1.85 to 0.15. State build, filters
     and storage shrink with the model that the engine gets: 7.57 to 4.79, 1.86 to 0.61,
     1.56 to 0.09 s.
   - The phase costs 0.52 s more than in d on the nine (3.99 to 4.51 s): kernels +0.29
     (singleton columns 0.24, doubleton 0.08), compaction +0.07, rest +0.10; download and
     composition stay where they were, because the records that the engine wrote and
     the composition mapped in d (27 million fixed columns of dlr2, 14 million of sesia) are
     records of the phase in e.
   - All kernels of the phase are 0.75 s of the 17.2 s on the nine, 1.22 of 8.40 s on the 240.
   - On the 240 the gain of e over d is 0.83 s (9.24 to 8.40): the phase costs 1.00 s more
     (kernels +0.53, compaction +0.18, rest +0.14, download +0.14), the host rules lose 1.60 s
     (propagation 0.84 with the continuous bounds of every column, doubleton 0.33), storage
     0.17 s.

7. The largest remaining block
   On the nine, e spends 17.2 s: 5.79 s moving arrays between host and device (upload 1.03
   and download 1.77 of the phase, 2.99 of the state build), 3.74 s in the output path of
   the engine (finish), 3.40 s in host rules (parallel rows 1.58, propagation 0.92,
   singleton columns 0.45), 1.67 s in the host part of the state build, 0.63 s composing
   the result, 0.75 s in all kernels of the phase. The transfers are the largest block (34%),
   and with the output path (22%) more than half of the time: both are copies of the model,
   not reductions. waipa shows it alone: its phase is dropped, and 3.68 of its 4.14 s are
   state build and output of a model that no rule changes; hawaii spends 2.62 of 4.66 s there.
   What would take it: (1) the state copies of the engine from the device blocks of the phase
   and no host copy of the reduced model before the engine needs one (step 4 named it; on a
   kept phase the model is downloaded and then uploaded again in parts by the state build);
   (2) the reduced model written once, by the device, where the engine changed little after
   the phase (sesia, dlr2: the engine removes 15% and 7% of what it gets); (3) the records of
   the phase downloaded as the arrays of postsolve_t (structs with the kind order implied by
   the batches) so that the composition moves vectors and maps only what the engine added:
   0.63 s on the nine, 0.28 of the 0.94 s of sesia; (4) parallel rows on the device, the
   largest host rule left (1.58 s; hawaii 0.80, t11nonreg and usafa 0.28 each).
   Outside the nine the picture is flatter: on the 240 the phase is a third of e (2.83 of
   8.40 s), of which 0.61 s are calls that allocate and free device memory and 0.52 s the
   rest (work arrays, copies of the bounds, read-backs of the counters): a pool for the
   blocks of the phase and fewer read-backs would pay there, and the find kernels of the two new sub-steps (0.43 s over 240 instances)
   should be skipped on models without an equation of two entries or a column of one.

8. Not done, not verified
   - Of the singleton family the phase has the free singleton column of an equation and the
     zero-cost singleton columns of a row. Not built: the free singleton column of an
     inequality (free_singleton_dual: the engine still finds 847 of them on dlr2 after the
     phase, beside 2,876 free singleton columns of equations) and the forcing column (dlr2,
     sesia and hawaii have none). Parallel rows on the device were not started.
   - The doubleton sub-step decides per equation (the forest of the engine decides per tree),
     takes a chain over several rounds and leaves cycles to the engine; the engine finds
     9,953 more substitutions on sesia after the phase and 3,467 on dlr2 (0.01 and 0.07 s).
   - Not one source with the engine: the walk over the zero-cost columns of a row
     (sgl_interval_of follows zero_cost() line by line), the order of the tests of a pivot,
     and the budget of saved entries (the phase holds all its saved entries below
     options_t::saved_row_factor times the nonzeros of the input, the engine counts only
     those of rows that stay). The growth factors that the phase gave the columns are not
     handed to the engine: it starts at 0 on the model that the phase left, as a presolve of
     the reduced model would.
   - With both shares 0 two models lose reductions that the default shares do not lose
     (blp-ar98 +1.36%, blp-ic98 +0.95%; section 3): the singleton sub-step takes columns
     before a row tightening that the engine makes first, and why the tightening of the
     phase does not find those rows was not looked into. The form of the engine (bounds that
     a row implies kept apart from the explicit ones until make_explicit) is not built.
   - No test of the phase kernels in the device test suite: the phase is checked by gprs_check
     on the 284 dumps (twice), by the solver checks on the 31, by the reduced sizes against
     the CPU tool and by the determinism passes. No random models (by the rules of the
     step), no build with assertions of the device project at this commit, no CCCL 3 build.
     The unit tests of the host (composition, shared decisions) run on the Mac only.
   - Side d is the code of this step with the two sub-steps off and continuous bounds from 8
     entries, not the binary of step 4: its round has the continuous bounds last, goes on
     after a compaction that keeps fixed columns, and tightens rows up to 2^24 entries.
   - The thresholds leave work to the engine that the device could do: on hawaii the
     singleton sub-step reads 78 thousand rows with a singleton column over its four rounds
     and applies nothing, because what it finds takes less than the share of the entries out;
     the engine then takes 12,319 singleton columns there (0.13 s).
   - The settings were picked, not tuned: the shares of step 4, the threshold of the
     doubleton sub-step (the round share of the rows and columns) and of the singleton
     sub-step (the round share of the nonzeros).
   - One thread per row reads a row with a singleton column (sesia has two of 3.7 million
     entries; their pivot is the first singleton column, and the other entries are saved by
     a walk). A model with many long rows whose singleton columns fail late would make that
     kernel slow; whether a dump reaches the cap (three late failures above 100,000 entries)
     was not measured.
   - The doubleton rewrite takes about 37 bytes per entry on the device beside the model
     (two key and two value buffers of the sort, the new column array, the live flags), the
     blocks of the input are held until the first round has decided, and none of it is in a
     size plan or under a byte budget. A failed allocation drops the phase; not provoked.
   - options_t::time_limit is not read inside the phase.
   - The two nodes: correctness on ipp2-0047 and ipp2-0708, seconds on ipp2-0708 only. The
     seconds of steps 1 to 4 were taken on ipp2-0047 and are in no table here.

Repeat
   On the node (inside the dev container), after tools/m2_build.sh hy5 <commit> with
   M2_PARTS="release device" M2_TARGETS=gprs_presolve M2_CTEST_ARGS="-R flags_check":
   results/hybrid/step5/node_runs.sh <tag> sizes sizes_forced det check check_forced, then
   alone on the node node_runs.sh <tag> time highs9 highs30, then node_runs.sh <tag> solver
   solver_forced ctest, then make_tables.sh <tag>. The runs by column length:
   node_runs.sh <tag> entries_sizes entries.
   What ran here: tag f1 with the build of 56791958; sizes, det, check, check_forced and the
   pass of sizes_forced (by hand, the command of the step) on ipp2-0047 with node_runs.sh of
   56791958; time, highs9, highs30, solver, solver_forced and ctest on ipp2-0708, the last
   five with node_runs.sh of fff96f7c written beside the results (no new build); the tables
   with make_tables.sh and the table tools of the same commit.
