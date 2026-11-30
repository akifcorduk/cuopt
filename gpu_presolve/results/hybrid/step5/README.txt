Hybrid step 5: doubleton equations and singleton columns as bulk sub-steps of the device phase
==============================================================================================

Code      branch hybrid/step5 of the fork (base 46836d976, hybrid/main). The tools that ran were
          built from @BUILD@ (tools/m2_build.sh hy5, parts release and device, into
          $DEPS/build/m2_hy5). The later commits of the branch change scripts and this
          directory only.
Machine   @MACHINE@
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
     solver, twice (on ipp2-0047):
       default shares   nine: 9 reports, 1 failure; dev: 31 instances, 0 failures; the 240:
                        240 instances, 0 failures.
       both shares 0    nine: 9 reports, 1 failure; dev: 31, 0 failures; the 240: 240,
                        0 failures.
     The one failure, in both passes, is hawaiiv10-130 "solution_points, no usable point":
     its stored solution file has no usable point, as in every chain before; its 21 other
     checks pass. @CHECK_PHASE@
   - Solver checks of the recipe on the 31 of the dev set (LP relaxations 120 s, MIP of the
     reduced model 300 s with four threads, postsolve of its solution into the original
     model, optimum against the known one): @SOLVER@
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
       blp-ar98  The engine strengthens 21,242 coefficients (row tightening) before it
                 takes its 207 singleton columns. The first round of the phase has no bounds
                 for the continuous columns when its row tightening runs (they are the last
                 sub-step of a round), so that sub-step finds nothing; the singleton
                 sub-step then takes 212 columns, and the tightening of the second round
                 (22,182 edits) works on rows without their slack columns and leaves other
                 coefficients: 2 of the 4 parallel rows are not found, 2 rows and 2,438
                 nonzeros stay. Without row tightening (--off tightening) e has the sizes of
                 the CPU tool, and so has the phase without the new sub-steps and without
                 continuous bounds. With the new sub-steps off and continuous bounds for
                 every column the same model keeps 195,511 nonzeros (+8.8%, the loss that
                 step 4 reported for that setting). At the default shares the first round
                 stands for too little on this model, the phase is dropped and the sizes are
                 equal. blp-ic98 is the same model family (90 columns by saved rows).
       rocI-4-11 The loss of step 4, unchanged: with the bounds of continuous columns from
                 the phase, row tightening edits 5,873 coefficients and sides (1,814 with
                 integer bounds only) and the engine finds 648 parallel rows where the CPU
                 tool finds 707: 20 rows and 60 nonzeros; the other 4 rows, 4 columns and
                 8 nonzeros come with the first round of the phase in every variant.
     Both are orders of reductions, not wrong reductions: the checks pass on these models.
   - Determinism: four runs of e with the hash per instance (three passes, node_runs.sh det,
     and the pass of the sizes), four instances side by side: status, sizes, hash, phase,
     rounds and the counts of aliases and saved-row columns are equal on every one of the
     284 instances (1,136 runs). Every state was built by the device. The phase was kept on
     7 of the nine, 24 of the 35 and 149 of the 240; it wrote aliases on 2, 5 and 47
     instances and saved-row records on 2, 4 and 27 (with both shares 0, one run: kept on 9,
     32 and 202; aliases on 5, 12 and 75; saved-row records on 5, 11 and 60).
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
