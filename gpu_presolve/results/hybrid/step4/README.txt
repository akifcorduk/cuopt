Hybrid step 4a: a device phase that applies reductions in bulk before any host state exists
============================================================================================

Code      branch hybrid/step4 of the fork (base c8302db9d, hybrid/main). The tools that ran were
          built from ff98f33837144ef1e2f7f2f611f83132a11ad415 (tools/m2_build.sh hy4, parts
          release and device, into $DEPS/build/m2_hy4). The later commits of the branch change
          scripts, this directory and one figure of the report: result_t::seconds of a call
          with the phase (section 4); the head was built and run once more at the end
          (section 3).
Machine   ipp2-0047, dev container of slot b: 48 CPUs, one NVIDIA H200 (144 GB), CUDA 12.9.86,
          g++ 14.4.0. GPU idle and one process at a time in the timed passes. The load average
          of the node was 7.3 when they started (the forced checks had just ended) and 2.8 at
          the start of the step after them: work in other containers, as in step 3.
          2026-11-30.
Sets      nine  = $DEPS/csr_dumps (the nine largest, 16e6 to 257e6 nonzeros)
          dev   = $DEPS/csr_dumps_dev (35 dumps; 31 of them are the dev set of the checks)
          bench = $DEPS/csr_dumps_bench (the 240)
          "from 1e6" = from 1e6 nonzeros: all nine, 30 of the 240, 12 of the 35.
Sides     a  CPU        gprs_presolve (host tool), default options
          b  CPU huge   gprs_presolve --huge-pages
          c  hybrid     gprs_presolve_device --state-build device --start-filters (step 3)
          d  hybrid + device phase   c with --device-rounds, at its defaults
          for the reduced sizes only: cpu_filters = gprs_presolve --start-filters
Times     seconds of the engine (result_t::seconds; for d the phase from the upload of the model
          plus the engine on what it left; without reading the dump), the smallest of three
          passes per instance and side; a pass runs a, b, c, d in turn on each dump of the
          nine, the 35 and the 240 (node_runs.sh, tools/hybrid_step4_run.py). A split is that
          of the fastest pass of the instance.

Files
  tables.txt        every table below in full (tools/hybrid_step4_table.py)
  timing.csv        per set, instance and side: every item of the split
  sizes.csv         per instance: reduced sizes of the CPU tool with --start-filters and of d,
                    status, phase kept or dropped, rounds, hash equal
  correctness.csv   per set, instance and pass of d: status, sizes, hash, phase, rounds
  check_*.txt       the lines of check/run_check.py (one per instance, then the counts):
                    large, dev, all = default shares; forced_* = both shares 0; solver_dev
  check_phase.txt   per check set: statuses, what the phase did, checks passed and failed
  entries.txt       the one pass with other column lengths of the continuous bounds
  build_m2_hy4.txt  the build report of the tools that ran (checksums, compile lines)
  node_runs_log.txt the log of the node runs
  node_runs.sh, make_tables.sh   what ran on the node, and how the tables are made

1. What runs on the device now
   With options_t::device_rounds (--device-rounds; off by default in the library) a device tool
   calls device::presolve_rounds (device/include/gprs/device/rounds.hpp, device/src/rounds.cu)
   in place of presolve(model, options, source):
   - The model goes to the device once (nine arrays, cudaMalloc blocks of the phase). The
     sub-steps write copies of the bounds and the sides, and the coefficients get a copy before
     row tightening first writes one, so the uploaded arrays stay as they are while nothing
     is kept.
   - Rounds of sub-steps, each "find on the state as it is, then apply every finding of the
     sub-step", with the free sizes of the rows (a walk over the entries) and both activities
     (launch_fold of the state build, on the bounds of the moment) computed again whenever a
     sub-step changed something:
       start        the start step of presolve(): integer bounds rounded, crossing bounds and
                    sides within the tolerance closed, columns with lower == upper fixed
       rows         empty and redundant rows deleted; a singleton row deleted and its two
                    bounds given to the column as candidates
       forcing      forcing rows deleted, their free columns marked for the bound that gives
                    the activity; one thread per row reads the entries of a row that passes
                    the test on its gap
       propagation  the candidate of every entry (a walk, 32 slots per thread): for an integer
                    column rounded as the engine does; for a continuous column with at least
                    options_t::device_continuous_min_entries (8) entries as the engine does once
                    bounds are explicit (the candidate moved outward by its slack, taken when
                    it beats the bound by more than the step)
       tightening   an integer row scaled to integers and its sides rounded, or the
                    coefficients of a row with one finite side strengthened; each row is edited
                    by its own thread; a row with a term of a fixed column waits for the
                    compaction
       dual fixing  the locks of the live columns from the live rows (a walk, integer sums),
                    then every column without a down- or up-lock and the matching cost sign
     A finding of one sub-step is valid for the state it was found on, and the findings of
     different families are never mixed in one application.
   - What several findings give one column is merged by a maximum (lower candidates), a
     minimum (upper candidates) or an or (the two bounds that forcing rows ask for); counts
     are integer sums over 1,024 cells; the fixed columns of a round are listed by a prefix
     sum. No result depends on the order of the threads.
   - The tests are the engine's. src/bulk_tests.hpp (new) holds as GPRS_HD functions what was
     inside host rules, and the host rules call them now: the bounds of the start step
     (start_bounds; presolve.cpp), the gaps of a row with the infeasible and the redundant
     test (row_gaps) and the bounds of a singleton row (singleton_bounds; rules_rows.cpp), the
     strengthening of a row with its new side (strengthening, strengthens_entry,
     strengthened_side; rules_tightening.cpp), the decision of dual fixing (dual_fix;
     rules_dual_fixing.cpp). forcing() and forcing_entries_t::add (forcing.hpp) are GPRS_HD
     now. The kernels also call what step 3 shared: candidate_of_finite_rest, candidate_slack,
     improvement_step, bound_rounding (implied.hpp), integral_factor and round_side
     (tightening_parts.hpp), entry_flags (filter_tests.hpp). bulk_bounds is the one new
     decision: the best lower and upper candidate of a sub-step become the bounds of the
     column as tighten_lower followed by tighten_upper would leave them; it is stricter in one
     case (candidates that cross by more than the tolerance are infeasible also when the lower
     one fixes the column first), which a unit test states.
   - A round that deleted a row or fixed a column ends with a compaction on the device: the
     terms of the fixed columns leave the finite sides of their rows as one compensated sum
     per row (launch_fold on the fixed values as both bounds, then dd_residual, as
     reduced_model of the engine), flags and four exclusive scans (cub) give the new indices,
     and rows, columns and entries move into new blocks with the maps to the input model; the
     fixed columns and their values are appended to the record arrays. A row whose sides or
     fixed terms are above feasibility / side_error (1e8) keeps its fixed columns in the
     model, and the rounds end there.
   - The rounds end when a round finds less than options_t::device_round_share (0.002) of the
     rows and columns of its model, or after options_t::device_round_limit (12) rounds.
   - The phase is kept only when its first round stands for at least
     options_t::device_keep_share (0.15) of the nonzeros: r per deleted or edited row, c per
     fixed column and c * r per changed bound, with r and c the mean length of a row and of a
     column. Otherwise it is dropped ("below_share"), before anything was compacted: the state
     build then reads the uploaded arrays (no second upload) and the call is that of side c.
     It is dropped as well when a sub-step sees an infeasible row or column, an unbounded
     column, two forcing rows that ask for both bounds of a column, or a value that is not
     finite, and when the device has not the memory: the engine then runs on the input model
     and reports the status as it does today.
   - Kept: the reduced model, the two maps and the fixed columns go to the host (the arrays of
     the model on huge pages where the call uses them), the state build of step 3 runs on the
     device blocks of the reduced model (device_inputs_t: no upload), with the start filters,
     and the engine runs on the reduced model as on any input.

2. Result and postsolve
   The recommendation of the task is what was built; no cheaper way was found that keeps
   gprs_check as it is. The engine is unchanged and runs on the compacted model as on a fresh
   input. compose_result (include/gprs/device_rounds.hpp, src/device_rounds.cpp; host
   library, no device) turns its result into one for the input model: the fixed_col records
   of the phase first, then the records of the engine with rows and columns mapped back (the
   two arrays that the phase has records in are mapped in place; the saved rows, their
   entries and the columns of the col_from_rows records keep their ranges), col_removed, the
   column types and the sizes of the input model, the two origin maps composed, the dual
   findings and the low part of the objective offset added (fixed_offset sums the costs of the
   fixed columns in record order, compensated). unchanged becomes reduced, or
   reduced_to_empty; a status without a model keeps its status. The reduced model, its hash
   and the statistics of the engine are those of the engine on the model that the phase left;
   result_t::device_rounds says what the phase did and result_t::seconds_engine what the engine
   took.
   Dual side: the phase leaves fixed_col records only, as the engine does for these families,
   so nothing more is needed in Stage 1. The phase is off with options_t::phase_hashes (the
   hashes are those of the engine's states on the input model), on the managed memory path and
   from 2^31 - 2 nonzeros on.
   Wiring: options_t::device_rounds, device_round_limit, device_round_share,
   device_keep_share, device_continuous_bounds, device_continuous_min_entries; the flags
   --device-rounds, --device-round-limit, --device-round-share, --device-keep-share,
   --device-integer-bounds, --device-continuous-min-entries and --dump-reduced of the tools;
   "device_rounds" in the report (kept or why dropped, rounds, seconds with upload, kernels by
   sub-step, compaction, download, composition, findings by sub-step, what was removed, the
   model the engine got). gprs_check_device (device project, built where HiGHS is) is
   check/gprs_check.cpp with the device behind its presolve calls; the environment says which
   path (GPRS_STATE_BUILD, GPRS_START_FILTERS, GPRS_DEVICE_ROUNDS, GPRS_DEVICE_ROUND_SHARE,
   GPRS_DEVICE_KEEP_SHARE; tools/presolve_call.hpp), and its report says what the phase did.

3. Results (284 dumps: 9 + 35 + 240)
   - gprs_check_device with the device phase behind every presolve of the tool (default mode,
     primal-only mode and the cost variants; presolve status, structure check, crush check
     with the stored solution files; the recipes of tools/stage1c_engine_runs.sh), without a
     solver, twice:
       default shares   nine: 9 reports, 1 failure; dev: 31 instances, 0 failures; the 240:
                        240 instances, 0 failures. The phase was kept in 7, 17 and 103 of the
                        reported presolves.
       both shares 0    (the phase kept wherever its first round finds something, rounds
                        while a round finds something) nine: 9 reports, 1 failure; dev: 31,
                        0 failures; the 240: 240, 0 failures. Kept in 8, 26 and 176.
     The one failure, in both passes, is hawaiiv10-130 "solution_points, no usable point": the
     stored solution file of that instance has no usable point, as in every chain before
     (results/stage1c/timing/s1c_m2/identity.txt); its 21 other checks pass. The dev set of
     the checks has 31 instances (the 35 dumps hold four more).
   - Solver checks of the recipe on the 31 of the dev set (LP relaxations 120 s, MIP of the
     reduced model 300 s with four threads, postsolve of its solution into the original
     model, optimum against the known one), with both shares 0: 31 instances, no failed
     check (1,171 checks passed, 52 skipped); the phase was kept in 26 of the 31 presolves.
     LP relaxations: optimal on both models on 27 instances, at the time limit on 4
     (savsched1, neos-5114902-kasavu, supportcase19, neos-5052403-cygnet). MIP of the reduced
     model: optimal on 6 (ns1208400, wachplan, ns1830653, unitcal_7, piperout-d27,
     supportcase7), at the time limit on 22, and on 3 HiGHS ran far past its limit and was
     left behind, as the tool does (var-smallemery-m6j6, neos-5116085-kenana,
     neos-5114902-kasavu). Every solution that the reduced MIP gave was postsolved and tested
     in the original model.
   - Reduced sizes of d against the CPU tool with --start-filters (one run each; sizes.csv):
       nine   rows 10,210,028, columns 10,332,257, nonzeros 521,462,905 on both sides; 9 of 9
              instances with equal sizes
       dev    22,356,270 / 3,976,951 / 92,389,835 on both sides; 35 of 35 equal
       240    CPU 10,430,429 / 9,389,683 / 100,393,441; d 10,430,400 / 9,389,691 /
              100,393,745 (304 nonzeros more, +0.0003%); 236 equal, 2 with fewer nonzeros in
              d (momentum1 -110, neos-1122047 -4), 2 with more (rocII-5-11 +350, +0.26%;
              rocI-4-11 +68)
     More than 0.5% more nonzeros: one instance, rocI-4-11 (11,726 against 11,658, +0.58%;
     rows 4,291 against 4,267, columns 2,358 against 2,354). Status equal on all 284.
   - The hash of the reduced model is the CPU tool's (with --start-filters) on 274 of the 284,
     and on 119 of the 129 where the phase was kept. The ten others: the four above with other
     sizes; unitcal_7 (in the 35 and in the 240: other rows of parallel pairs are kept, same
     sizes); sct2 and physiciansched3-3 (one and three lower bounds of continuous columns
     differ by 5e-17 and 3e-15: the slack of a candidate from a freshly summed activity);
     lectsched-5-obj (15 row sides are 0 where the engine has -0); dlr2 (8,102 of 3,235,338
     upper bounds differ, by at most 6.5e-16 relative; every other array equal). Five of them
     were compared array by array (tools/hybrid_step4_diff.py on dumps of --dump-reduced;
     dlr2 with the build of the head).
   - Determinism: the three timed passes of d give the same status, sizes and hash on every
     one of the 284 instances (852 runs; correctness.csv), on the nine and on all of the 240,
     not only on twenty. Every state was built by the device; no phase was dropped for an
     infeasible, an unbounded or a contradictory finding or for memory: 129 kept, 155
     "below_share" in each pass.
   - The host rules call the shared functions now, and their results did not change on the
     284 dumps: side c has the status and the hash that step 3 stored for it in all 852 runs
     of the timed passes; the CPU tool with --start-filters has those of side c on all 284;
     a and b are equal in all 852 runs; a differs from c, and so from d, on
     neos-2075418-temuka only (reduced against unchanged: the budget effect of the start
     filters of results/hybrid/filters), as in step 3.
   - Device project at the commit that ran: ctest -LE device_alone 8 of 8 passed
     (state_build_test 390 s), with the changed state build (inputs that are on the device).
   - The head of the branch at 934db946a2d6c5b4480512839215a1927bb9ac3a was built in the same
     way and ran one pass of c and d on the nine: status, sizes and hash of d as in the timed
     passes on all nine, "seconds" equal to the sum of its two parts (c 47.239, d 38.666 s).
   - Host, on the Mac: both builds (with and without assertions) and their unit tests, 864
     tests, 0 failed, 74 pending each (859 at the base; five are new, tests/
     test_device_rounds.cpp: the composition on a model with a doubleton equation, on a model
     that the step empties, on an infeasible one; bulk_bounds against tighten_lower and tighten_upper
     on 23 cases; the shared decisions).
   - The continuous bounds by column length (node_runs.sh entries_sizes; reduced sizes against
     the CPU tool with --start-filters, one run each):
       3 entries      nine 9 of 9 equal sizes; dev 35 of 35; the 240: 235 equal, 2 fewer, 3
                      more, +286 nonzeros in sum; above 0.5%: rocI-4-11 only
       every column   nine: dlr2 +28.88% (14,046,940 against 10,899,543); dev 35 of 35 equal;
                      the 240: 228 equal, 10 more, +0.064% in sum; above 0.5%: swath3 +22.60%,
                      swath1 +22.58%, blp-ar98 +8.80%, blp-ic98 +7.75%, germanrr +6.61%, leo2
                      +5.54%, neos-3627168-kasai +1.78%, rocI-4-11 +0.58%

4. Times (seconds; ipp2-0047; smallest of three alternating passes)

   with the hash of the reduced model
   set                         a CPU  b CPU huge  c hybrid  d hybrid+phase  d vs a  d vs b  d vs c  HiGHS, this node  HiGHS / d
   nine (9)                   90.152      65.456    47.153          38.154   2.36x   1.72x   1.24x  673.820 (1 pass)      17.7x
   dev (35)                   16.049      12.055     6.231           6.095   2.63x   1.98x   1.02x
   dev from 1e6 (12)          15.176      11.365     5.747           5.574   2.72x   2.04x   1.03x
   bench (240)                19.298      15.006    10.487           8.687   2.22x   1.73x   1.21x
   bench from 1e6 (30)        13.231      10.169     6.884           5.003   2.64x   2.03x   1.38x  130.690 (3 passes)    26.1x

   without the hash (the seconds of a run less its hash seconds, smallest of the passes)
   set                         a CPU  b CPU huge  c hybrid  d hybrid+phase  d vs a  d vs b  d vs c  HiGHS / d
   nine (9)                   85.792      61.097    42.792          33.793   2.54x   1.81x   1.27x      19.9x
   dev (35)                   15.002      11.006     5.182           5.048   2.97x   2.18x   1.03x
   dev from 1e6 (12)          14.181      10.368     4.750           4.579   3.10x   2.26x   1.04x
   bench (240)                18.243      13.950     9.433           7.633   2.39x   1.83x   1.24x
   bench from 1e6 (30)        12.523       9.459     6.175           4.294   2.92x   2.20x   1.44x      30.4x

   The seconds of d are those of the phase (from the upload of the model to the reduced model
   on the host, plus the composition) and those of the engine on the model it left. The tools
   that ran report the wall clock of the call as "seconds", which also holds what the call
   does after the engine has taken its seconds, the end of the engine's work arrays and of
   its state (0.74 s on the nine in sum, 0.21 s on the 35, 0.08 s on the 240): a time that
   result_t::seconds of the other sides leaves out. The tables take the sum of the two parts
   from the same reports, and the head of the branch reports that sum. The host copy of the
   reduced model ends when the call returns and is in no figure.
   HiGHS: the Stage 1 reference of step 1 on this node (nine: one pass; the 30 of the 240:
   three passes); not run again. The sets are with the device forced on every instance, as in
   step 3. The one-off cost of a device process (context median 0.27 s, warm-up 0.012 s) is in
   no figure, as before.

   The phase was kept on 7 of the nine, 19 of the 35 and 103 of the 240 (17 of the 30).
   Where d is slower than c:
   - a dropped phase costs its first round and its copies: the nine 0.078 s in sum (waipa
     +0.057, motru +0.021); the 35: 0.129 s over 16 instances (bab6 +0.045, yuna +0.036); the
     240: 0.341 s over 137 instances, 2.5 ms each on the mean. bab6 is the integral factor of
     rows with coefficients that are no integers, read by one thread per row (the kernel that
     was the slowest filter of step 3).
   - a kept phase that does not pay: none of the 7 on the nine (they gain 9.08 s together);
     9 of the 19 on the 35 (0.051 s in sum, against 0.265 s that the 19 gain together); 58
     of the 103 on the 240 (0.222 s in sum, the largest neos-5093327-huahum +0.027 s, against
     2.14 s that the 103 gain together).
   In all d is slower than c on 2 of the nine, 25 of the 35, 195 of the 240 and 14 of the 30
   from 1e6 nonzeros (0.121 s in sum there).

5. The nine per instance (seconds)

   instance                  nnz   a CPU  b CPU huge  c hybrid       d  d vs a  d vs c    HiGHS  phase   rounds
   neos-4535459-waipa  256963402  16.812      10.733     5.160   5.217   3.22x   0.99x  114.576  dropped      1
   hawaiiv10-130       183263061  17.300      12.133     6.604   6.334   2.73x   1.04x  167.855  kept         4
   dlr2                 78091589  17.935      12.958    11.694  10.895   1.65x   1.07x   80.850  kept         3
   neos-4332810-sesia   47513027  21.663      17.482    15.696  11.608   1.87x   1.35x  154.692  kept         2
   t11nonreg            46841437   6.426       4.738     3.878   1.598   4.02x   2.43x   55.015  kept         2
   square47             27329856   2.034       1.430     1.103   0.205   9.91x   5.37x   22.564  kept         2
   neos-3740487-motru   26433474   4.613       3.441     1.540   1.561   2.96x   0.99x   32.656  dropped      1
   a2864-99blp          20078717   1.431       1.006     0.725   0.065  22.16x  11.23x   29.906  kept         2
   usafa                16485102   1.939       1.534     0.752   0.671   2.89x   1.12x   15.707  kept         2

   what the device phase removed, and what the engine got (model) and left (reduced)
   instance            rows removed  cols fixed  nnz removed  bounds changed  model rows  model cols  model nnz  reduced rows  reduced cols  reduced nnz
   hawaiiv10-130             132699        6787      2113233           29383     1255353      678343  181149828       1234274        665838    180919548
   dlr2                     2420093     1886636      3520230         2078265     4712833    36981471   74571359       3248731       3235338     10899543
   neos-4332810-sesia             0        1600            0               0    19912111    20680887   47513027        365798        236973       937449
   t11nonreg                   4437     1314476     13536127            4098       22938     3282429   33305310         22605       3269027     32435856
   square47                   59297       59297     18858854           59340        2294       35733    8471002          2294         35733      8471002
   a2864-99blp                 1224      186963     18696317              17       20893       13824    1382400         20669         13824      1378816
   usafa                          1           3            3               0     1377560      228645   16485099        216408        225572      3025062

   findings of the device phase by sub-step
   instance            start     rows  forcing  propagation  tightening  dual fixing
   hawaiiv10-130           0   138122     1242        24895         732         4610
   dlr2                    0  5783908    89229       235857       33062       276000
   neos-4332810-sesia      0        0        0            0    13001726         1600
   t11nonreg            4548    12276  1306177           10           0            0
   square47                0   177891        0           43           0            0
   neos-3740487-motru      0        0        0            0        5028            0   (dropped)
   a2864-99blp             0       67   188137            0           0            0
   usafa                   0        1        0            0      226919            3

   what d spends
   instance            phase  upload  kernels  compact  download  compose  state  filters  rules  storage  finish   hash   total
   neos-4535459-waipa  0.188   0.155    0.028    0.000     0.000    0.000  1.385    0.037  0.072    0.000   1.506  2.026   5.217
   hawaiiv10-130       0.536   0.111    0.112    0.036     0.267    0.001  0.942    0.072  2.299    0.000   1.040  1.440   6.334
   dlr2                0.715   0.103    0.097    0.036     0.268    0.200  0.993    0.537  7.755    0.372   0.246  0.174  10.895
   neos-4332810-sesia  0.502   0.077    0.092    0.021     0.214    0.087  0.997    0.974  8.201    0.746   0.081  0.015  11.608
   t11nonreg           0.187   0.034    0.044    0.009     0.066    0.028  0.186    0.037  0.631    0.001   0.242  0.306   1.598
   square47            0.044   0.017    0.006    0.002     0.015    0.001  0.037    0.001  0.001    0.000   0.056  0.066   0.205
   neos-3740487-motru  0.042   0.024    0.011    0.000     0.000    0.000  0.268    0.211  0.426    0.000   0.309  0.291   1.561
   a2864-99blp         0.035   0.013    0.007    0.003     0.005    0.004  0.008    0.001  0.000    0.000   0.008  0.011   0.065
   usafa               0.069   0.013    0.007    0.008     0.035    0.002  0.106    0.067  0.294    0.076   0.026  0.030   0.671

   the largest items of d
   neos-4535459-waipa  hash 2.026, finish 1.506, state build 1.385, device phase 0.188
   hawaiiv10-130       propagation 1.578, hash 1.440, finish 1.040, state build 0.942, device phase 0.536
   dlr2                singleton_cols 4.111, propagation 1.203, state build 0.993, parallel_rows 0.880, dual_fixing 0.867
   neos-4332810-sesia  doubleton 4.021, dual_fixing 1.116, state build 0.997, row_rules 0.990, parallel_rows 0.797
   t11nonreg           hash 0.306, finish 0.242, parallel_rows 0.225, device phase 0.187, state build 0.186
   square47            hash 0.066, finish 0.056, device phase 0.044, state build 0.037
   neos-3740487-motru  finish 0.309, hash 0.291, state build 0.268, propagation 0.171
   a2864-99blp         device phase 0.035, hash 0.011, finish 0.008, state build 0.008
   usafa               parallel_rows 0.277, state build 0.106, storage 0.076, device phase 0.069

   What happened where:
   - a2864, square47, t11nonreg: the phase does what the host rules did (forcing rows that fix
     187 thousand and 1.31 million columns; 59 thousand singleton rows) and takes 93%, 69% and
     29% of the nonzeros out before the host sees the model; state build, filters, rules and
     storage shrink with it. square47 arrives at the engine in its final size, a2864 within
     0.3% of it.
   - sesia: the 13.0 million tightened rows are edited on the device (0.02 s of kernels in
     two rounds against 2.5 s on the host). The phase finds no row to delete afterwards: the
     13.0 million row findings and the 13.9 million dual fixings of this model follow the
     doubleton equations, which stay on the host (4.0 s) with what follows them.
   - dlr2: the phase removes 2.4 million rows and 1.9 million columns in three rounds, and
     the host's row rules, bound propagation and dual fixing lose 0.8 s; the singleton
     columns (4.1 s) are untouched, and the phase costs 0.7 s (0.27 download, 0.20
     composition: the engine fixes 26 million columns there, and each record is mapped).
   - hawaii: kept, with 132 thousand rows removed and 29 thousand bounds changed; the host's
     bound propagation falls from 2.07 to 1.58 s only, because most of its bounds belong to
     continuous columns with fewer than 8 entries, which the phase leaves alone (section 7).
   - waipa, motru: dropped after one round (nothing, and 5,028 edits of 4.9 million rows).

6. The split of d (seconds; each side its fastest pass per instance)

                                  nine (9)                  bench from 1e6 (30)         bench all (240)
                                  b huge  c hybrid       d   b huge  c hybrid       d   b huge  c hybrid       d
   device phase                                      2.318                      0.538                      1.349
     upload                                          0.547                      0.098                      0.150
     kernels                                         0.404                      0.143                      0.471
       start                                         0.006                      0.010                      0.071
       free sizes, activities                        0.133                      0.025                      0.086
       rows                                          0.003                      0.002                      0.010
       forcing rows                                  0.030                      0.016                      0.026
       propagation                                   0.080                      0.020                      0.094
       tightening                                    0.066                      0.062                      0.148
       dual fixing                                   0.087                      0.009                      0.035
     compaction                                      0.116                      0.058                      0.170
     download                                        0.869                      0.128                      0.215
     composition                                     0.324                      0.026                      0.039
     rest                                            0.058                      0.085                      0.304
   state build                    15.734     5.727   4.922    2.354     0.953   0.681    3.191     1.634   1.232
     kernels                                 0.128   0.120              0.019   0.014              0.051   0.045
     transfers                               2.887   2.162              0.509   0.311              0.773   0.505
     device memory                           0.082   0.062              0.101   0.067              0.339   0.210
     host part                    15.734     2.630   2.577    2.354     0.324   0.288    3.191     0.471   0.471
   filter kernels                            0.113   0.103              0.143   0.135              0.245   0.227
   filter download                           0.533   0.514              0.122   0.123              0.195   0.210
   applying the filters                      1.454   1.323              0.253   0.230              0.422   0.378
   start step                      0.194     0.194   0.183    0.026     0.026   0.022    0.048     0.047   0.039
   row_rules                       3.454     2.961   1.102    0.673     0.572   0.114    0.917     0.760   0.153
   propagation                     8.735     5.662   3.421    2.170     1.345   0.801    3.190     1.886   1.206
   tightening                      5.248     3.577   0.775    1.008     0.475   0.144    1.502     0.688   0.242
   doubleton                       4.436     4.561   4.590    0.178     0.151   0.141    0.539     0.479   0.462
   parallel_rows                   9.377     4.242   2.633    1.365     0.495   0.313    2.100     0.757   0.502
   dual_fixing                     2.300     2.301   1.993    0.062     0.047   0.038    0.116     0.086   0.047
   simple_probing                  0.182     0.144   0.110    0.175     0.159   0.154    0.235     0.207   0.198
   singleton_cols                  5.389     5.240   4.972    0.138     0.120   0.103    0.284     0.235   0.206
   dual_cols, parallel_cols        0.095     0.096   0.083    0.009     0.010   0.008    0.016     0.016   0.012
   storage                         2.260     2.245   1.195    0.689     0.690   0.138    0.878     0.875   0.257
   finish (output)                 3.493     3.501   3.516    0.600     0.601   0.605    0.915     0.878   0.900
   hash                            4.358     4.361   4.361    0.710     0.709   0.709    1.056     1.054   1.054
   other                           0.200     0.239   0.042    0.011     0.016   0.006    0.019     0.023   0.011
   total                          65.456    47.153  38.154   10.169     6.884   5.003   15.006    10.487   8.687

   transfers = upload + download of the state build (d has no upload there: its state build
   reads the device blocks of the phase); rest of the phase = the work arrays, the copies of
   the bounds, the read-backs of the counters; the calls that allocate and free device memory
   for the phase (0.105 s on the nine, 0.339 s on the 240) are inside compaction, kernels and
   rest. The 35 are in tables.txt.

   What the numbers say:
   - All kernels of the phase take 0.40 s on the nine, 0.47 s on the 240; the compactions 0.12
     and 0.17 s. Of the 2.3 s of the phase on the nine, 1.42 s are transfers (upload 0.55,
     download of the reduced model, the maps and the records 0.87) and 0.32 s the composition
     of the result.
   - Against c the host rules lose 9.1 s on the nine (28.8 to 19.7 s): tightening 2.8, bound
     propagation 2.2, row rules 1.9, parallel rows 1.6 (rows that events listed again). The
     state build loses 0.8 s, storage 1.05 s. The phase costs 2.3 s.
   - On the 30 of the 240 the rules fall from 3.38 to 1.82 s, storage from 0.69 to 0.14 s, the
     state build from 0.95 to 0.68 s; the phase costs 0.54 s.

7. What is left, and the next part
   The largest remaining block of d on the nine (38.2 s) is the host rules, 19.7 s (52%), and
   in them the three families of the planned next part: singleton columns 4.97 s (dlr2 4.11),
   doubleton equations 4.59 s (sesia 4.02) and parallel rows 2.63 s, together 12.2 s; with
   what follows the doubleton equations in sesia on the host (dual fixing 1.12, row rules
   0.99, parallel rows 0.80 s) the two models sesia and dlr2 are 22.5 of the 38.2 s. Behind
   the rules: the output path, 7.9 s with the hash (21%; 3.5 s without it), which no side has
   touched, and the state build, 4.9 s.
   What this step learned that matters for the next part:
   - sesia is gated by the doubleton equations. The phase edits its 13.0 million rows and
     then finds nothing to delete: the 13.0 million row findings and 13.9 million dual
     fixings of the engine come after its 6.5 million substitutions. Substitution on the
     device is what makes the rest of that model a bulk job; the row and dual steps that
     exist now will take it in the following round without a change.
   - The order of the sub-steps decides reductions, not only seconds. Explicit bounds for
     continuous columns before the singleton-column step cost dlr2 29% of its reduction
     (section 8). The device needs the two kinds of bounds that the engine has (implied
     bounds recorded with their row, explicit bounds apart), or the singleton columns have
     to come before the continuous bounds in a round. The same holds for the lock and cost
     arguments of the column rules: the rounds should follow the order of the engine
     (cascade, parallel rows, doubleton equations, column rules).
   - Continuous bounds are where bound propagation still spends its host seconds. One pass
     on the nine (node_runs.sh entries; the tool's own seconds):
       c 47.231, d with 8 entries (the default) 38.934, with 3 entries 37.536, with every
       column 36.824, integer bounds only 39.874;
       hawaii 6.645, 6.403, 5.208, 4.873, 6.936; dlr2 11.729, 11.092, 10.835, 10.316, 11.434.
     Section 3 has the reduced sizes of the two other settings on all sets.
   - Leaving the device is the cost of the phase: 1.42 of its 2.32 s on the nine are
     transfers, and the reduced model is then copied once more by the host part of the state
     build (2.58 s). The state build can deliver the copies of its inputs from the device
     blocks (the group input_copies of the build), and the engine reads its input model only
     for sizes, column types and the final comparison; with that the host copy of the reduced
     model can go. For a model that the phase does not shrink (hawaii, sesia) this is half of
     the phase.
   - Records: the phase writes fixed columns only, and the composition maps the engine's
     records one by one (0.20 s on dlr2). Aliases and the records of the singleton columns
     should be written on the device in the layout of postsolve_t and downloaded as arrays,
     in the indices of the input model, so that nothing is mapped afterwards.
   - The kernels are not the issue: 0.40 s on the nine for every sub-step of every round,
     0.12 s for the compactions. A compaction after every round is affordable, and with it
     every round starts from a model without fixed columns and dead rows, which is what the
     filter kernels of step 3 (the keys of the parallel rows among them) already read.
   - Bulk application met no conflict on the 284 dumps: no run was dropped for two forcing
     rows on one column, for an infeasible or an unbounded finding. The merge by maximum,
     minimum and or is enough for these families; doubleton chains and parallel-row buckets
     need an order (the forest of the engine, the smallest row of a bucket), which is a sort,
     not an atomic.
   - The keep rule is needed: on a model where the phase finds little (waipa, motru) keeping
     it costs a download of the whole model. It should become a measurement of the bytes to
     download against the entries removed once more families are on the device.
   Recommended next: (1) doubleton equations with their substitutions and alias records on
   the device, with the round order of the engine; (2) singleton columns together with
   implied bounds kept apart; (3) parallel rows from the sorted keys; beside them (4) the
   state copies from the device blocks, so that a kept phase costs no host copy of the model.

8. Not done, not verified
   - No test of the phase kernels in the device test suite: the phase is checked by gprs_check
     on the 284 dumps (twice: default shares and both shares 0), by the reduced sizes and
     hashes against the CPU tool, and by the three timed passes. No random models, no build
     with assertions of the device project at this commit, no CCCL 3 build. The unit tests of
     the host (composition, shared decisions) run on the Mac only.
   - The settings were picked, not tuned: round share 0.002, round limit 12, keep share 0.15
     and 8 entries for the continuous columns are each the one value that was run on all
     sets. The keep rule is a count, not a measurement: 67 of the 129 kept phases leave d
     slower than c, by milliseconds (section 4).
   - Continuous bounds: with every continuous column tightened (min entries 1) dlr2 keeps 29%
     more nonzeros (14,046,940 against 10,899,543; one run): a bound that another row gave a
     column is explicit when the column later becomes a singleton column, and its own row
     does not imply it; eight instances of the 240 lose reductions in the same way (section
     3). The default (8 entries) avoids it: the 284 dumps show one instance above 0.5%
     (rocI-4-11, 68 nonzeros). 3 entries are as clean on the 284 and faster on the nine in
     the one pass that ran (section 7), and were not timed on the other sets. The clean form
     (implied bounds recorded apart from the explicit ones, as the engine does before
     make_explicit) is not built.
   - Of the nine instances whose hash is not the CPU tool's, the four with other sizes
     (momentum1, neos-1122047, rocI-4-11, rocII-5-11) were not compared array by array.
   - The solver checks ran with both shares at 0 (the phase kept wherever it finds something);
     with the default shares only the checks without a solver ran.
   - options_t::time_limit is not read inside the phase (its kernels take milliseconds; the
     engine reads it as before). The families that --off switches off are skipped by the
     phase; no run used --off.
   - The phase allocates with cudaMalloc beside the image memory of the context: its bytes are
     in no size plan and under no byte budget (state_options_t::byte_budget). A failed
     allocation drops the phase; that path was not provoked.
   - The reduced model crosses to the host as a model_t and is copied again by the host part
     of the state build; the device could deliver those copies itself (built_group
     input_copies exists on the managed path). Not built.
   - One thread per row is left for the entries of a forcing row, of a row that row tightening
     edits, and of the integral factor of a row with a coefficient that is no integer (left to
     the engine above 100,000 entries). No dump made them visible in the seconds.
   - HiGHS was not run; its seconds are those of step 1 (nine: one pass on this node; the 30
     of the 240: three passes).
   - No run with --no-hash: the tables without the hash subtract the hash seconds of the run.

Repeat
   On the node (inside the dev container), after tools/m2_build.sh hy4 <commit> with
   M2_PARTS="release device" M2_TARGETS=gprs_presolve: results/hybrid/step4/node_runs.sh <tag>
   sizes check check_forced time ctest entries entries_sizes, the solver checks with
   GPRS_DEVICE_ROUND_SHARE=0 GPRS_DEVICE_KEEP_SHARE=0 node_runs.sh <tag> solver, then
   make_tables.sh <tag>.
