Hybrid step 1: the GPU builds the state, the CPU runs every rule
=================================================================

Code      branch hybrid/step1 of the fork. The tools that ran were built from a4ad6f761
          (tools/m2_build.sh hy1, parts release and device, into $DEPS/build/m2_hy1; the
          later commits of the branch change scripts and this directory only).
Machine   ipp2-0047, dev container of slot b: 48 CPUs, one NVIDIA H200 (150 GB), CUDA 12.9.86,
          CCCL 2.8.2, g++ 14.4.0. GPU idle, one process at a time. 2026-11-29.
Sets      nine  = $DEPS/csr_dumps (the nine largest, 16e6 to 257e6 nonzeros)
          dev   = $DEPS/csr_dumps_dev (35)
          bench = $DEPS/csr_dumps_bench (the 240)
          "large" = from 1e6 nonzeros: all nine, 30 of the 240, 12 of the 35.
Sides     CPU    = gprs_presolve (host tool), default options
          hybrid = gprs_presolve_device --state-build device: the state is built by
                   device::build_state on the pinned path with the default variants, every
                   rule runs on the host as before.
Times     seconds of the engine (result_t::seconds: state build to hash, without reading the
          dump), the smallest of three passes; a pass runs host tool, device tool, host tool,
          ... over the sets (node_runs.sh, tools/hybrid_step1_run.py).

Files
  main/tables.txt      every table below in full (per instance from 1e6 nonzeros, sums, rule
                       families, HiGHS, result counts)
  main/timing.csv      per set and instance: totals, state seconds and their split, context
                       and warm-up seconds, wall seconds of both tools, byte counts
  main/families.csv    per set and instance: seconds per rule family and outside the rules,
                       CPU engine
  main/correctness.csv per set, instance and pass: status, sizes, hash of both sides, who
                       built the state, fallback
  main/highs.csv       HiGHS presolve seconds beside the engine
  pages/               the same tables for the supplementary run (below)
  check/correctness.csv  a first pass with six processes side by side (results only)
  highs/*.csv          the summaries of the HiGHS runs on this node
  build_m2_hy1.txt     the build report (checksums of the tools; the second pair of entries
                       is the build that ran)
  node_runs_log.txt    start, end and exit code of every step on the node
  node_runs.sh, make_tables.sh   what ran on the node, and how the tables were made

1. Results of the device side against the host side
   852 comparisons (284 dumps x 3 passes: 27 + 105 + 720): status, rows, columns, nonzeros
   and hash of the reduced model equal in all 852; every state built by the device; no
   fallback. The first pass with six processes (284 more) is equal as well.
   Before the fix of the radix sort's library bound (section 6) square47 fell back to the
   host with size_plan (seen at the first commit); by the bytes the library asks, the six
   other dumps above it in size would have as well.

2. Times (seconds; ipp2-0047; smallest of three alternating passes)

   set                 CPU total   hybrid  speedup   CPU state  GPU state  speedup
   nine (9)               93.166   81.849    1.14x      35.202     23.955    1.47x
   bench large (30)       14.157   12.546    1.13x       4.970      3.380    1.47x
   bench all (240)        20.579   18.251    1.13x       6.746      4.665    1.45x
   dev all (35)           16.946   15.348    1.10x       6.015      4.403    1.37x

   The passes agree: the speedup of the sums of a single pass is 1.14 to 1.15 on the nine
   and 1.13 on the 240 in each of the three (main/tables.txt, "Sums per pass").
   The 240 are with the device forced on every instance. The hybrid is slower than the CPU
   on 46 of the 240; the largest of them has 11,751 nonzeros (a device build costs at least
   0.7 ms). Computed, not run: with the device from 1.3e6 nonzeros (the default of the size
   switch) and the host below, the 240 take 19.073 s (1.08x).

   The one-off cost of a process is not in "hybrid": creating the CUDA context (median
   0.27 s on the 240 and the 35, 0.42 s on the nine) and the warm-up build (0.018 s).
   With it:
     once per instance (every instance is a process here):
       nine 85.632 s (1.09x), bench large 21.547 s (0.66x), bench all 87.884 s (0.23x)
     once for a whole set (hybrid sum + the median, the case of a solver process):
       nine 82.282 s (1.13x), bench large 12.836 s (1.10x), bench all 18.542 s (1.11x)
   By the wall clock of the tools a device process costs 0.43 s more than a host process
   beyond the engine seconds (median on the 240; 0.58 s on the nine): about 0.14 s of it
   is in neither figure (loading the CUDA libraries, ending the process).

   The split of the GPU state build:

   set               GPU state  kernels  transfers  dev mem  landing  host part
   nine (9)             23.955    0.128      1.964    0.083    9.269     12.512
   bench large (30)      3.380    0.019      0.349    0.103    1.498      1.409
   bench all (240)       4.665    0.054      0.554    0.337    1.850      1.871

   kernels   = device kernels and library calls     transfers = upload + download
   dev mem   = device allocation and free           landing   = making the host arrays
   host part = what the host still writes: copies of the input, derived sizes, lists

   What this says: the kernels compute the column store with both twin arrays, the locks,
   the singleton counts and the row activities of all nine in 0.128 s. 91% of the 23.96 s
   that the hybrid state build still takes is the host creating and filling memory: landing
   (the host arrays of the device's results are zero-filled before the download writes
   them: 28 bytes per nonzero) and the host part (12 bytes per nonzero of input copies plus
   the arrays per row and column; dlr2 with 39e6 columns pays 3.0 s). waipa: 2,538,714
   minor page faults in the state build, 10.4 GB in pages of 4 KiB.

3. Supplementary run: huge pages, host arrays not filled (nine only, two passes)
   Because of section 2, one more run with switches that exist and change seconds only:
   host tool with --huge-pages; device tool with --huge-pages --host-arrays untouched.
   Results equal in all 18 comparisons, every state built by the device (pages/).

   nine (9)                      CPU total   hybrid  speedup   CPU state  GPU state  speedup
   default options (section 2)      93.166   81.849    1.14x      35.202     23.955    1.47x
   huge pages (+ untouched)         68.367   58.368    1.17x      15.814      5.781    2.74x
   hybrid with huge pages against the CPU engine at its defaults: 93.166 / 58.368 = 1.60x;
   state build 35.202 / 5.781 = 6.1x.

   GPU state 5.781 s = kernels 0.128 + transfers 2.923 + dev mem 0.084 + landing 0.000 +
   host part 2.646. The page faults of the device side on waipa fall from 2,538,714 to
   10,030. Two things follow:
   - --huge-pages alone, without the GPU, takes the CPU engine from 93.2 s to 68.4 s on the
     nine (state build 35.2 s to 15.8 s). It is the larger of the two levers measured here
     and is off by default.
   - with it the device build is 2.7 times the host build; what is left is the download
     into new pages (2.9 s with the upload, for 24 GB down and 10 GB up) and the host part
     (2.6 s).
   Not run: huge pages on the 240 and the 35; huge pages with zero-filled host arrays;
   untouched host arrays without huge pages.

4. CPU engine: seconds per rule family (host tool, default options, fastest of three passes)

                    nine (9)         bench large (30)   bench all (240)
   total            93.166  100%      14.157  100%       20.579  100%
   state            35.202  37.8%      4.970  35.1%       6.746  32.8%
   parallel_rows    12.288  13.2%      1.377   9.7%       2.116  10.3%
   propagation       9.005   9.7%      2.176  15.4%       3.223  15.7%
   tightening        8.353   9.0%      2.066  14.6%       2.990  14.5%
   singleton_cols    5.558   6.0%      0.136   1.0%       0.279   1.4%
   doubleton         5.197   5.6%      0.330   2.3%       0.821   4.0%
   hash              4.360   4.7%      0.709   5.0%       1.056   5.1%
   storage           3.656   3.9%      0.792   5.6%       1.031   5.0%
   finish (output)   3.533   3.8%      0.586   4.1%       0.895   4.3%
   row_rules         3.021   3.2%      0.696   4.9%       0.952   4.6%
   dual_fixing       2.335   2.5%      0.060   0.4%       0.114   0.6%
   start             0.180   0.2%      0.024   0.2%       0.044   0.2%
   simple_probing    0.174   0.2%      0.214   1.5%       0.278   1.3%
   dual_cols         0.048   0.1%      0.005   0.0%       0.008   0.0%
   parallel_cols     0.047   0.1%      0.004   0.0%       0.008   0.0%

   storage = compaction and rebuilds of the state; finish = reading the reduced model out
   of the state; hash = the hash of the reduced model. Per instance: main/tables.txt and
   main/families.csv. On the nine singleton_cols is dlr2 (4.47 s of 5.56) and doubleton is
   sesia (4.35 s of 5.20); parallel_rows, propagation and tightening are spread over the
   instances.
   After the state build the order is the same on all three sets: propagation and
   tightening together (17.4 s on the nine, 4.2 s on the bench large), parallel rows
   (12.3 s, 1.4 s), then the output path, finish + hash (7.9 s, 1.3 s).

5. HiGHS
   The Stage 1 reference of the project: HiGHS, build diag2, variant stage1c (the rule set
   of the engine), run by baseline/run_baseline.py as in baseline/bench240_timing_runs.sh;
   presolve seconds of baseline_tool, without reading the MPS file; one process at a time.

   set                CPU total   hybrid   HiGHS, this node      HiGHS, viking215 (stored)
   bench large (30)      14.157   12.546   130.690 (3 passes)    113.501 (3 passes)
   nine (9)              93.166   81.849   673.516 (1 pass)      578.710 (3 passes)

   On this node the CPU engine is 9.2 times faster than the reference on the 30 and 7.2
   times on the nine; the hybrid 10.4 and 8.2 times.
   The nine had one pass (22 minutes); square47 is also one of the 30, so its figure is the
   smallest of four runs.
   Stored: results/stage1/timing/viking215_v4_bench240 and viking215_v4pre (2026-11-27,
   the node viking215, smallest of three passes). This node is 1.15 times slower than
   viking215 on the reference for the 30 and 1.16 times for the nine.
   Stock HiGHS (every rule; stored run results/bench240/highs_stock, its summary does not
   name the machine): 3613.2 s on the 30, 4850.7 s on the 240. Not run here.
   Per instance: main/tables.txt, main/highs.csv, highs/*.csv.

6. Bugs fixed in the inherited code
   - device/src/state_build.cu, radix_sort_bound(): the bound of the radix sort's temporary
     storage (n * 8 + 4 MiB for 32-bit positions) was below what CUB asks on large inputs
     (square47, 27.3e6 pairs: 4,294,143 bytes beyond the two buffers; waipa, 257e6 pairs:
     40.3e6 bytes). The
     build ended with fallback_t::size_plan and the host built the state. The bound now
     allows half a byte per pair on top (beyond the buffers the library asked for at most
     0.164 bytes per pair on the dumps from 1e6 nonzeros, and stayed inside the new bound
     on all 252 distinct dumps).
     Seven of the 252 distinct dumps are above the old bound, all from 27.3e6 nonzeros:
     square47, t11nonreg, sesia, yuna, dlr2, hawaiiv10-130, waipa.
   Nothing else of the inherited context, memory and build_state code had to change. Its
   tests at a4ad6f761 on the node (release build, ctest -LE device_alone): 8 of 8 passed
   (flags_check_self_test, flags_check, state_build_test 246 s, context_test,
   device_arrays_test, singletons_test, fold_test, fills_test). On the Mac both host builds
   pass: 850 tests, 0 failed, 74 pending each, as at the base.
   The array comparison (GPRS_STATE_COMPARE=1, compare_states on the host-built and the
   device-built state of a call) says "equal, built by device" on the eight dumps tried:
   square47, usafa, yuna, bohle, rail02, markshare_4_0, supportcase19, ns1760995.

7. Not done
   - No test of the new sources beyond the runs above: no unit test, no random models, no
     build with assertions of the device project at this commit, no CCCL 3 build.
   - The managed memory path, the kernel variants and the other positions of host_arrays
     were not run (one supplementary run with huge pages and untouched host arrays on the
     nine, section 3).
   - gprs_ident_device builds and links; it was not run. gprs_state_compare is still the
     placeholder that returns 77; the comparison is the environment variable above.
   - Of task T8 of the M2 spec not built: the environment variables GPRS_MEMORY_PATH,
     GPRS_HOST_ARRAYS, GPRS_HUGE_PAGES, GPRS_VARIANTS, GPRS_FAULT and GPRS_WARM, the summary
     file of GPRS_DEVICE_SUMMARY, the flags --warm, --warm-check, --variant and --fault,
     device::presolve(context, model, options), the warm-up test (context_test --warm-up
     still returns 77), the names the gate scripts expect. The warm-up model has 4.1e5
     nonzeros, not 1e6.
   - The three passes of section 2 were started by hand with the command of the step
     "main" of node_runs.sh, before that script existed.
   - HiGHS: three passes on the 30 large instances of the 240, one pass on the nine (the
     three-pass scheme on the nine alone is above an hour); stock HiGHS was not run here.
   - A table script ran for a second or two beside the timed runs three times (a preview
     during pass 1 of section 2, the tables of section 2 during the first instance of
     section 3, and during the HiGHS passes); the smallest of the passes is what is used.
