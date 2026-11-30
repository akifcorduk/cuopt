Hybrid step 3: the start filters on the device, fast memory as the default of the hybrid
=========================================================================================

Code      branch hybrid/step3 of the fork (base bfa6706d1, the merge of step 1 and of the host
          filters). The tools that ran were built from 2bab62871a05c9b4db20b56f1aa54d5f0f346dab
          (tools/m2_build.sh hy3, parts release and device, into $DEPS/build/m2_hy3; the later
          commits of the branch change a comment, scripts and this directory only).
Machine   ipp2-0047, dev container of slot b: 48 CPUs, one NVIDIA H200 (144 GB), CUDA 12.9.86,
          CCCL 2.8.2, g++ 14.4.0. GPU idle, one process at a time. The load average of the node
          was about 2 before the runs and 3.0 to 3.9 where the steps wrote it down: other
          work on the node took two to three CPUs throughout. 2026-11-29.
Sets      nine  = $DEPS/csr_dumps (the nine largest, 16e6 to 257e6 nonzeros)
          dev   = $DEPS/csr_dumps_dev (35)
          bench = $DEPS/csr_dumps_bench (the 240)
          "from 1e6" = from 1e6 nonzeros: all nine, 30 of the 240, 12 of the 35.
Sides     a  CPU        gprs_presolve (host tool), default options
          b  CPU huge   gprs_presolve --huge-pages
          c  hybrid     gprs_presolve_device --state-build device --start-filters: the state is
                        built by the device, the start filters are computed by the device inside
                        that build, every rule runs on the host. Huge pages and host arrays that
                        are not filled before the download are the defaults of the device tool.
          for the results only:
             cpu_filters   gprs_presolve --start-filters (the filters computed on the host)
             hybrid_check  c with --check-filters (the host filters are computed as well and
                           compared with the device's)
Times     seconds of the engine (result_t::seconds: state build to hash, without reading the
          dump), the smallest of three passes per instance and side; a pass runs a, b, c in
          turn on each dump of the nine, the 35 and the 240 (node_runs.sh,
          tools/hybrid_step3_run.py). A split is that of the fastest pass of the instance.

Files
  tables.txt        every table below in full: top line with and without the hash, the split per
                    set and side, the nine per instance (totals, what the hybrid and the CPU tool
                    with huge pages spend, the state build, the families with their counts), the
                    one-off cost of a device process, the result counts
  timing.csv        per set, instance and side: every item of the split, the hash-free seconds,
                    context and warm-up, the wall clock of the tool
  families.csv      per set, instance, side and family: seconds, calls, findings, rows or
                    columns on the start list
  correctness.csv   per set, instance, side and pass: status, sizes, hash, who built the state,
                    fallback, who computed the filters, masks equal, equal to the CPU tool with
                    --start-filters, equal to the CPU tool at its defaults
  variants.txt      the other paths of the device filters on six dumps (variants.sh)
  build_m2_hy3.txt  the build report (checksums of the tools, compile lines)
  node_runs_log.txt the log of the node runs
  node_runs.sh, make_tables.sh, variants.sh   what ran on the node, and how the tables were made

1. What runs on the device now
   As in step 1: the column store with both twin arrays, the locks, the singleton counts and
   the row activities of the state (device/src/state_build.cu, fold.cu, singletons.cu).
   New: the start filters of the eight families that have one, inside the device state build,
   right after the activities exist and on the device arrays (device/src/filters.cu, run_filters
   in state_build.cu):
   - two walks over the entries, 32 slots per thread, so that a long row costs what its entries
     cost. The first collects per row what the tests of bound propagation and of row tightening
     read of the entries (a candidate that counts, a free, a continuous or a fixed entry, a
     coefficient to reduce, whether every coefficient is an integer and their gcd) and, for the
     keys of the parallel rows, the number of core entries and the first of them; the second
     adds the hash of the normalised core coefficients. A thread adds what its part of a row
     gives with one atomic or, add, minimum or a compare-and-swap of the gcd: every one the same
     in any order.
   - one thread per row sets the lists of the row (row rules, bound propagation, row
     tightening, doubleton, simple probing) and its key; one thread per column those of the
     column (dual fixing, singleton columns).
   - the keys of the parallel rows are ordered by two stable radix sorts
     (cub::DeviceRadixSort::SortPairs: by length, then by the 64-bit hash, which gives the order
     by hash, length, row of the host); one more map writes the 16-byte keys and lists every
     row that has a neighbour in its bucket.
   - only the masks and keys go to the host: 2 bytes per row and per column, 12 bytes per row
     for the key, 16 bytes per row that has a key.
   The host applies: the lists from the masks, the buckets of the parallel rows from the sorted
   keys (apply_start_filters, parallel_rows_t::seed), and every rule.
   One source for both sides: src/filter_tests.hpp holds every test as a GPRS_HD function on a
   view of raw array pointers (filter_view_t); the host loops of src/filters.cpp and the kernels
   call the same functions, and the functions they share with the families (the candidate of
   bound propagation, the integral factor of row tightening, the key of the parallel rows) are
   templates over the state or the view (src/implied.hpp, tightening_parts.hpp,
   parallel_key.hpp). A test that reads the entries of a row takes a range of its slots: the
   host passes the whole row, a device thread its part.
   Wiring: options_t::filter_source (host or device; --filter-source), default device: the
   filters are the device's when the device built the state and the host's otherwise (a
   fallback of the device build, a tool without a device, a state built by the host).
   options_t::check_filters (--check-filters) computes both and counts the rows and columns
   that differ per family, the keys and the sorted keys. options_t::result_hash (--no-hash)
   switches the hash of the reduced model off. The device tool has --huge-pages and
   --host-arrays untouched as its defaults (--no-huge-pages, --host-arrays zero_filled give
   those of the host tool back); the host tool is as it was.

2. Results (284 dumps: 9 + 35 + 240)
   - Masks and keys: in the check pass every one of the 284 hybrid runs compared the device's
     masks and keys with the host's: no row and no column differs in any of the eight families,
     no key, no position of the sorted keys.
   - Hybrid against the CPU tool with --start-filters: status, rows, columns, nonzeros and hash
     of the reduced model equal in all 1136 comparisons (284 of the check pass, 852 of the three
     timed passes).
   - Hybrid against the CPU tool at its defaults (852 comparisons of the timed passes): one
     instance differs, neos-2075418-temuka (in the 35 and in the 240), in all three passes: the
     budget effect of the filters that results/hybrid/filters/README.txt describes. Every other
     instance is equal.
   - CPU tool with --huge-pages against the CPU tool at its defaults: 852 of 852 runs equal.
   - Every state of the 1136 hybrid runs was built by the device and every set of filters came
     from the device: no fallback.
   - The fast memory of the hybrid (huge pages, host arrays not filled) is in all of the above:
     the results stay equal with it.
   - The other paths, on six dumps (ex10, co-100, bab2, neos-2075418-temuka, square47, usafa;
     variants.txt, 48 runs, each against the CPU tool with the same rule flags and
     --start-filters): with --byte-budget 1 the device refuses the build, the host builds the
     state and computes the filters; with --filter-source host the device builds and the host
     filters; on the managed path, with plain memory (--no-huge-pages --host-arrays
     zero_filled), with --exact-parallel-rows, with the parallel rows off (no key, no sort) and
     with --primal-only the device's masks and keys equal the host's. The reduced model is that
     of the CPU tool in all 48.
   - Unit tests of both host builds on the Mac at the commit that ran: 859 tests, 0 failed, 74
     pending each (857 at the base; two are new: the filters of a state source are used and
     checked, the hash can be switched off). The build with assertions compares, in every test
     that runs the filter of row tightening, the factor of an integer row taken from the flags
     of its entries with tighten_parts::integral_factor.

3. Times (seconds; ipp2-0047; smallest of three alternating passes)

   with the hash of the reduced model
   set                         a CPU  b CPU huge  c hybrid  c vs a  c vs b   HiGHS, this node
   nine (9)                   90.181      65.181    47.106   1.91x   1.38x   673.820 (1 pass)
   bench from 1e6 (30)        13.204      10.143     6.877   1.92x   1.47x   130.690 (3 passes)
   bench all (240)            19.245      14.954    10.479   1.84x   1.43x
   dev from 1e6 (12)          15.035      11.322     5.771   2.61x   1.96x
   dev all (35)               15.901      12.008     6.254   2.54x   1.92x

   without the hash (the seconds of a run less its hash seconds, smallest of the passes)
   set                         a CPU  b CPU huge  c hybrid  c vs a  c vs b
   nine (9)                   85.817      60.817    42.740   2.01x   1.42x
   bench from 1e6 (30)        12.494       9.432     6.167   2.03x   1.53x
   bench all (240)            18.188      13.897     9.423   1.93x   1.47x
   dev from 1e6 (12)          14.040      10.327     4.775   2.94x   2.16x
   dev all (35)               14.854      10.960     5.206   2.85x   2.11x

   run with --no-hash (the nine, two passes of the three sides; measured, not computed)
   nine (9)                   85.728      60.996    42.734   2.01x   1.43x

   The 240 and the 35 are with the device forced on every instance. Step 1 had, on the same
   node and sets, CPU 93.166 s and hybrid 81.849 s on the nine (58.368 s with the fast memory
   that is now the default), 14.157 and 12.546 on the 30, 20.579 and 18.251 on the 240.
   HiGHS (the Stage 1 reference of step 1: build diag2, variant stage1c, presolve seconds
   without reading the file) on this node: the nine 673.820 s in one pass (the per-instance
   seconds are in tables.txt; they are the summary of step 1's run on the node,
   $DEPS/results/hybrid/step1/highs_a4ad/nine_1, which its README names without the sum),
   the 30 of the 240 from 1e6 nonzeros 130.690 s (three passes; results/hybrid/step1). Stored
   for the node viking215: 578.710 s and 113.501 s. Against HiGHS on this node the hybrid is
   14.3 times faster on the nine and 19.0 times on the 30; HiGHS was not run again.

   The one-off cost of a device process is in no figure above: creating the CUDA context
   (median 0.417 s on the nine, 0.273 s on the 240) and the warm-up build, which now runs the
   filter kernels and sorts as well (0.012 s). With it:
     once per instance (every instance is a process here):
       nine 50.964 s (1.77x against a, 1.28x against b), bench from 1e6 16.010 s (0.82x,
       0.63x), bench all 79.779 s (0.24x, 0.19x)
     once for a whole set (the case of a solver process):
       nine 47.534 s (1.90x, 1.37x), bench from 1e6 7.162 s (1.84x, 1.42x), bench all
       10.764 s (1.79x, 1.39x)
   By the wall clock a device process costs 0.46 s more than a host process beyond the engine
   seconds (median on the 240: 0.465 s against 0.010 s).
   Where the hybrid is the slower side (engine seconds, the device forced): on no instance
   from 1e6 nonzeros. On the 240 it is slower than a on 51 instances, the largest of them with
   44,903 nonzeros, and slower than b on 64, the largest with 239,608 nonzeros; on the 35 on 1
   (2,332 nonzeros) and on 4 (104,420 nonzeros).

4. The split of the hybrid (seconds; each side its fastest pass per instance)

                           nine (9)                    bench from 1e6 (30)         bench all (240)
                           a CPU  b huge  c hybrid     a CPU  b huge  c hybrid     a CPU  b huge  c hybrid
   state build            35.490  15.745     5.766     5.032   2.359     0.959     6.829   3.198     1.645
     kernels                                 0.128                       0.019                       0.051
     transfers                               2.929                       0.515                       0.784
     device memory                           0.083                       0.101                       0.338
     host part            35.490  15.745     2.627     5.032   2.359     0.324     6.829   3.198     0.472
   filter kernels                            0.113                       0.144                       0.246
   filter download                           0.539                       0.122                       0.195
   applying the filters                      1.453                       0.254                       0.424
   start step              0.180   0.177     0.178     0.024   0.023     0.023     0.044   0.043     0.043
   row_rules               2.988   3.359     3.006     0.696   0.658     0.563     0.954   0.892     0.750
   propagation             8.810   8.656     5.698     2.178   2.164     1.346     3.228   3.183     1.887
   tightening              5.471   5.208     3.530     1.010   0.999     0.475     1.513   1.490     0.687
   doubleton               5.207   4.447     4.474     0.333   0.181     0.152     0.820   0.537     0.480
   parallel_rows          12.264   9.373     4.238     1.392   1.364     0.493     2.143   2.099     0.753
   dual_fixing             2.314   2.247     2.284     0.060   0.058     0.045     0.113   0.109     0.084
   simple_probing          0.170   0.179     0.145     0.215   0.176     0.158     0.279   0.235     0.206
   singleton_cols          5.459   5.388     5.227     0.138   0.137     0.119     0.282   0.282     0.234
   dual_cols               0.049   0.048     0.048     0.005   0.005     0.005     0.008   0.008     0.008
   parallel_cols           0.048   0.047     0.047     0.005   0.004     0.005     0.008   0.008     0.008
   storage                 3.634   2.244     2.259     0.803   0.693     0.693     1.044   0.880     0.878
   finish (output)         3.523   3.500     3.495     0.592   0.601     0.598     0.903   0.914     0.873
   hash                    4.364   4.364     4.366     0.710   0.711     0.710     1.057   1.057     1.055
   other                   0.210   0.199     0.241     0.012   0.011     0.015     0.020   0.019     0.023
   total                  90.181  65.181    47.106    13.204  10.143     6.877    19.245  14.954    10.479

   transfers = upload + download of the state build; device memory = allocation and free;
   host part = what the host writes of the state (all of it on the CPU sides); storage =
   compaction and rebuilds; finish = reading the reduced model out of the state. The 35 are in
   tables.txt.

   What the numbers say (the nine):
   - The filters on the device cost 0.113 s of kernels and sorts for the nine together and
     0.539 s to bring the masks and keys to the host; on the host they cost 17.97 s (step
     "filters", node ipp2-0050). With applying them (1.453 s) the filters take 2.105 s of the
     hybrid and remove 10.255 s of the rule seconds of side b (38.952 s to 28.697 s, 26%);
     on the 30 of the 240 they take 0.520 s and remove 2.385 s of 5.746 s (42%).
   - Against side b the hybrid saves 18.1 s on the nine: 10.0 s in the state build and 10.3 s
     in the rules, less the 2.1 s of the filters.
   - Huge pages alone (a to b) take 25.0 s off the CPU tool on the nine: 19.7 s in the state
     build, 2.9 s in the parallel rows, 1.4 s in storage.
   - The download of the masks and keys is 4.8 times their kernels: it lands in vectors that
     are filled with zeros on pages of 4 KiB (sesia 0.295 s for 19.9M rows).
   - Three stages of the kernels, on square47 (27.3M nonzeros in 61,591 rows; single runs of
     the device tool): one thread per row that loops over its entries 0.419 s; the walks over
     the entries 0.252 s, all of it the factor of the integer rows, which one thread per row
     still read entry by entry (0.004 s with the family switched off); with that factor taken
     from the flags of the entries 0.004 s. The host needs 0.92 s.

5. The nine per instance (seconds)

   instance                  nnz   a CPU  b CPU huge  c hybrid  c vs a  c vs b  c no hash    HiGHS
   neos-4535459-waipa  256963402  16.912      10.713     5.160   3.28x   2.08x      3.132  114.576
   hawaiiv10-130       183263061  17.368      12.172     6.629   2.62x   1.84x      5.186  167.855
   dlr2                 78091589  17.845      12.876    11.675   1.53x   1.10x     11.501   80.850
   neos-4332810-sesia   47513027  21.647      17.299    15.619   1.39x   1.11x     15.603  154.692
   t11nonreg            46841437   6.400       4.744     3.891   1.64x   1.22x      3.586   55.015
   square47             27329856   2.046       1.423     1.106   1.85x   1.29x      1.039   22.564
   neos-3740487-motru   26433474   4.593       3.423     1.544   2.97x   2.22x      1.251   32.656
   a2864-99blp          20078717   1.433       1.001     0.727   1.97x   1.38x      0.716   29.906
   usafa                16485102   1.936       1.531     0.754   2.57x   2.03x      0.725   15.707
   (HiGHS: this node, one pass)

   what the hybrid spends
   instance            state  f.kern  f.down  apply   rows  propag  tight  doubl  par.rows  dual fix  probing  singl  storage  finish   hash   total
   neos-4535459-waipa  1.534   0.022   0.004  0.012  0.000   0.002  0.003  0.004     0.015     0.002    0.000  0.047    0.000   1.485  2.028   5.160
   hawaiiv10-130       0.895   0.017   0.021  0.038  0.071   2.077  0.299  0.016     0.518     0.003    0.004  0.114    0.051   1.037  1.443   6.629
   dlr2                1.210   0.014   0.120  0.508  0.546   1.458  0.173  0.429     0.968     0.985    0.063  4.194    0.443   0.245  0.174  11.675
   neos-4332810-sesia  1.077   0.033   0.295  0.679  1.698   0.735  2.457  3.884     1.761     1.282    0.075  0.667    0.744   0.085  0.015  15.619
   t11nonreg           0.356   0.009   0.005  0.037  0.233   1.001  0.410  0.015     0.490     0.010    0.000  0.170    0.415   0.247  0.305   3.891
   square47            0.134   0.004   0.000  0.002  0.164   0.214  0.096  0.001     0.057     0.000    0.001  0.001    0.315   0.051  0.067   1.106
   neos-3740487-motru  0.297   0.009   0.073  0.130  0.000   0.167  0.023  0.122     0.083     0.000    0.000  0.024    0.000   0.309  0.293   1.544
   a2864-99blp         0.143   0.003   0.000  0.002  0.289   0.027  0.016  0.000     0.011     0.000    0.000  0.002    0.212   0.010  0.011   0.727
   usafa               0.121   0.003   0.020  0.044  0.006   0.017  0.054  0.003     0.334     0.001    0.003  0.009    0.079   0.026  0.030   0.754
   SUM                 5.766   0.113   0.539  1.453  3.006   5.698  3.530  4.474     4.238     2.284    0.145  5.227    2.259   3.495  4.366  47.106

   f.kern, f.down = the kernels and the download of the filters; the same table for side b,
   the state build per instance and the families with their calls, findings and start lists
   are in tables.txt.

   What each still spends its time on:
   - sesia (15.6 s, a third of the nine): the rules, 12.6 s. 19.9M rows become 0.37M. What its
     first calls do is on the start lists: 13.0M rows for row tightening (13.0M findings,
     2.46 s) and 6.53M doubleton equations (6.54M findings, 3.88 s). The rest follows from
     them: 13.0M findings of the row rules (1.70 s; no row on their start list), 13.9M of dual
     fixing (1.28 s), and the parallel rows read again the rows that these events list
     (1.76 s for 9,951 findings; 19,882 rows on their start list).
   - dlr2 (11.7 s): the singleton columns, 4.19 s: 8.09M columns on the start list, 7.47M
     findings that remove 61.7M of the 78.1M nonzeros, 96% of the work in the first call.
     Then bound propagation 1.46 s, dual fixing 0.99 s (26.0M findings, 98% of its work
     after the first call) and the parallel rows 0.97 s.
   - hawaii (6.6 s): bound propagation 2.08 s (72,309 rows on the start list, 88,372
     findings), the output 2.48 s (finish 1.04, hash 1.44), the state 0.90 s, the parallel
     rows 0.52 s with 169 rows on their start list.
   - waipa (5.2 s): 98% outside the rules: hash 2.03 s, state 1.53 s (0.87 s of it the
     transfers), finish 1.49 s. The presolve removes 999 of 961,401 columns and nothing else.
   - t11nonreg (3.9 s): bound propagation 1.00 s (8,644 rows listed, 15 findings); row
     tightening 0.41 s and the parallel rows 0.49 s with no row on their start lists (rows
     that events list: the row rules make 1.3M findings before); storage 0.42 s.
   - motru (1.5 s): finish 0.31, state 0.30, hash 0.29 s. square47 (1.1 s): storage 0.32 s,
     bound propagation 0.21 s. a2864 (0.73 s): the row rules 0.29 s (188,187 findings),
     storage 0.21 s. usafa (0.75 s): the parallel rows 0.33 s (1.35M rows listed, 1.16M
     merges).

   By the three candidates of the next step, the nine (47.1 s):
   - Reductions that the start lists already show in bulk (a start list in the millions whose
     first call does almost all the work of the family): sesia doubleton 3.88 s and row
     tightening 2.46 s, dlr2 singleton columns 4.19 s, usafa parallel rows 0.33 s: 10.9 s
     (23%). With what follows from them on the same two models, sesia and dlr2 are 27.3 s
     (58%): 21.4 s of rules, 2.3 s of state build, 1.2 s each of applying the filters and of
     storage.
   - Rows that events list again (a family with no or almost no row on its start list):
     sesia parallel rows 1.76 s and bound propagation 0.74 s, hawaii parallel rows 0.52 s and
     row tightening 0.30 s, t11nonreg parallel rows 0.49 s and row tightening 0.41 s, dlr2 row
     tightening 0.17 s, motru bound propagation 0.17 s, square47 row tightening 0.10 s: 4.65 s
     (10%), 2.5 s of it in sesia.
   - The output path: finish 3.50 s and hash 4.37 s, 7.86 s (17%); without the hash 3.50 s
     of 42.74 s (8%). It is the same on all three sides: nothing has touched it yet.
   - The state build that is left: 5.77 s (12%), 2.93 s of it transfers and 2.63 s the host
     part.
   On the 30 of the 240 (6.88 s): the rules 3.36 s (49%, bound propagation 1.35 s), the output
   path 1.31 s (19%), the state build 0.96 s (14%), storage 0.69 s (10%), the filters 0.52 s
   (8%).

6. The next step, from these numbers
   Recommended: reductions applied in bulk on the device before the host state exists, for
   the families whose start lists the device already has.
   - It is the largest block that is left: sesia and dlr2 are 27.3 s of the 47.1 s of the nine
     (58%), and they are where the hybrid gains least (1.11x and 1.10x against the CPU tool
     with huge pages). Their time is the work of the reductions on the host state; a better
     list does not shorten it.
   - What their first calls do is on the device at the start: the 13.0M rows of sesia that row
     tightening edits and its 6.53M doubleton equations, the 8.09M singleton columns of dlr2,
     the 1.35M parallel rows of usafa with their buckets: 10.9 s of first calls.
   - Applied before the host state exists they shrink what comes after: sesia goes from 19.9M
     rows to 0.37M and dlr2 from 78.1M nonzeros to 10.9M, and with them their state build
     (2.3 s), the applying of the filters (1.2 s), storage (1.2 s) and the calls that follow
     (sesia: 13.0M findings of the row rules and 13.9M of dual fixing behind the tightening).
   - The other two candidates are smaller on the nine. The rows that events list again are
     4.65 s (10%), and 2.5 s of them are sesia's and go with its bulk reductions. The output
     path is 7.86 s with the hash (17%) and 3.50 s without it (8%).
   The order the numbers give: row tightening first (each row is edited alone, a map; it is
   the trigger of everything else in sesia), then the singleton columns (dlr2), then the
   doubleton equations.
   What is not known and belongs to that step: on the 30 of the 240 no instance was looked at
   for such a concentration (the rules are 49% there, bound propagation the largest family);
   reductions applied in bulk give the reduced model of the CPU engine bit for bit only when
   they are applied in its order, so the comparison of this step (equal hashes) needs a
   decision; the records of the postsolve have to come from the device's results.

   A small step on the host beside it, because it is the same on every set and no side has
   touched it: the output path, 17% of the hybrid on the nine, 19% on the 30 of the 240 and
   31% on the 35. The reduced model is read out into vectors that are filled with zeros on
   pages of 4 KiB and then hashed: waipa spends 1.49 s and 2.03 s on a model that lost 999
   columns. Fast memory for the reduced model and --no-hash where nothing verifies the hash
   are worth up to 7.9 s on the nine and 1.3 s on the 30.

7. Not done
   - No test of the filter kernels in the device test suite: the comparison is --check-filters
     on the 284 dumps and the variants of variants.sh. No random models, no build with
     assertions of the device project at this commit, no CCCL 3 build.
     The tests of the device project at the commit that ran (release build, ctest -LE
     device_alone, after the timed runs): 8 of 8 passed (flags_check_self_test, flags_check,
     state_build_test, context_test, device_arrays_test, singletons_test, fold_test,
     fills_test; 255 s). They cover the state build with the changed size plan, not the
     filters.
   - One thread per row is left in one place: the integral factor of an integer row that has a
     coefficient which is no integer (tighten_parts::integral_factor on the thread of the
     row). The longest filter kernels of the 284 dumps are there: bab2 0.065 s (2.0M
     nonzeros) and bab6 0.040 s (1.3M nonzeros), 0.0005 s and 0.0006 s with that family
     switched off; every other dump is at or below the 0.033 s of sesia.
   - The bound of the temporary storage of the second sort (64-bit keys) is an estimate with a
     margin, not read off the library. A sort that asks for more ends the filters of that
     call (the host computes them; the state is built all the same); no run did.
   - The filter phase with the one block of device memory (device_blocks_t::one_block) and the
     other kernel variants was not run; the managed path only in variants.sh.
   - The masks and keys land in vectors that are filled with zeros (0.54 s on the nine); they
     were not moved to the fast memory.
   - No filter is evaluated again after the build, as before.
   - The automatic choice of the state build (the device from 1.3e6 nonzeros) was not run
     with the filters: below the threshold the host builds the state and computes the filters,
     which cost more than they save there. Every hybrid run forced the device.
   - The run with --no-hash: the nine only, two passes; the other sets have the computed
     figure.
   - HiGHS was not run; its seconds for the nine on this node are one pass of step 1.
   - neos-2075418-temuka, the one model that differs from the CPU tool at its defaults, was
     not put through the solution check (as in the step "filters").
   - The table script ran beside the timed runs three times for one to two seconds (twice
     during the 240 of the first pass, once during the first instance of the passes with
     --no-hash), a summary of the nine reports once during the first pass, and short reads of
     the log every few minutes; the smallest of the passes is what is used.

Repeat
   On the node (inside the dev container), after tools/m2_build.sh hy3 <commit> with
   M2_PARTS="release device": results/hybrid/step3/node_runs.sh <tag> (check, time, nohash,
   ctest), then make_tables.sh <tag>, and variants.sh <dump name> ... for the other paths.
