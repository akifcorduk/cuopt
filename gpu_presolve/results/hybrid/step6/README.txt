Hybrid step 6: host memory and copies that no rule needs
=========================================================

Code      branch hybrid/step6 of the fork (base 46836d976, hybrid/main). The tools that ran
          were built from ee9c43abecbf4ab0005504de66b3b4ef1420abd7 (tools/m2_build.sh hy6,
          parts release and device, into $DEPS/build/m2_hy6). The base is the build of step 4
          ($DEPS/build/m2_hy4, from ff98f33837144ef1e2f7f2f611f83132a11ad415), not built again.
Machine   2u2g-spr-0417, dev container of slot a: Intel Xeon Gold 6444Y, 32 CPUs, one NVIDIA
          H200 NVL (144 GB), CUDA 12.9.86, g++ 14.4.0, glibc 2.39, transparent huge pages on
          "madvise". One process at a time and the GPU idle in the timed passes; the load
          average of the node was 3.4 to 4.4 at the starts of the steps after the first (work
          in other containers; 7.1 at the start of the timed passes, right after the pass
          with four processes of section 2). 2026-11-30.
          This is not the node of step 4 (ipp2-0047, 48 CPUs): the seconds of the two READMEs
          do not compare. Base and new ran here in turn.
Sets      nine, dev (35), bench (240), "from 1e6" as in step 4.
Sides     a CPU (gprs_presolve), b CPU huge (--huge-pages), c hybrid (gprs_presolve_device
          --state-build device --start-filters), d hybrid + device phase (c with
          --device-rounds); base = the tools of step 4, new = the tools of this step.
Times     seconds of the engine without the hash (every run with --no-hash; for d the phase
          plus the engine), the smallest of three passes per instance and side; a pass runs
          base_b, new_b, base_c, new_c, base_d, new_d in turn on each dump (node_runs.sh
          time, tools/hybrid_step6_run.py). Side a: one pass. A split is that of the fastest
          pass of the instance.

Files
  tables_time.txt, timing_time.csv   the timed passes: totals, split, the nine per instance
  tables_parts.txt                   side d with the changes switched one by one (section 4)
  tables_cpu.txt                     side a, one pass
  equal.txt, paths.txt               status, sizes and hash against the base (section 2)
  build_m2_hy6.txt, node_runs_log.txt, node_runs.sh
  first_build/                       the first build of the step on ipp2-0050 (section 6)

1. What changed
   (1) Huge pages for every block of a tool run. With huge pages for the state (--huge-pages,
       the default of the device tool) the tools start themselves once more with
       glibc.malloc.hugetlb=1 in GLIBC_TUNABLES (tools/gprs_presolve.cpp), so that malloc asks
       for huge pages for every block it maps: the vectors of the rule families, the lists,
       the postsolve records, the filters, the model that the tool read and the result. The
       state had them since step 3; everything else of the engine is std::vector and was on
       pages of 4 KiB. --no-malloc-huge-pages leaves the tunable out; "malloc_huge_pages" in
       the report says whether the process has it. Linux with glibc from 2.35 on. This is a
       setting of the process and no change of the library: a caller of the library gets it
       by setting the variable before it starts.
   (2) Output. reduced_model (src/state_storage.cpp) gives every array of the model its
       capacity and fills it by appending, so that no element is written twice (before: a
       zero fill by resize, then the copy). Rows that follow each other in the store and
       hold no tombstone and no term of a fixed column go out as one range: their values
       always, their column indices when no column left the model; otherwise the indices are
       mapped entry by entry through a block of 1,024 that stays in the cache. With
       options_t::state.huge_pages the arrays ask for huge pages themselves
       (prefer_huge_pages, include/gprs/memory.hpp). The read-out was one pass over the data
       and still is; the test that a row is sorted is inside that pass, and the comparison
       with the input model runs only when the sizes are equal.
   (3) Lists. With the start filters the state is made with empty lists
       (built_arrays_t::lists_follow): the build put every row on six lists and every column
       on four (26 and 18 bytes per row and column, filled with zeros and then written) and
       apply_start_filters replaced them at once. Not with --phase-hashes, whose hash of the
       built state reads the lists. Without the filters (the CPU sides) the lists are made in
       one pass, on huge pages when the state is.
   (4) Filter download. The masks and keys ask for huge pages before they are sized
       (device/src/state_build.cu). They are still filled with zeros once: std::vector.
   (5) The work arrays by row of the parallel rows (seed and first call) and their array by
       column ask for huge pages when the state has them.
   (6) The copies of the input from the device (host_part_t::copies, GPRS_HOST_PART=copies):
       built and measured, and not the default, because it is slower (section 4).
   (7) result_t::seconds_release covers the work arrays of the families as well as the state.
   Nothing that a rule does changed.

2. Results (284 dumps: 9 + 35 + 240)
   - Status, sizes and hash of the reduced model against the base (the three timed passes of
     step 4), one pass with the hash: CPU tool at its defaults 284 of 284 equal, CPU tool
     with --huge-pages 284 of 284, hybrid 284 of 284, hybrid with the device phase 284 of
     284 (equal.txt). The same 1136 of 1136 for the two earlier builds of the step.
   - The other paths of the new build, with the hash (paths.txt): the hybrid with the device
     phase without the malloc tunable, with the copies of the input from the device, with the
     whole host part from the device; the hybrid on plain memory (--no-huge-pages
     --host-arrays zero_filled); the CPU tool with --huge-pages without the tunable; the CPU
     tool with --start-filters (against the hybrid, whose results it had in step 4): 284 of
     284 equal in each, 1704 of 1704.
   - The timed passes ran without the hash: they add nothing to this.
   - Host, on the Mac: both builds (with and without assertions) and their unit tests, 864
     tests, 0 failed, 74 pending each, as at the base.
   - Device project at the commit that ran: ctest -LE device_alone 8 of 8 passed
     (state_build_test 208 s).

3. Times (seconds; 2u2g-spr-0417; no hash; smallest of three alternating passes)

   set                    base b   new b   base c   new c   base d   new d    b      c      d
   nine (9)               49.767  44.662   36.224  31.371   29.987  25.499  1.11x  1.15x  1.18x
   dev (35)                8.725   7.621    4.821   3.902    4.777   3.841  1.14x  1.24x  1.24x
   dev from 1e6 (12)       8.197   7.146    4.447   3.563    4.357   3.467  1.15x  1.25x  1.26x
   bench (240)            11.652  10.756    8.115   7.405    6.824   6.046  1.08x  1.10x  1.13x
   bench from 1e6 (30)     7.986   7.422    5.372   4.896    3.926   3.443  1.08x  1.10x  1.14x

   Side a, one pass: nine base 62.293, new 61.376; dev 10.618, 10.680; bench 13.527, 13.370;
   bench from 1e6 9.307, 9.218. New d against new a: 2.41x on the nine, 2.78x on the 35,
   2.21x on the 240; against new b 1.75x, 1.98x, 1.78x.

   The items that changed, side d (the full split of every set and side is in
   tables_time.txt):
                              nine (9)          bench from 1e6 (30)   bench (240)
                              base     new      base     new          base     new
   state build, host part     2.812    2.101    0.367    0.269        0.575    0.422
   state build, transfers     3.860    3.905    0.541    0.545        0.820    0.825
   filter download            0.367    0.191    0.089    0.055        0.157    0.105
   applying the filters       1.001    0.835    0.173    0.128        0.286    0.214
   rules                     14.337   12.346    1.332    1.265        2.234    2.111
   storage                    1.235    1.233    0.143    0.140        0.263    0.248
   finish (output)            3.014    1.588    0.524    0.312        0.767    0.459
   device phase               2.914    2.870    0.541    0.517        1.287    1.234
   total                     29.987   25.499    3.926    3.443        6.824    6.046
   Side b on the nine: state build 15.584 to 14.658, rules 28.594 to 25.827, finish 3.019 to
   1.613, storage 2.180 to 2.175.

   The nine per instance
   instance                  nnz  base b   new b  base c  new c  base d  new d  finish base d, new d
   neos-4535459-waipa  256963402   7.563   6.905   3.488  2.775   3.503  2.804  1.294  0.626
   hawaiiv10-130       183263061   8.798   8.225   4.992  4.468   4.937  4.421  0.912  0.435
   dlr2                 78091589  10.427   8.940   9.574  8.123   9.013  7.666  0.193  0.124
   neos-4332810-sesia   47513027  12.728  10.869  11.652  9.972   9.235  7.763  0.064  0.060
   t11nonreg            46841437   4.168   3.995   3.213  3.047   1.276  1.107  0.211  0.115
   square47             27329856   1.323   1.295   0.904  0.877   0.176  0.153  0.055  0.034
   neos-3740487-motru   26433474   2.727   2.492   1.204  0.965   1.197  0.989  0.255  0.176
   a2864-99blp          20078717   0.926   0.907   0.576  0.570   0.061  0.056  0.007  0.004
   usafa                16485102   1.106   1.033   0.621  0.573   0.589  0.541  0.022  0.014

4. Each change by itself (side d; nine and the 30 of the 240 from 1e6; three passes)
   A second run on the same node (node_runs.sh parts; tables_parts.txt): the base, the base
   with the tunable in its environment, the new build without the tunable
   (--no-malloc-huge-pages), the new build, the new build with the copies of the input from
   the device (GPRS_HOST_PART=copies).

   nine (9)                  base   base + tunable   new, no tunable     new   new + device copies
   total                   30.044           25.658            27.977  25.475                25.646
   state build, host part   2.828            2.409             2.174   2.107                 0.473
   state build, transfers   3.886            3.878             3.897   3.889                 5.709
   filter download          0.369            0.190             0.194   0.190                 0.190
   applying the filters     1.002            0.789             0.934   0.832                 0.840
   rules                   14.336           12.190            14.589  12.332                12.295
   finish (output)          3.022            1.669             1.618   1.595                 1.605
   release                  0.150            0.099             0.305   0.125                 0.125
   bench from 1e6 (30)
   total                    3.933            3.465             3.623   3.441                 3.474
   state build, host part   0.368            0.312             0.273   0.269                 0.063
   filter download          0.090            0.055             0.065   0.055                 0.057
   applying the filters     0.176            0.124             0.145   0.128                 0.126
   rules                    1.336            1.260             1.345   1.267                 1.266
   finish (output)          0.526            0.305             0.354   0.313                 0.317
   (release of the two base columns is the state alone.)

   - The tunable alone, on the tools of the base, gives 4.386 of the 4.569 s on the nine
     (30.044 to 25.658) and 0.468 of the 0.492 s on the 30. Most of it is in the rules
     (14.336 to 12.190) and in the output (3.022 to 1.669): pages of 4 KiB under the vectors
     of the families and of the result.
   - The changes of the library without the tunable give 2.067 s on the nine (to 27.977) and
     0.310 s on the 30; on top of the tunable 0.183 s (25.658 to 25.475) and 0.024 s.
   - Output: 3.022 to 1.618 s by itself (waipa 1.295 to 0.634, hawaii 0.911 to 0.442), and
     1.669 to 1.595 on top of the tunable; on the 30 0.526 to 0.354, and 0.305 to 0.313.
   - Lists: host part 2.828 to 2.174 by itself, 2.409 to 2.107 on top of the tunable (dlr2
     0.647 to 0.530, sesia 0.576 to 0.445). Part of it comes back where the lists are first
     used: applying the filters 0.789 to 0.832 and the rules 12.190 to 12.332 with the
     tunable, the rules 14.336 to 14.589 without it.
   - Filter download: 0.369 to 0.194 by itself; nothing on top of the tunable (0.190).
   - Applying the filters (the parallel rows' arrays): 1.002 to 0.934 by itself.
   - Copies of the input from the device: host part 2.107 to 0.473, transfers 3.889 to
     5.709: the call is 0.171 s slower on the nine and 0.033 s on the 30. The download into
     pageable memory costs more than the host copy that it saves. Not the default.

5. The end of a call
   seconds_release (the work arrays of the families and the state; no part of the seconds
   above), sum of the nine: new b 0.151, new c 0.151, new d 0.126; of the 35: 0.029, 0.025,
   0.025; of the 240: 0.045, 0.030, 0.025. The base reports the state alone: 0.152, 0.154,
   0.141 on the nine. Without the tunable the new build takes 0.305 s on the nine for d
   (sesia 0.148, dlr2 0.091), with it 0.125 s (section 4).
   Nothing was changed for it beyond the pages: the state is one mapping, and with the
   tunable the vectors of the families are huge pages that go back in few calls. What the
   device phase and the tool end after the call (the host model of the phase, the result) is
   in no figure, as before.

6. The first build of the step, on ipp2-0050
   The first build (ee1bd5bca0c234bb86191d48b46f63474df028ae) ran the same passes on
   ipp2-0050 (48 CPUs, H200) before that node ended: first_build/. It had the copies of the
   input from the device as the default and a read-out loop that kept its position in
   memory. Nine: b 61.540 to 52.363, c 43.024 to 34.915, d 33.956 to 26.194; the 240: 14.077
   to 12.748, 9.494 to 8.396, 7.658 to 6.439; the 35: 11.067 to 9.080, 5.242 to 3.760, 5.120
   to 3.616. On that node the tools of the base with the tunable alone took 25.762 s for d
   and 51.975 s for b on the nine (one pass; 34.066 and 61.780 without it in the same
   pass). Its CPU tool at the defaults took 1.0 s more for the output on the nine than the
   base (4.567 against 3.556 s, one pass): the appender's count was a store and a load per
   nonzero. The fix is in the build that this README reports (side a: 2.997 against 3.037).

7. Seen and left
   - No block is handed over. model_t holds std::vector and the state holds array_t on a
     memory resource, so no block can change its owner; handing the store over where nothing
     was removed needs model_t on the array type, which the device phase and the composition
     of the other branch read. The output of waipa is 0.63 s for 3.1 GB on one thread.
   - The model is still copied twice on the host in d: the phase downloads it into a
     model_t and the state build copies it into the state (host part 2.10 s on the nine).
     The copies from the device do not help (section 4); handing the download of the phase
     over does, and is in rounds.cu.
   - Transfers of the state build, 3.9 s on the nine for d, are now its largest item: the
     download of the column store, the twins and the activities into pageable memory.
     Page-locked arrays exist (--host-arrays locked) and were not timed here.
   - Applying the filters, 0.84 s on the nine: the lists from the masks (two passes with a
     loop over the bits of every row and column) and the fill of the parallel rows' arrays
     by row.
   - Storage, 1.23 s on the nine for d: compaction and rebuild of the line stores, whose
     result the rules read. A rebuild that moves the columns fills its new store with zeros
     first (resize_lines); not measured.
   - Filter download, 0.19 s on the nine: one zero fill is left (std::vector).

8. Not done, not verified
   - HiGHS was not run, and not with the tunable; its seconds of steps 1 and 4 are from
     other nodes.
   - The seconds are from one node. The first build suggests that the tunable is worth more
     on ipp2-0050 (section 6); the final build was not run there.
   - The tunable makes every mapped block of the process ask for huge pages; the resident
     memory of a run was not measured.
   - host_part_t::copies has no test in the device test suite; its results are equal on
     the 284 dumps.
   - The attribution for side b (parts_b of node_runs.sh) did not run.
   - No build with assertions of the device project at this commit.

Repeat
   On the node (inside the dev container), after tools/m2_build.sh hy6 <commit> with
   M2_PARTS="release device" M2_TARGETS=gprs_presolve:
   results/hybrid/step6/node_runs.sh <tag> $DEPS/src/m2_hy6 equal time cpu paths ctest parts
   tables.
