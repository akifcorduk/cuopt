Hybrid steps 5 and 6 together: one timing of the merged build on one node
=========================================================================

Code      hybrid/main of the fork. The tools that ran were built from
          60d7065ef670f6f3a74ab45b3eea4532fd685c7d (the merge of hybrid/step5 and
          hybrid/step6; tools/m2_build.sh hy56, parts release and device, into
          $DEPS/build/m2_hy56; build_m2_hy56.txt). Host tests on the node: 868 tests, 0 failed,
          74 pending; device CTest: 10 of 10 passed.
Machine   2u2g-spr-0417, dev container of slot a: Intel Xeon Gold 6444Y, 32 CPUs, one NVIDIA
          H200 NVL (144 GB). One process at a time and the GPU idle in the timed passes; load
          average of the node 3.2 to 5.2 (work in other containers). 2026-11-30.
          Not the node of steps 1 to 4 (ipp2-0047) and not the node of step 5's own tables
          (ipp2-0708): the seconds of those READMEs do not compare with these.
Sets      nine, dev (35), bench (240), "from 1e6" = from 1e6 nonzeros, as in steps 4 and 5.
Sides     a  CPU        gprs_presolve, default options
          b  CPU huge   gprs_presolve --huge-pages (the tool starts itself once more with
                        glibc.malloc.hugetlb=1, step 6)
          c  hybrid     gprs_presolve_device --state-build device --start-filters
          d  step 4     c with --device-rounds --no-device-doubleton --no-device-singleton-cols
                        --device-continuous-min-entries 8
          e  all        c with --device-rounds
          c, d and e have the fast memory of the device tool and the malloc setting by default.
Times     seconds of the engine (for d and e the phase from the upload plus the engine on what
          it left), every side with --no-hash, the smallest of three passes per instance and
          side; a pass runs a, b, c, d, e in turn on each dump (combined_runs.sh, step time).
          The passes took 653, 655 and 654 s.
          Outside every figure, as before: reading the dump, and the one-off cost of a device
          process (CUDA context 0.24 s and warm-up 0.01 s per process: 2.3 s for the nine
          processes of the nine, 60 s for the 240 processes of the 240). A solver process pays
          it once.

Files     tables.txt, timing.csv   tools/hybrid_step5_table.py on the timed passes
          equal.txt                the merged build against step 5's stored results
          highs/*.csv              the HiGHS reference runs on this node
          build_m2_hy56.txt, node_runs_log.txt, combined_runs.sh, highs_nine.sh

1. Results of the merged build
   One pass of e with the hash on all 284 dumps (four side by side): status, reduced sizes,
   hash and exit code equal those that step 5 stored (its determinism passes, ipp2-0047) on
   284 of 284 (equal.txt). In the timed passes no run is without a result and no instance
   differs between passes in status or sizes; the status of e differs from the CPU tool at
   its defaults on one instance (neos-2075418-temuka, the known work-budget effect).

2. Times (seconds)

   set                         a CPU  b CPU huge  c hybrid  d step 4   e all  e vs a  e vs b  e vs c  e vs d
   nine (9)                   60.721      44.487    31.403    25.689  11.788   5.15x   3.77x   2.66x   2.18x
   dev (35)                   10.407       7.621     3.885     3.879   3.651   2.85x   2.09x   1.06x   1.06x
   dev from 1e6 (12)           9.791       7.136     3.545     3.479   3.234   3.03x   2.21x   1.10x   1.08x
   bench (240)                13.552      10.828     7.412     6.289   5.927   2.29x   1.83x   1.25x   1.06x
   bench from 1e6 (30)         9.287       7.434     4.904     3.535   3.106   2.99x   2.39x   1.58x   1.14x

   HiGHS, the Stage 1 reference of the project (HiGHS with the rule set of Stage 1: build
   diag2, variant stage1c, presolve seconds of baseline_tool; not stock HiGHS), on this node,
   one pass each, one process at a time:
                               plain    with glibc.malloc.hugetlb=1    against e (plain / with)
   nine (9)                  522.242    471.439                        44.3x / 40.0x
   bench from 1e6 (30)       100.209     91.249                        32.3x / 29.4x
   tables.txt uses the figures with the setting.

   The nine per instance
   instance                  nnz   a CPU  b CPU huge  c hybrid  d step 4  e all  e vs a   HiGHS (with)
   neos-4535459-waipa  256963402  10.520       6.857     2.766     2.811  2.816   3.74x    76.218
   hawaiiv10-130       183263061  11.128       8.150     4.474     4.437  3.326   3.35x   121.124
   dlr2                 78091589  12.463       8.882     8.150     7.713  2.122   5.87x    56.273
   neos-4332810-sesia   47513027  14.396      10.842     9.997     7.902  0.667  21.58x   101.495
   t11nonreg            46841437   4.924       4.012     3.030     1.106  1.126   4.37x    43.595
   square47             27329856   1.529       1.302     0.883     0.155  0.155   9.85x    15.631
   neos-3740487-motru   26433474   3.377       2.506     0.962     0.970  0.978   3.45x    26.346
   a2864-99blp          20078717   1.128       0.903     0.568     0.056  0.057  19.93x    20.114
   usafa                16485102   1.256       1.031     0.572     0.538  0.541   2.32x    10.642

3. Where e's 11.788 s go on the nine
   state build 4.213 (transfers 2.872, host part 1.224, kernels 0.094); device phase 3.358
   (upload 0.932, download 1.064, kernels 0.788, composition 0.322, compaction 0.145); host
   rules 2.244 (parallel rows 1.135, propagation 0.545, singleton columns 0.254, doubleton
   0.162); output 1.502; filters 0.347. Moving arrays between host and device is 4.87 s
   (41%); all kernels together 0.94 s (8%).

4. Not done
   - No correctness run of its own beyond section 1: the checks of step 5 (check tool on the
     284 dumps, solver checks on the 31 of the dev set) ran with step 5's build; the merged
     build has the same results by hash.
   - HiGHS: one pass per variant; the 35 have no reference (the 240 have one, section 5).
   - One node only.

5. All 240 with the HiGHS reference (added later on 2026-11-30)
   The HiGHS reference on the other 210 instances of the 240 (below 1e6 nonzeros), same
   node, one pass per variant, one process at a time (transfers/highs240.sh,
   highs/bench_small_*.csv; no run reached the time limit). With the 30 of section 2
   (transfers/all240.py, transfers/all240.txt; seconds):

   nonzeros       n   a CPU  b CPU huge  c hybrid  d step 4   e all  HiGHS (with)  HiGHS plain  e vs a  e vs b  HiGHS (with) / e
   below 1e5    114   0.366       0.306     0.302     0.553   0.773         1.918        2.106   0.47x   0.40x    2.5x
   1e5 to 1e6    96   3.899       3.088     2.206     2.201   2.047        26.251       28.248   1.90x   1.51x   12.8x
   from 1e6      30   9.287       7.434     4.904     3.535   3.106        91.249      100.209   2.99x   2.39x   29.4x
   all 240      240  13.552      10.828     7.412     6.289   5.927       119.418      130.562   2.29x   1.83x   20.1x

   Instances on which e is the faster one: against a 13 / 91 / 28 (132 of 240), against b
   2 / 83 / 28 (113), against HiGHS (with) 68 / 95 / 30 (193).
   - The device is forced on every instance. Below 1e5 nonzeros e is slower than the CPU
     tool in sum (0.77 s against 0.31 s). e is slower than b on 127 instances (0.67 s in
     sum); the two above 1e6 nonzeros are bab2 (0.257 against 0.167 s) and bab6 (0.164
     against 0.106 s). e is slower than HiGHS (with) on 47 instances (0.17 s in sum), all
     but one below 12,000 nonzeros (neos-1122047: 0.080 against 0.062 s).
   - Computed from these runs, not run: the CPU tool with huge pages below 1e5 nonzeros and
     e from there gives 5.46 s for the 240; the faster of the two on every instance 5.26 s.
   - From 1e6 nonzeros, HiGHS (with) / e per instance: 4.9 (bab6) to 103 (square47), median
     20.2.
   - The CUDA context of the 240 one-process runs is 57.9 s (0.24 s each), outside the table.
   - Reduced sizes on the 240 (step5/sizes.csv; the merged build has the same results, section
     1): e removes 33.63% of the nonzeros (151,266,949 to 100,393,694), the HiGHS reference
     31.76% (to 103,230,060). e keeps fewer nonzeros than the reference on 78 instances, the
     same number on 162, more on none.

6. Transfers: what the link of this node gives and what e gets (transfers/)
   Bytes and seconds of e's transfers in the stored runs (bytes.py, bytes_spr0417.txt), nine:
     phase upload           10.22 GiB   0.945 s   10.8 GiB/s
     phase download          5.32 GiB   1.086 s    4.9 GiB/s
     state build download   15.11 GiB   2.904 s    5.2 GiB/s
     filter download         0.35 GiB   0.075 s    4.6 GiB/s
   31.0 GiB in 5.01 s. The 240: 7.74 GiB in 1.40 s at the same rates.
   Rates of one 4 GiB block on this node (xfer.cu, touch.cu; PCIe generation 5, 16 lanes;
   xfer_spr0417.txt, xfer_spr0417_2.txt, touch_spr0417.txt), GiB/s:
     page-locked host memory           down 53.3   up 51.9   both at once 47.0 each
                                       two uploads at once 25.9 each
     pageable, touched before          down 20.8   up 10.9
     pageable, never touched           down 2.4 (4 KiB pages)   5.5 (2 MiB pages)
     first touch alone, 2 MiB pages    8.7 / 28.3 / 39.1 / 41.9 on 1 / 4 / 8 / 16 threads
     first touch alone, 4 KiB pages    3.1 / 11.5 / 21.7 / 34.9
     cudaHostRegister, touched memory  74.4 (2 MiB pages)   19.3 (4 KiB)
     cudaHostRegister, never touched   10.0 (2 MiB pages)    5.3 (4 KiB)
     cudaHostAlloc                     4.1 (0.97 s for 4 GiB); cudaFreeHost 13.9
     host memcpy, one thread           14.1
   e's uploads run at the rate of pageable memory and its downloads at the rate of pageable
   memory that was never touched: a fifth and a tenth of what the link gives. At the rate of
   the link the 31.0 GiB of the nine are 0.6 s; the other 4.4 s are work of the host on its
   own memory (page faults of the target, the driver's copy through its buffer).
   First CUDA call of a process: 0.24 to 0.25 s with CUDA_MODULE_LOADING=EAGER and with LAZY
   (three runs each; CUDA 12.9): module loading is not what it costs.

7. The nine as a library caller gets them: no process-wide malloc setting (added 2026-11-30)
   The owner: the program is provided through an API most of the time, so a setting of the
   process (glibc.malloc.hugetlb, which the tools apply by starting themselves once more)
   is not ours to set. What the library can do inside the call is ask for huge pages for
   its own large arrays (madvise; needs transparent huge pages `madvise` or `always` in the
   system, `madvise` on this node). Two passes, smallest per instance, no hash
   (transfers/api_case.sh, transfers/api_case_spr0417.txt); seconds on the nine:
     CPU tool at defaults                                        60.775
     CPU tool, the library's own huge pages                      47.371   (with the process setting 44.487)
     full hybrid, the library's own huge pages                   12.310   (with the process setting 11.757)
     full hybrid, no huge pages at all (--no-huge-pages)         21.184
   The process setting is 0.55 s of the hybrid's time; the library's own requests are 8.9 s.
   From here on the sides without the process setting are the ones that count; the HiGHS
   reference to compare with is its plain run (nine 522.242 s, the 240 130.562 s).
