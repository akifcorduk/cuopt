Hybrid step 7: one layer for the way arrays cross between host and device memory
================================================================================

Code      branch hybrid/step7 of the fork (base 629613bdf, hybrid/main). The tools that ran
          were built from cd1e786475b9829b9806c3f054b6fc4ee06ff940 (tools/m2_build.sh hy7,
          parts release and device, into $DEPS/build/m2_hy7; build_m2_hy7.txt). The base is
          the build of steps 5 and 6 ($DEPS/build/m2_hy56, from
          60d7065ef670f6f3a74ab45b3eea4532fd685c7d), not built again. The later commits of the
          branch add this directory only.
Machine   2u2g-spr-0417, dev container of slot a: Intel Xeon Gold 6444Y, 32 CPUs, one NVIDIA
          H200 NVL (144 GB) on PCIe generation 5 with 16 lanes, CUDA 12.9.86, g++ 14.4.0,
          glibc 2.39, Linux 6.17, transparent huge pages on "madvise". Other containers load
          the node: load average 3.4 to 6.1 at the starts of the steps (6.1 at the start of
          the timed passes, right after the pass with four processes of section 4). One
          process at a time and the GPU idle in the timed passes. 2026-11-30.
          Two reservations of this node: the first (job 6582127) ended in the middle of the
          timed passes. Every figure below but section 3 is from the second (job 6599998):
          the final build, its tests, section 4, all three timed passes and the parts.
          Section 3 (rates of the node) was measured in the first.
Sets      nine, dev (35), bench (240), "from 1e6" = from 1e6 nonzeros, as in steps 4 to 6.
Sides     a    CPU tool (gprs_presolve) at its defaults
          a2   CPU tool --huge-pages (the state and the arrays that the library asks huge
               pages for; no malloc setting)
          e0   base build, full hybrid (gprs_presolve_device --state-build device
               --start-filters --device-rounds), without the malloc setting: the API case
               before this step
          e0t  base build, full hybrid with glibc.malloc.hugetlb=1 (the default of the base
               tool; the 11.79 s of the combined README)
          e1   new build, full hybrid, --transfer staged
          e2   new build, full hybrid, --transfer locked (the default: auto is locked)
          e3   e2 with --no-huge-pages: the library asks for no huge page
          No side but e0t has the malloc setting: the tools no longer start themselves again
          with it (--malloc-huge-pages asks for it).
Times     result_t::seconds: from the entry of the library's call (for the device path from
          the first upload) to the result, the smallest of three alternating passes per
          instance and side, every side with --no-hash (node_runs.sh time; a pass runs a, a2,
          e0, e0t, e1, e2, e3 in turn on each dump; the passes took 934, 934 and 934 s).
          Everything that the layer does is inside: threads, staging blocks, pages, locks,
          unlocking, joining. Outside, as before: reading the dump, the CUDA context and the
          warm-up of a device process, and the release of the state after the timed part
          (state_release, reported beside it). call_seconds (new) is the wall clock around
          the library's call in the tool, that release included; the base tools do not
          report it.

Files     tables_spr0417_2.txt   step7_table.py on the timed passes and on the parts
          classes_spr0417_2.txt  step7_classes.py: the sides by size class
          equal_spr0417_2.txt    results against the base (section 4)
          tables_first_reservation.txt   the two passes that the first reservation completed,
                                 with the build before the last three changes (section 5)
          build_m2_hy7.txt, node_runs_log.txt, node_runs.sh, node_chain.sh, step7_equal.py
          transfers/             prep.cu, pages.cpp, lock.cu and their outputs (section 3)

1. The API case
   - No setting of the process: gprs_presolve and gprs_presolve_device run as a caller of
     the library runs them. --malloc-huge-pages is the old default, --no-malloc-huge-pages is
     accepted and changes nothing, "malloc_huge_pages" stays in the report.
   - The caller's arrays are what the tool read from the dump: plain allocations, 4 KiB
     pages, never locked, never reallocated by the library.
   - Inside the call the library asks for huge pages for its own blocks (madvise; a request,
     so a system without them is slower and not wrong: e3), creates pages on helper threads
     and page-locks with cudaHostRegister. "transfer" in the report says what the call did
     and holds the system's setting ("system_huge_pages": madvise on this node).
   - Helper threads: std::thread, options_t::state.transfer_threads (--transfer-threads,
     default 8, never more than the machine reports). They create pages, fill staging blocks,
     size arrays and unlock. They exist only in a call with an array of 4 MiB or more, and
     no result depends on them (section 4: one thread gives the same hashes).

2. The layer (device/include/gprs/device/transfer.hpp, device/src/transfer.cu)
   transfer_t is the one interface through which an array crosses. Its users (the device
   phase in rounds.cu, the state build with its image memory in state_build.cu and memory.cu,
   the filter download) call no cudaMemcpy between host and device any more:
     device_view(link, host, bytes, take)  the device view of a host array: a device block
                                 from take() that the layer fills (upload), or the host
                                 array itself where host and device share memory
     wait_uploads()              the views are complete
     expect(host, bytes)         a host array will take a device result: prepare it
     make_pages(host, bytes)     a block that the host writes next: create its pages
     fetch(host, device, bytes)  the host view of a device result; wait_results()
     read(host, device, bytes)   a few cells at once (status words, counters, scan totals)
     release_locks(), hand_over(work) / wait_for(ticket), begin(options) / finish(report)
   The mode is state_options_t::transfer (--transfer auto|staged|locked|shared), chosen at
   run time per call; the context owns the layer, presolve_rounds or the state source begins
   it, and the new hook state_source_t::settle(), which presolve() calls before it reads the
   clock, ends it and fills result_t::transfer.
     staged  what the code did: pageable arrays, the driver copies. Fallback and reference.
     locked  section 3. For x86 with a discrete GPU.
     shared  selected (auto would take it where it is built and the device shares the host's
             memory) and refused: the tool with a usage error, the library with a message.
             It plugs in as a third implementation: same_memory() true, so device_view()
             returns the host array and no block is taken, and image_memory_t::attach gives
             the host array as the block that kernels write, so the state's outputs are in
             place; upload(), expect() and release_locks() are empty; fetch() is a host copy
             only for a result that lives in a device block of its own (the model that the
             phase leaves, the filter masks).
   options_t::state.transfer_parts (--transfer-parts) switches the parts of locked one by
   one, for section 9.

3. What locked does, and what it rests on
   Measured first on this node with one 4 GiB block (transfers/prep_spr0417.txt,
   pages_spr0417.txt, lock_spr0417.txt; first reservation), GiB/s:
     cudaHostRegister, 64 MiB ranges, pages exist   71 (2 MiB pages) / 23 (4 KiB); the same
                                 on 1, 2, 4, 8 and 16 threads: the calls do not run side by
                                 side. Unregister 78 / 59, the same.
     a kernel launch of another thread while one thread locks: 0.83 ms each (2 MiB pages),
                                 1.67 ms (4 KiB), against 5 us alone: it waits for the lock
     one copy over two ranges that were locked by two calls: refused (invalid argument)
     upload from 4 KiB pages: pageable 10.8; locked in place, then copied, then unlocked
                                 12.4 (14.4 as a pipeline on 8 threads); through a ring of
                                 locked 4 MiB blocks 41.5 on 4 or 8 threads (16 MiB blocks 24)
     creating pages on 8 threads: one byte written per 4 KiB 43.8 (2 MiB pages) / 24.7
                                 (4 KiB); MADV_POPULATE_WRITE 31.1 / 20.6; a compare and
                                 swap of the byte with itself 43.5 / 25.0
     lock a 64 MiB range, then copy to it, range after range: 48.0 for both together
     memset of a block whose pages exist (what sizing a vector costs): 14.9 on one thread
   So:
   - Uploads: scheme (ii). Registering the caller's array in place (i) gains nothing, since
     locking 4 KiB pages is slower than the driver's own copy. A ring of two 4 MiB blocks per
     helper (64 MiB with 8), huge pages asked, pages made by the helpers, locked once; a
     helper copies a piece into its free block and sends it on its own stream while its
     other block is on its way. The first array of 32 MiB or more makes the ring; without
     one an upload is the driver's.
   - Downloads into the library's arrays, in place and without a further host copy:
     the state's arrays (array_t on the block of the state): told to the layer at landing,
       before the upload and the kernels; helpers create the pages; the calling thread locks
       a unit of 64 MiB right before it issues the copy of that unit, while the copy of the
       unit before is on its way; a helper unlocks after the build, beside the host's work
       (before the engine starts where every array is a block of its own: e3);
     the model that the phase leaves (std::vector, which is filled with zeros when it is
       sized): when the first round has kept the phase, helpers size the nine arrays and the
       two maps for the model of that moment (a round makes no model larger), which is their
       first touch; then as above, and the download makes them shorter without a write;
     the filter masks and keys: sized by helpers while the filter kernels run, then copied
       as pageable arrays (they are freed early in the engine, so they are not locked);
     the records of the singleton sub-step: grown by helpers side by side (and onto huge
       pages before the old elements move, which also helps staged), copied as pageable.
   - Locking on the calling thread, not beside it: a lock on a helper holds up every kernel
     launch (first build of the step, one run: the state kernels of waipa 0.047 s became
     0.158 s).
   - Overlap: the downloads run on a stream of their own behind an event of the context's
     stream; the state's results are issued before the filter kernels and arrive beside
     them.
   - The block of the state: after the targets, helpers create the pages of the whole block
     (from 16 MiB on), so the host part of the build (the copy of the model into the state)
     writes pages that exist. Without a change of a byte (compare and swap), so it may run
     beside the host; a unit that takes a download is left to its own task.

4. Results and tests (the final build)
   - One pass with the hash on all 284 dumps (four processes side by side), the base tools
     in the same pass: status, reduced sizes, hash and exit code equal those of the base for
     the full hybrid staged 284 of 284, locked 284 of 284, locked without huge pages 284 of
     284, locked with one helper thread 284 of 284; for the hybrid without the device phase
     staged 284 of 284, locked 284 of 284. 1704 of 1704 (equal_spr0417_2.txt). The same
     1704 of 1704 for the build of the first reservation.
   - Timed passes (no hash): no run without a result, no instance whose status or sizes
     differ between passes.
   - Node: host tests 868 tests, 0 failed, 74 pending. Device CTest: 11 tests, 10 passed and
     warm_up_test skipped (not written; at the base 9 passed and it was skipped). New:
     transfer_test, 176 round trips (host to device and back) in staged and in locked with
     1, 2 and 8 helpers: 0, 1, 4095, 4097 bytes, sizes that are no multiple of a piece or a
     unit, 100 MiB + 5 (larger than every ring), targets announced, touched before, fetched
     in two parts, and with the pages of the block around them made by helpers.
   - Mac: both host builds and their unit tests, 868 tests, 0 failed, 74 pending each.

5. Times (seconds; 2u2g-spr-0417, second reservation; no hash; smallest of three passes)

   set                         a      a2      e0     e0t      e1      e2      e3  e2 vs a  vs a2  vs e0
   nine (9)               60.570  47.078  12.263  11.714  12.099   7.828  14.440   7.74x  6.01x  1.57x
   dev (35)               10.391   7.991   3.856   3.664   3.878   2.853   4.745   3.64x  2.80x  1.35x
   dev from 1e6 (12)       9.777   7.479   3.403   3.248   3.423   2.420   4.238   4.04x  3.09x  1.41x
   bench (240)            13.506  11.218   6.341   5.930   6.352   5.701   7.244   2.37x  1.97x  1.11x
   bench from 1e6 (30)     9.275   7.647   3.269   3.107   3.270   2.706   3.877   3.43x  2.83x  1.21x

   call_seconds (entry to return, release included), nine: a 62.111, a2 47.399, e1 12.186,
   e2 7.923, e3 15.497; the 240: 13.851, 11.274, 6.386, 5.741, 7.441. state_release, nine:
   a 1.541, a2 0.321, e0 0.073, e1 0.074, e2 0.074, e3 0.778.
   Against the HiGHS Stage 1 reference of this node without the malloc setting (stored run,
   not run again): nine 522.242 s = 66.7x e2 (42.6x e0); the 240 130.562 s = 22.9x (20.6x);
   the 30 of the 240 from 1e6 nonzeros 100.209 s = 37.0x (30.7x).
   The 240 by size (classes_spr0417_2.txt), e0 and e2: below 1e5 nonzeros (114 instances,
   no helper thread in any) 0.814 and 0.829; 1e5 to 1e6 (96, helpers in 53) 2.258 and 2.165;
   1e6 to 1e7 (28) 3.027 and 2.556; from 1e7 (2) 0.241 and 0.150. e2 is the slower one on
   155 of the 240, by 0.025 s in sum, none of them from 1e6 nonzeros.
   e3 is slower than e0, whose library asks for huge pages; the base with --no-huge-pages is
   not among the sides (21.18 s on the nine in the stored two-pass run of this node,
   combined/api_spr0417; not run again).
   First reservation, the two passes it completed, with the build before the last three
   changes (7563ace5; tables_first_reservation.txt), nine: a 61.019, a2 47.357, e0 12.343,
   e0t 11.870, e1 12.240, e2 7.889, e3 14.178; the 240: 13.535, 11.232, 6.359, 5.947, 6.380,
   5.709, 7.198.

6. Transfers of the nine, before (e0) and after (e2)
                             bytes        e0                      e2
     phase upload          10.22 GiB   0.931 s  11.0 GiB/s    0.272 s  37.6 GiB/s
     phase download         5.32 GiB   1.228 s   4.3 GiB/s    0.511 s  10.4 GiB/s
     state build download  15.11 GiB   2.860 s   5.3 GiB/s    0.483 s  31.3 GiB/s
     filter download        0.35 GiB   0.080 s   4.4 GiB/s    0.039 s   8.9 GiB/s
     all                   31.00 GiB   5.099 s   6.1 GiB/s    1.305 s  23.8 GiB/s
   e1 4.919 s, e3 2.557 s, e0t 4.896 s. The 240: 7.75 GiB, e0 1.496 s, e2 0.918 s; its 30
   from 1e6 nonzeros: 5.37 GiB, 0.954 s and 0.464 s.
   What the layer did for it in e2 (sums of the nine): 0.022 s for threads, streams and the
   ring (0.56 GiB of ring blocks); helpers 5.107 s in sum for the pages of 37.29 GiB (the
   whole blocks of the states included), 1.940 s in sum for 10.19 GiB of staged pieces,
   1.123 s in sum for sizing arrays; locking 19.67 GiB took 0.481 s of the calling thread
   (inside the download seconds above), unlocking 0.259 s of a helper beside the host's
   work; the calling thread waited 0.160 s for pages or for an array that a helper sized;
   the end of the layer 0.011 s. 18.23 of the 20.78 GiB of downloads went into locked
   memory.

7. Where the seconds go on the nine (e0 | e2)
   device phase 3.662 | 2.297 (upload 0.931 | 0.272, kernels 0.788 | 0.792, compaction
   0.146 | 0.148, download 1.228 | 0.511, composition 0.461 | 0.465); state build 4.224 |
   1.170 (transfers 2.860 | 0.483, kernels 0.094 | 0.094, host part 1.246 | 0.568); filters
   0.136 | 0.097 (kernels 0.056 | 0.058, download 0.080 | 0.039); applying the filters 0.236
   | 0.240; host rules 2.364 | 2.371 (parallel rows 1.150 | 1.158, propagation 0.549 |
   0.549, singleton columns 0.322 | 0.320, doubleton 0.196 | 0.197); storage 0.083 | 0.083;
   output 1.518 | 1.518. Moving arrays is 1.305 s of e2's 7.828 s (17%, before 5.099 of
   12.263, 42%); all kernels together 0.944 s.

8. The nine per instance
   instance                  nnz       a      a2      e0     e0t      e1      e2      e3  e2 vs a  e2 vs e0  transfers e0 | e2
   neos-4535459-waipa  256963402  10.506   6.879   2.855   2.820   2.856   1.300   3.108   8.08x    2.20x    1.527 | 0.262
   hawaiiv10-130       183263061  11.080   8.183   3.282   3.255   3.291   1.878   4.426   5.90x    1.75x    1.458 | 0.251
   dlr2                 78091589  12.446   9.969   2.391   2.117   2.221   1.801   2.475   6.91x    1.33x    0.937 | 0.378
   neos-4332810-sesia   47513027  14.390  12.196   0.752   0.667   0.756   0.648   0.804  22.22x    1.16x    0.265 | 0.156
   t11nonreg            46841437   4.892   4.045   1.181   1.122   1.180   0.888   1.471   5.51x    1.33x    0.328 | 0.083
   square47             27329856   1.508   1.289   0.158   0.155   0.157   0.095   0.191  15.80x    1.65x    0.090 | 0.036
   neos-3740487-motru   26433474   3.369   2.553   1.023   0.977   1.015   0.756   1.308   4.45x    1.35x    0.282 | 0.069
   a2864-99blp          20078717   1.127   0.913   0.059   0.057   0.059   0.041   0.059  27.22x    1.43x    0.035 | 0.016
   usafa                16485102   1.251   1.051   0.562   0.543   0.564   0.420   0.598   2.98x    1.34x    0.177 | 0.054

9. Each change by itself (nine; a run of its own, three passes; --transfer-parts)
                                        total   what moved
   staged                              12.120
   only the ring for uploads           11.466   phase upload 0.936 to 0.275
   only pages and locks for targets     9.739   state transfers 2.855 to 0.469
   only arrays sized by helpers        11.570   phase download 1.060 to 0.558, filter
                                                download 0.077 to 0.038
   only the pages of the state block    9.330   host part 1.250 to 0.554; state transfers to
                                                0.753 (pageable copies into pages that exist)
   targets and the stream of their own  9.738   nothing against the targets alone
   all                                  7.859
   all but the ring                     8.501   +0.642
   all but the arrays sized by helpers  8.438   +0.579
   all but the pages of the block       8.522   +0.663 (host part 1.249)
   all but the stream of its own        7.855   -0.004: the overlap gives nothing here (the
                                                filter kernels of the nine are 0.058 s)
   all, 4 helpers                       7.895   upload 0.255, state transfers 0.535
   all, 16 helpers                      7.957   upload 0.313, state transfers 0.542
   Kept: all of them; 8 helpers. The stream of its own is kept as built: it costs nothing.
   The same build's staged side also has the record arrays that grow onto huge pages: phase
   download 1.228 (e0) to 1.061 (e1), dlr2 2.391 to 2.221.
   Hybrid without the device phase (the state build uploads the model), nine: staged 34.118,
   locked 29.129 (state transfers 5.115 to 1.114, host part 2.368 to 1.523, filter download
   0.201 to 0.088).

10. Seen and left
   - Locking is what the downloads cost now: 0.481 s of the calling thread on the nine,
     about 40 GiB/s where the lock of a unit runs beside a copy and beside helpers that
     make pages (71 alone). It cannot leave the calling thread without holding up kernel
     launches. A block of the state mapped at entry for the bound of the sizes and locked
     while the phase waits for its kernels would take it off the path where the phase is
     long; not built (a block for a bound is too large when the phase removes much).
   - The phase download is 10 GiB/s: its vectors are filled with zeros when they are sized
     (a helper does it, one thread per vector) and the records of the
     singleton sub-step (dlr2: 1.8 GiB) grow per sub-step and cross as pageable copies.
     model_t and the record stack on arrays that are sized without a fill would end both.
   - The host's own first touches are the next item of this kind: the pages of the state
     block made by helpers took 0.66 s off the host part. The output (1.52 s) and the
     composition (0.47 s) write fresh arrays on the calling thread; not touched here.
   - e0t against e0: the malloc setting is worth 0.55 s on the nine in the base (composition
     0.461 to 0.322, phase download 1.228 to 1.051, rules 2.364 to 2.229): vectors of the
     engine that ask for no huge pages themselves.
   - Small instances: without an array of 4 MiB the layer starts nothing; the 114 instances
     of the 240 below 1e5 nonzeros are 0.015 s slower in sum (0.13 ms each).
   - The first cudaHostRegister of a process is inside the timed call: the warm-up build is
     too small to lock anything.
   - fold.cu reads the class counts of the fold back with its own cudaMemcpyAsync (a few
     hundred bytes): a launch function has a stream and no context.
   - The managed path of the image memory (memory_path_t::managed) keeps its own copies; it
     is the earlier form of what shared is for.

11. Not done, not verified
   - shared is not built, and no machine with shared memory was at hand.
   - One node. On a link slower than PCIe generation 5 the ring and the locks gain less.
   - No run on a system without transparent huge pages (e3 asks for none, which is not the
     same as a system that refuses them) and none with a limit on locked memory: a lock that
     the runtime refuses leaves the unit pageable (the code path ran in no test).
   - The device project was not built with assertions at this commit.
   - HiGHS and the base with --no-huge-pages were not run again.
   - Resident memory was not measured: the arrays of the phase's model are sized for the
     model after the first round and keep that capacity until the call ends.

Repeat
   On the node (inside the dev container): results/hybrid/step7/node_chain.sh <node tag>
   <commit> equal time parts tables builds the commit as m2_hy7 with every CTest and runs
   the steps of node_runs.sh; rates runs the three programs of transfers/.
