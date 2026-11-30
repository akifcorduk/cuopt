Hybrid step 7: one layer for the way arrays cross between host and device memory
================================================================================

Code      branch hybrid/step7 of the fork (base 629613bdf, hybrid/main). The tools that ran
          were built from 7563ace546f09268dadaa11d685c3fb781d4df8a (tools/m2_build.sh hy7,
          parts release and device, into $DEPS/build/m2_hy7; build_m2_hy7.txt). The base is
          the build of steps 5 and 6 ($DEPS/build/m2_hy56, from
          60d7065ef670f6f3a74ab45b3eea4532fd685c7d), not built again. The later commits of the
          branch add this directory only.
Machine   2u2g-spr-0417, dev container of slot a: Intel Xeon Gold 6444Y, 32 CPUs, one NVIDIA
          H200 NVL (144 GB) on PCIe generation 5 with 16 lanes, CUDA 12.9.86, g++ 14.4.0,
          glibc 2.39, Linux 6.17, transparent huge pages on "madvise". Other containers load
          the node: load average @@LOAD@@ at the starts of the steps. One process at a
          time and the GPU idle in the timed passes. 2026-11-30.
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
          e0, e0t, e1, e2, e3 in turn on each dump). Everything that the layer does is inside:
          threads, staging blocks, pages, locks, unlocking, joining. Outside, as before:
          reading the dump, the CUDA context and the warm-up of a device process, and the
          release of the state after the timed part (state_release, reported beside it).
          call_seconds (new) is the wall clock around the library's call in the tool, the
          release included; the base tools do not report it.

Files     tables_spr0417.txt   step7_table.py on the timed passes and on the parts
          equal_spr0417.txt    results against the base (section 4)
          build_m2_hy7.txt, node_runs_log.txt, node_runs.sh, node_chain.sh, step7_equal.py
          transfers/           prep.cu, pages.cpp, lock.cu and their outputs (section 3)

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
             returns the host array and no block is taken; upload(), expect() and
             release_locks() empty; image_memory_t::attach gives the host array as the block
             that kernels write (as its managed path does), so the state's outputs are in
             place; fetch() is a host copy only for a result that lives in a device block of
             its own (the model that the phase leaves, the filter masks).
   options_t::state.transfer_parts (--transfer-parts) switches the parts of locked one by
   one, for section 9.

3. What locked does, and what it rests on
   Measured first on this node with one 4 GiB block (transfers/prep_spr0417.txt,
   pages_spr0417.txt, lock_spr0417.txt), GiB/s:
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
       unit before is on its way; a helper unlocks after the build, beside the host's work;
     the model that the phase leaves (std::vector, which is filled with zeros when it is
       sized): when the first round has kept the phase, helpers size the nine arrays and the
       two maps for the model of that moment (a round makes no model larger), which is their
       first touch; then as above, and the download makes them shorter without a write;
     the filter masks and keys: sized by helpers while the filter kernels run, then copied
       as pageable arrays (they are freed early in the engine, so they are not locked);
     the records of the singleton sub-step: grown by helpers side by side (and onto huge
       pages before the old elements move, which also helps staged), copied as pageable.
   - Locking on the calling thread, not beside it: a lock on a helper holds up every kernel
     launch (first build of the step: the state kernels of waipa 0.047 s became 0.158 s).
   - Overlap: the downloads run on a stream of their own behind an event of the context's
     stream; the state's results are issued before the filter kernels and arrive beside
     them.
   - The block of the state: after the targets, helpers create the pages of the whole block,
     so the host part of the build (the copy of the model into the state) writes pages that
     exist. Without a change of a byte (compare and swap), so it may run beside the host.

@@RESULTS@@
