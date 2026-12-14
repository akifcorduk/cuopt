# Presolve core, step 5: measurements, and blocks for long rows and columns

Date: 2026-12-14. Branch `gpu-presolve-core` on the fork, commits `c8f6c3e00` (rows in blocks)
and `3863f8e09` (columns in blocks), on upstream main `4ad8fb442`. Plan: ../../PLAN.md.
Earlier steps: ../step1 to ../step4. The summary of the whole proof of concept is
../../REPORT.md.

Setup of every figure here unless said otherwise: node 6u1g-0013 (NVIDIA B200, 32 CPUs), the
240 MIPLIB benchmark models as MIP, a release build, the test binary with `--rmm_mode=pool`,
the clock around the presolve call with the stream synchronised, five rules (singleton rows,
redundant rows, fixed columns, doubleton equations, duplicate columns). The host executor is
one thread.

## 1. What bit-equal results cost

The owner's condition: bit-equal results on host and device only if the device does not lose
much performance for it. The requirement has two parts.

**No fused multiply-add** (`CUOPT_PRESOLVE_CORE_BIT_EQUAL`, which adds `--fmad=false
-Xcompiler=-ffp-contract=off` to the core's source):

| | Device, s (two runs) | Host = device | Reduced models equal to the other build |
|---|---|---|---|
| Fused multiply-add allowed | 3.635, 3.623 | 240 of 240 | 238 of 240 |
| Not allowed (the default) | 3.669, 3.662 | 240 of 240 | |

About 1% of the device time. With it allowed the host and the device still agree on these
models, since both compilers fuse the same expressions, but that is not guaranteed.

**A fixed order for every floating-point sum.** This was the real cost, through the form it
forced: one thread per row (or column) that walks the entries in order. Every entry costs a
chain of memory reads of about 100 ns, and one thread does them one after the other, so a
kernel takes (longest row) times (latency), whatever the number of rows. square47 has about
450 entries per row: one detection pass took 46 ms for 27 million entries.

The fix keeps the order. Rows and columns are cut into blocks of 64 entries
(`options.row_block`). One thread works on one block. What a row adds up (activity bounds,
the part of removed columns, the constants of substitutions) is the sum of its block sums, in
block order, and the host run follows the same blocks. Minima, maxima and counts need no
order. The place of every entry a block writes comes from a scan over the blocks.

| The 240 models, sum of the calls, s | Step 4 | Rows in blocks | Rows and columns in blocks |
|---|---|---|---|
| Device executor | 3.66 | 1.49 | 1.07 |
| Host executor (one thread) | 19.4 | 20.6 | 20.8 |
| Device: load (with building the blocks) | 0.010 | 0.023 | 0.032 |
| Device: row detection | 0.787 | 0.068 | 0.068 |
| Device: commits | 0.114 | 0.116 | 0.102 |
| Device: acceptance (doubletons, duplicates) | 0.464 | 0.462 | 0.118 |
| Device: rebuilds | 1.391 | 0.579 | 0.510 |
| Device: output step | 0.892 | 0.238 | 0.238 |
| Reduced models equal to step 4 | 240 | 239 | 236 |

Two runs of each agree within 0.5%. The reductions are the same in all three (nonzeros
left, merges, substitutions, rebuilds, rounds); the models that differ have other bits in a
side or a cost, from sums that are now added block by block.

| Nonzeros of the model | Models | Device, ms | Host, ms | Host / device (step 4) |
|---|---|---|---|---|
| below 1e4 | 44 | 83 | 44 | 0.53 (0.50) |
| 1e4 to 1e5 | 70 | 211 | 379 | 1.80 (0.98) |
| 1e5 to 1e6 | 96 | 557 | 6,854 | 12.3 (3.65) |
| 1e6 to 1e7 | 28 | 207 | 12,287 | 59.5 (9.31) |
| above 1e7 (square41, square47) | 2 | 15 | 1,227 | 82.4 (4.62) |

- The device is faster on 184 of the 240, and on every model with 1e5 nonzeros or more.
- Single models, device run in step 4 and now: square47 171 ms and 9.3 ms; s100 361 and 13;
  nw04 197 and 10; rd-rplusc-21 219 and 8.8.
- A device call costs at least 0.73 ms (median 2.0 ms). Below 1e4 nonzeros the host is
  about twice as fast.
- Block sizes 16, 64 and 256 give the same detection time within a factor of 1.4; 64 is the
  default.

## 2. Checks at the final commit

| Check (the 240 models) | Rows in blocks (`c8f6c3e00`) | Rows and columns in blocks (`3863f8e09`) |
|---|---|---|
| Unit tests (16) | pass | pass |
| Host = device, as MIP | 240 | 240 |
| Known MIP points kept and restored | 749 of 749 | 749 of 749 |
| Host = device, as LP | 240 | 240 |
| LP objective equal with and without the presolve | 234 (0 different) | 234 (0 different) |
| Restored primal and dual LP solutions | 239 and 239 pass | 239 and 239 pass |

## 3. Where the time is now

- Rebuilds are the largest part: 0.51 s for 332 rebuilds, 1.5 ms each. The slowest model is
  rail02 with 57 ms, of which 47 ms are its 15 rebuilds.
- Two ways to cut it: merge a whole run of duplicate columns in one record (step 3's
  finding; step 2 needed 152 rebuilds where step 3 needs 332), and rebuild only the rows
  that have a rewritten entry instead of sorting all entries.
- The output step (0.24 s) and the commits (0.10 s) follow.
- The floor of 0.7 ms per device call is the sum of the many small kernel launches and
  host reads of counters of one call; it matters only below 1e4 nonzeros, where the host
  run is the choice anyway.

## 4. The nine largest MIPLIB models

As MIP, release build, read with cuOpt's parallel reader (`PRESOLVE_CORE_FAST_READER=1`),
commit `f2cf8be8e`.

| Model | Nonzeros | Nonzeros left | Rounds | Rebuilds | Device, s | Host, s |
|---|---|---|---|---|---|---|
| neos-4535459-waipa | 256,963,402 | 256,963,401 | 3 | 1 | 0.109 | 44.4 |
| hawaiiv10-130 | 183,263,061 | 181,582,955 | 17 | 7 | 0.317 | 149.6 |
| dlr2 | 78,091,589 | 16,236,240 | 66 | 30 | 1.595 | 415.0 |
| neos-4332810-sesia | 47,513,027 | 33,516,033 | 42 | 21 | 1.090 | 198.6 |
| neos-3230511-yuna | 58,613,680 | 58,613,680 | 1 | 0 | 0.013 | 6.6 |
| t11nonreg | 46,841,437 | 46,827,757 | 5 | 1 | 0.138 | 9.6 |
| neos-3740487-motru | 26,433,474 | 26,433,474 | 1 | 0 | 0.011 | 3.1 |
| a2864-99blp | 20,078,717 | 20,077,000 | 2 | 0 | 0.005 | 1.4 |
| usafa | 16,485,102 | 16,485,072 | 3 | 1 | 0.009 | 2.9 |
| all nine | 734,283,489 | 656,735,612 | | | 3.29 | 831 |

Host and device are equal on all nine. Reading the nine files takes 101 s.

## Files

- `sweep_mip_nine_largest_release_pool.txt`: the nine largest models.

- `sweep_mip_240_release_pool_{fma,nofma}_run{1,2}.txt`: with and without fused multiply-add.
- `sweep_mip_240_release_pool_block{0,16,64,256}.txt`: block sizes, row detection only.
- `sweep_mip_240_release_pool_allblocks_block{0,64}_{1,2}.txt`: rows in blocks.
- `sweep_mip_240_release_pool_colblocks_run{1,2}.txt`: rows and columns in blocks.
- `sweep_lp_240_check20s_dual_rowblocks_assert_build.txt`: the LP and dual check at
  `c8f6c3e00`.
- `sweep_lp_240_check20s_dual_colblocks_assert_build.txt`: the same at `3863f8e09`.
