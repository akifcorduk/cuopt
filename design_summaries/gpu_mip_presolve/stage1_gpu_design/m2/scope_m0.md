# M2 of the GPU plan (device state build): what was measured, and what the build environment offers

Written 2026-11-29 for the implementer of M2. Read-only work: nothing in the worktree was changed,
nothing was built, no GPU program was run. Every statement names the file (and line) it comes from,
or says that I computed it and from which stored file.

Short names of paths used below:

- `PLAN.md` = `/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/design_summaries/gpu_mip_presolve/stage1_gpu_design/PLAN.md`
- `M0_REPORT.md`, `final.json`, `m0/*.json` = files in the same directory
- `DESIGN.md`, `HISTORY.md`, `ASSUMPTIONS.md` = files in `/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/design_summaries/gpu_mip_presolve/`
- `G/` = `/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/`
- `cpp/` = `/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/cpp/`

Instance sets, as the plan names them (`PLAN.md` line 458): "the 240" are the 240 MIPLIB benchmark
instances (93, 21, 29, 67, 28 and 2 instances below 5e4, 5e4 to 1e5, 1e5 to 2e5, 2e5 to 1e6, 1e6 to
1e7 and from 1e7 input nonzeros); "the 31" and "the nine" are the testbed below and above 1e7
nonzeros, together "the 40".

Machines that appear below. A second of one machine is never divided by a second of another.

- **ipp2-0041**: the node of slot a that I asked today. 48 logical CPUs AMD EPYC 7413, one NVIDIA
  H200, 251 GB. The timing run "m0b" of today ran on it (`G/results/gpu_s1_m0b/builds.txt` lines 1 to 3;
  the container name `e2920f2e3635` there is the host name my query returned). Its reservation
  ends about 12:55 CET today, so M2 will most likely be timed on another machine.
- **viking-cr-194**: 28 CPUs of a shared Xeon Platinum 8480CL, one H200. Most M0 figures. It is
  gone since 04:53 CET today (`M0_REPORT.md` lines 45 to 47, 121).
- **ipp2-0047**: 48 CPUs EPYC 7413, one H200; lost on 2026-11-28 (`M0_REPORT.md` line 122).
- **The machine of the stored device state build runs** (2026-11-27): its host name is in no
  stored file. The files say: GPU "NVIDIA H200", 28 CPUs allowed, load 26 to 42, CUDA runtime
  12.9, CUB 3.6.0, transparent huge pages "always [madvise] never" (field `system` of
  `G/results/stage1/device/state_build_m1/*.review.json`). `m0/model.json` calls it "a shared
  viking node with one H200".
- **The Stage 0 machine**: one H200 NVL and 18 cores of a shared Xeon 6960P node
  (`G/results/stage0/STAGE0_REPORT.md` line 3).

The rule that binds every timing of M2: both sides of a time gate are measured on one machine in
alternating passes, and no stored second of the three M0 machines is the base of a later gate
(`PLAN.md` line 473, line 756). So every second below sizes the work; none of them can be reused
as one side of the M2 gate.

---

## 1. Seconds of the host state build and of the existing device state build

### 1.1 The host state build, by size class

**(a) Node ipp2-0041, 2026-11-29, engine `1913c9b88` (the project branch at the start of the run
m0b).** Release build, one process per instance, alternating passes with one process at a time,
load 3.4 to 7.7; the smallest seconds per instance over five passes (three on the nine)
(`PLAN.md` line 847). The figure is the part the engine reports as `seconds_state`
(`G/include/gprs/presolve.hpp` line 524). I computed the table from the columns `T_state` and
`T_total` of `G/results/gpu_s1_m0b/time_bench240_instances.csv`, `time_dev31_instances.csv` and
`time_large9_instances.csv` (script: `tools/m0b_state.py` beside this file). The sums agree with
the stored table (`G/results/gpu_s1_m0b/time_tables.txt` lines 126 and 596: 6.1422 s and 30.4422 s).

| Set, class (input nonzeros) | Instances | Whole presolve, s | State build, s | Share | State build ns per nonzero, median (smallest to largest) | State build of one instance, median |
|---|---|---|---|---|---|---|
| the 240, below 5e4 | 93 | 0.2933 | 0.0704 | 24.0% | 49.5 (27.0 to 89.4) | 0.49 ms |
| the 240, 5e4 to 1e5 | 21 | 0.2353 | 0.0645 | 27.4% | 38.3 (27.3 to 77.0) | 2.95 ms |
| the 240, 1e5 to 2e5 | 29 | 0.7989 | 0.1836 | 23.0% | 43.0 (27.7 to 65.3) | 6.09 ms |
| the 240, 2e5 to 1e6 | 67 | 5.0386 | 1.3615 | 27.0% | 41.2 (25.1 to 84.3) | 18.4 ms |
| the 240, 1e6 to 1e7 | 28 | 10.6511 | 3.1095 | 29.2% | 44.0 (26.8 to 63.8) | 79.5 ms |
| the 240, from 1e7 | 2 | 3.0878 | 1.3526 | 43.8% | 33.0 (32.9 to 33.1) | 676 ms |
| the 240, all | 240 | 20.1051 | 6.1422 | 30.6% | | |
| the 31, all | 31 | 5.0934 | 1.5584 | 30.6% | | |
| the 31, 1e6 to 1e7 | 10 | 4.1973 | 1.2949 | 30.8% | 42.5 (27.4 to 54.9) | 124 ms |
| the nine | 9 | 88.7465 | 30.4422 | 34.3% | 38.8 (33.0 to 82.0) | 1.92 s |

The nine one by one (same run, state build seconds): usafa 0.620, a2864-99blp 0.722,
neos-3740487-motru 1.587, square47 0.905, t11nonreg 1.918, neos-4332810-sesia 3.895, dlr2 4.779,
hawaiiv10-130 6.046, neos-4535459-waipa 9.970.

What this sizes: the state build is about 31% of the engine's seconds on the 240 and 34% on the
nine, at about 40 ns per input nonzero in every size class. It is the largest single part outside
the rules.

**(b) Node viking-cr-194, engine `aa757b81f`** (the engine that M0 measured): state build 7.25 s of
17.24 s on the 240, and 33.9 s of 82.1 s on the nine (`M0_REPORT.md` line 202).

**(c) Earlier stored runs on an EPYC 7413 node** (the plan's "node seconds", `PLAN.md` line 34):
31.4% of the seconds on the 240 (6.11 s, 40.4 ns per input nonzero) and 34.2% on the nine (30.2 of
88.3 s) (`PLAN.md` line 88; `final.json`, field `per_part`, first entry, `expected_gain`).

### 1.2 The existing device state build: what it builds and what it does not

The code is `G/device/` (its own CMake project; 961 lines in `src/state_build.cu`). It builds, on the
device, only the arrays that the constructor of `state_t` derives from the matrix: `csc.start`,
`csc.size`, `csc.index`, `csc.value`, `csc.twin`, `csr.twin`, `down_locks`, `up_locks`
(`G/device/include/gprs/device/state_build.hpp` lines 61 to 73), and returns them as `std::vector`s.
In the host constructor these are lines 275 to 310 of `G/src/state_build.cpp`. It does **not**
compute the singleton counts of rows (host: lines 315 to 318), the activities (host: lines 332 to
337), the per-row and per-column copies and the lists. It is not called by the engine.
M2's content is "the existing device build plus the singleton counts of rows and the fold kernels
in lane order" (`final.json`, field `milestones`, entry M2).

### 1.3 The existing device state build: stored seconds, warm

Machine: the machine of the stored device runs (see the list above; not named). Date 2026-11-27.
Set: 15 testbed instances from 71,477 to 256,963,402 nonzeros, all nine of the nine among them.
"Warm" here means a process that has built before: per variant one untimed build, then five timed
builds (three from 5e7 nonzeros); the table gives the build with the smallest total
(`G/device/bench/state_build_bench.cpp` lines 29 to 32). Transpose by the stable radix sort,
transfers from and to pageable memory. I made the table from
`G/results/stage1/device/state_build_m1/<instance>.review.json` (script `tools/sb_table.py`
beside this file; the project's own `G/device/bench/state_build_table.py` prints the same
figures). The directory holds no summary table of its own.

Columns: "constructor" is the whole host constructor of `state_t`; "fold" is the host fold of all
rows inside it; "host loop" is the host loop for exactly the arrays that the device builds. The
device path is split into upload, device work, and download; "of it sizing" is the part of the
download in which the host sizes the destination vectors (zero fill and first touch of new pages)
before the copy. The last column divides the host loop by the device total, both of this machine.

| Instance | Nonzeros | Constructor | Fold | Host loop | Upload | Device | Download | of it sizing | Device total | Host loop over device total |
|---|---|---|---|---|---|---|---|---|---|---|
| istanbul-no-cutoff | 71,477 | 0.0023 | 0.0003 | 0.0008 | 0.0001 | 0.0003 | 0.0005 | 0.0001 | 0.0013 | 0.64 |
| piperout-d27 | 224,457 | 0.0063 | 0.0012 | 0.0029 | 0.0002 | 0.0006 | 0.0011 | 0.0003 | 0.0027 | 1.08 |
| neos-4306827-ravan | 639,474 | 0.0382 | 0.0030 | 0.0093 | 0.0014 | 0.0009 | 0.0090 | 0.0074 | 0.0132 | 0.70 |
| bab6 | 1,283,181 | 0.0581 | 0.0062 | 0.0419 | 0.0017 | 0.0010 | 0.0120 | 0.0092 | 0.0169 | 2.49 |
| neos-5116085-kenana | 3,032,792 | 0.1553 | 0.0154 | 0.0688 | 0.0054 | 0.0013 | 0.0283 | 0.0224 | 0.0377 | 1.82 |
| neos-5052403-cygnet | 4,898,304 | 0.2338 | 0.0249 | 0.1782 | 0.0060 | 0.0013 | 0.0523 | 0.0439 | 0.0617 | 2.89 |
| usafa | 16,485,102 | 0.6257 | 0.0877 | 0.3395 | 0.0236 | 0.0033 | 0.1953 | 0.1674 | 0.2252 | 1.51 |
| a2864-99blp | 20,078,717 | 1.1706 | 0.1037 | 1.0819 | 0.0243 | 0.0035 | 0.2354 | 0.2039 | 0.2658 | 4.07 |
| neos-3740487-motru | 26,433,474 | 2.2824 | 0.2179 | 1.5274 | 0.0439 | 0.0052 | 0.3133 | 0.2696 | 0.3658 | 4.18 |
| square47 | 27,329,856 | 1.3799 | 0.1211 | 1.0863 | 0.0335 | 0.0055 | 0.3213 | 0.2760 | 0.3631 | 2.99 |
| t11nonreg | 46,841,437 | 3.0060 | 0.3165 | 2.1988 | 0.0576 | 0.0068 | 0.5939 | 0.5100 | 0.6618 | 3.32 |
| neos-4332810-sesia | 47,513,027 | 3.6512 | 0.2346 | 1.2208 | 0.1068 | 0.0111 | 0.7415 | 0.6378 | 0.8636 | 1.41 |
| dlr2 | 78,091,589 | 4.4447 | 0.3814 | 1.9364 | 0.1131 | 0.0155 | 1.2503 | 1.0834 | 1.3853 | 1.40 |
| hawaiiv10-130 | 183,263,061 | 7.3811 | 0.8399 | 5.2123 | 0.2258 | 0.0243 | 2.1759 | 1.8918 | 2.4326 | 2.14 |
| neos-4535459-waipa | 256,963,402 | 9.6216 | 1.3279 | 6.6395 | 0.3119 | 0.0483 | 3.1026 | 2.6989 | 3.4915 | 1.90 |

Sums over the 15 instances (computed by me from the same files):

| Series | Host constructor | of it fold of all rows | Host loop for the device's arrays | Device path | Upload | Device work | Download | of it sizing | Allocation and free |
|---|---|---|---|---|---|---|---|---|---|
| normal pages (`.review`) | 34.06 s | 3.68 s | 21.55 s | 10.19 s | 0.96 | 0.13 | 9.03 | 7.82 | 0.07 |
| huge pages behind malloc (`.review.hugetlb`, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, same binary) | 24.24 s | 3.53 s | 16.71 s | 5.12 s | 0.94 | 0.13 | 4.01 | 2.81 | 0.04 |
| normal pages at lower load, 12 to 19 (`.review.quiet`) | 33.88 s | 3.73 s | 21.38 s | 10.34 s | 0.97 | 0.13 | 9.16 | 7.91 | 0.09 |

What follows from these stored runs (the same reading is in `HISTORY.md` Entry 32, lines 1921 to
1955):

- The device work itself is negligible: 0.13 s of 10.19 s; 48 ms for the 2.57e8 nonzeros of waipa,
  0.13 to 0.27 ns per nonzero from 5e6 nonzeros.
- Three quarters of the device path (7.82 of 10.19 s) is the host creating the result vectors.
  On waipa the sizing of 7.2 GB took 2.70 s, which is 0.37 s per GB; the copy that follows took
  0.40 s, which is 18 GB/s. The upload ran at 9.9 GB/s (3.09 GB in 0.31 s).
- Huge pages behind malloc lower the host constructor from 34 s to 24 s without any GPU, and the
  sizing from 7.82 s to 2.81 s (waipa: 0.13 s per GB).
- Pinned staging did not pay in that design: with the transfer through one pinned buffer the
  total was higher on every instance from 3e6 nonzeros (waipa 4.084 s pinned against 3.4915 s
  pageable), and the pinned buffer costs 0.29 to 0.89 s per GB once (median 0.32, 60 files). That
  design copies from the pinned buffer into the vectors afterwards
  (`G/device/include/gprs/device/state_build.hpp` lines 38 to 45).
- Downloading into memory that was allocated and never touched is slower than into sized
  vectors: waipa 4.146 s against 3.492 s with normal pages, 2.101 s against 1.712 s with huge
  pages (5 instances, files `.review.untouched.json` and `.review.untouched.hugetlb.json`).
  So leaving out the zero fill does not remove the cost by itself: the page faults move into the
  copy. This bears directly on "state_t takes arrays that are moved in (no zero fill, huge pages
  on request)".
- A run in twenty or so stalls for 30 ms to 0.7 s in `cudaMalloc` or `cudaFree`, which the best run
  does not show (`G/device/bench/state_build_table.py` lines 11 to 13).
- The device does not replace the per-row and per-column arrays and the copies of the model:
  35% (sesia) to 6% of the constructor (`HISTORY.md` lines 1942 to 1945). By arithmetic on the
  measured parts the constructor "would go from 34 s to 22.8 s with the device arrays, and to
  12.7 s with huge pages as well. No integrated run exists." That is an estimate, not a
  measurement.

The time model of M0 fitted the same stored files: allocation 0.34 ms + 0.024 ns per nonzero;
device work 0.40 ms + 0.157 ns per nonzero + 0.089 ns per row or column; upload 9.8 GB/s
(`m0/model.json`, field `figures`, "Device state build without the download").

### 1.4 Where the crossover was

Only the stored runs of 2026-11-27 give a crossover, on the unnamed machine, and only for the
arrays that the existing device code builds (host loop for those arrays against the device path).

- **First build of a process** (files `*.review.cold.jsonl`, 24 instances, medians over 1 to 3
  processes). The CUDA context and the builder exist before the timed build; the context seconds
  are reported apart and are not in the figure (`G/device/bench/state_build_bench.cpp` lines 33
  to 37; `G/device/src/state_build.cu` lines 670 to 676). Host loop over device first build:
  0.37 (istanbul-no-cutoff, 71,477 nonzeros), 0.64 (piperout-d27, 224,457), 0.76
  (neos-4306827-ravan, 639,474), 0.73 (rd-rplusc-21, 852,384), then 1.88 (bab6, 1,283,181) and
  1.08 to 3.94 for the twenty instances above. With huge pages the same four small instances give
  0.47, 0.86, 0.78, 0.83 and bab6 1.97; at low load 0.31, 0.63, 0.70, 0.82 and bab6 2.00 (output
  of `G/device/bench/state_build_cold_table.py` on the stored files).
- **Warm** (table of 1.3): 0.64, 1.08 and 0.70 for the three instances below 1e6 nonzeros, 2.49
  for bab6.

So the device lost up to 852,384 nonzeros and won from 1,283,181 nonzeros, in every stored
series. No instance between those two sizes was measured, and only three or four instances lie
below 1e6. The warm crossover by size class, which the M2 gate asks for, is therefore not known.
The plan gives M2 a threshold of its own, "1.3e6 nonzeros until the warm crossover is measured"
(`final.json`, `per_part`, first entry, `runs_on`). This is not the plan's `device_min_nnz` of
100,000, which belongs to the finished engine in which the state stays on the device
(`PLAN.md` lines 110, 674 to 678).

### 1.5 What M0 measured on a device that sizes the two kernels M2 adds

All on node viking-cr-194, one H200, 50 instances (the 31, the nine, ten of the 240), five passes,
smallest seconds, load 10 to 100 (`m0/device_kernels.json`, fields `figures` and `tables`;
`M0_REPORT.md` lines 172 to 179).

- **Fold of all rows in the host's lane order** (the kernel M2 needs for the first activities):
  medians 17.0, 25.2, 120.5 and 1,131 microseconds in the classes below 2e5, 2e5 to 1e6, 1e6 to 1e7
  and the nine (0.139, 0.043, 0.057, 0.024 ns per nonzero). The engine's fold on the host of the
  same machine in the same runs: 4.3 to 7.6 ns per nonzero. The fitted line (13.7 microseconds +
  0.0127 ns per nonzero) understates the summed seconds by 2.6 times (measurement audit), so use
  the medians.
- Bits: 0 of 38,731,171 rows differ from the engine's activities per pass and variant. What was
  compared is "hi, lo, largest term, count capped at 2, rank of the single infinite entry"
  (`m0/device_kernels.json`, `summary`). See open point 7.9: today's state holds other count
  arrays.
- **Kernel variants**, as the review rules of cuOpt PR 2372 ask (every variant timed before a
  choice): counts by one integer atomic only when nonzero 13.2 microseconds + 0.0102 ns per
  nonzero, against counts through the reduction tree 13.7 + 0.0127; one thread per row up to 64
  entries 29.7 + 0.0132. Lane groups are faster than one thread per row in every length class.
  In rows of 65 to 8,192 entries the atomic-count form is 10.5 + 0.0105 against 12.8 + 0.0160
  (`m0/device_kernels.json`, `tables` B and C, answer 7).
- **Rows above 8,192 entries**: one block of 256 threads per row costs 1.3 to 2.5 ns per entry:
  9.48 ms for the row of 3,732,481 entries of sesia, 93% of that instance's fold. In chunks of
  8,192 it takes 54 microseconds, but the chunk order changes the stored words of 81 of 2,589 long
  rows of the 240 at the state build (`M0_REPORT.md` line 179). The chunk form is a
  result-changing switch that comes with M3 (`PLAN.md` lines 562 to 566). M2 is gated on bit-equal
  arrays under today's engine, so M2 has to fold long rows in today's order.
- **The radix sort as the state build calls it** (column keys): 34.0 microseconds + 0.0246 ns per
  nonzero; the same output in three runs and equal to the column store on 2.2e9 positions per
  pass (CUB 2.8.2).
- **Partition by length class** (the scheduling lists): 29 microseconds + 0.0108 ns per line.
- The **singleton counts of rows** were measured on a device nowhere that I read.

---

## 2. What was measured about memory

### 2.1 Pinned against pageable transfers (M0)

Node viking-cr-194, one H200, 48 instances, five repetitions each: a copy of the whole device
state of the M0 step tool between device and host memory **that already exists**
(`m0/device_steps.json`, `tables` I; `M0_REPORT.md` line 171).

| Class (nonzeros) | Instances | State size, MiB | Down, pageable, ms | Up, pageable, ms | Down, pinned, ms | Up, pinned, ms | GB/s down pageable | GB/s down pinned |
|---|---|---|---|---|---|---|---|---|
| 5e4 to 1e5 | 5 | 5.5 | 1.008 | 1.058 | 0.470 | 0.483 | 5.7 | 12.2 |
| 1e5 to 2e5 | 4 | 10.9 | 1.520 | 1.735 | 0.594 | 0.589 | 7.5 | 19.1 |
| 2e5 to 1e6 | 6 | 38.2 | 3.737 | 4.777 | 1.125 | 1.092 | 11.0 | 35.6 |
| 1e6 to 1e7 | 28 | 113.7 | 8.809 | 12.896 | 2.576 | 2.521 | 13.8 | 46.1 |
| from 1e7 | 5 | 5,827.7 | 353.9 | 621.1 | 111.0 | 110.0 | 17.0 | 55.0 |

The model task fitted these blocks: down 0.63 ms + bytes at 15.0 GB/s and up 0.44 ms + bytes at
9.6 GB/s for pageable memory; 0.37 ms + 54 to 56 GB/s for pinned memory (`m0/model.json`,
`figures`, "Copies and host memory").

### 2.2 First touch (M0)

Same series, with the host memory **created inside the timed interval**. Creating pageable
memory (malloc and first touch) adds 0.42, 0.39 and 0.45 s per GB in the classes 2e5 to 1e6, 1e6 to
1e7 and from 1e7 (2.2 to 2.6 GB/s); 0.144 s per GB from 1e5 to 2e5; it does not show from 5e4 to 1e5.
Creating pinned memory (`cudaHostAlloc`) adds 0.26 to 0.32 s per GB. For the states of 5.8 to
7.2 GB of three of the nine: 3.09 to 3.76 s down into new pageable memory against 0.35 to 0.45 s
into existing memory; 1.85 to 2.28 s into new pinned memory against 0.11 to 0.14 s
(`m0/device_steps.json`, `figures` and `tables` I). The "with creation" figure is the smallest of
five repetitions, and on some instances malloc returned memory that was already touched; the
per-GB figure uses only the instances where the creation shows (1, 4, 24 and 5 per class)
(`m0/device_steps.json`, `unsure`).

The stored state build runs agree in size on another machine: 0.37 s per GB for sizing vectors,
0.32 s per GB (median) for the pinned buffer (section 1.3).

In the M0 time model, from 1e6 nonzeros, copies and the first touch of host memory are 67% (the
240, 1e6 to 1e7) to 79% (the nine) of the modelled seconds of the hybrid engine with the result in
host memory. That is a model (`M0_REPORT.md` line 227; `PLAN.md` line 692).

### 2.3 Huge pages

M0 measured nothing with huge pages (the word occurs once in the M0 files, as an unknown, in
`m0/model.json`, `unsure`: "A pool, pinned memory or huge pages would lower it"). The only huge
page figures are those of the stored state build runs of 2026-11-27 in section 1.3: the glibc
tunable `glibc.malloc.hugetlb=1`, for the whole process, on a machine whose transparent huge page
setting was "always [madvise] never". The plan quotes them: "with huge pages the host constructor
goes from 34 to 24 s on 15 instances" (`PLAN.md` line 135).

### 2.4 Managed memory

M0 measured nothing with managed memory (no M0 file contains the word). The one measured figure
in the project is of Stage 0, on the Stage 0 machine: 64 MiB touched by the host after a kernel
cost 14.4 ms as managed memory and 4.0 ms as a pinned copy plus host loop
(`G/results/stage0/STAGE0_REPORT.md` line 280; `DESIGN.md` lines 450 to 452).

### 2.5 The device context

M0 did not measure it. The plan's figure "0.68 s once per process" is read from the stored state
build runs and "is in no M0 figure" (`PLAN.md` line 488). In those stored files (field
`once.cuda_context_seconds`, the time from the first CUDA call to a usable stream,
`G/device/src/state_build.cu` lines 670 to 676) I find: smallest 0.134 s, median 0.638 s, largest
1.375 s over 104 timing files; median 0.458 s over 840 lines of the first-build series (unnamed
machine, load up to 42). Creating the cuSPARSE handle took 3 to 18 ms in those files; the header
says that the first build of a process pays about 20 ms for the handle and the kernels of the
library (`G/device/include/gprs/device/state_build.hpp` line 27). Only the cuSPARSE transpose
needs it.

The self-test of the arithmetic that M1 puts at device context creation (`PLAN.md` line 519) costs
181 microseconds per device call on ipp2-0047 and 228 on viking-cr-194 (three allocations, three
copies, one launch); 95 and 133 ns per host call (`m0/bits.json`, `figures`).

A fresh device allocation cost about 245 microseconds more per primitive in Stage 0
(`G/results/stage0/STAGE0_REPORT.md` line 277).

### 2.6 Bytes per row, column and slot

- The device image of the M0 step tool has exactly 40 bytes per slot, 119 per row and 89 per
  column (model task, recomputed from 49 hand-over blocks, viking-cr-194; `m0/model.json`,
  `figures`; `PLAN.md` line 609). That image is the plan's layout of the state without history,
  not today's `state_t`.
- With the three arrays of the row account (`row_left` and `row_err`, one double each, and
  `row_flags`, one byte) it is 136 per row (`PLAN.md` lines 604, 609). M2 "reserves them in the
  layout".
- The plan's own figures: about 40 bytes per nonzero, 100 per row and 90 per column persistent,
  and sort scratch up to 32 bytes per nonzero for a full rebuild (`PLAN.md` line 132).
- Today's `state_t`, counted by me from `G/include/gprs/state.hpp` (lines 62 to 69, 86 to 92,
  107, 113, 266 to 300; the work lists are not counted): 20 bytes per slot in each of the two
  stores, so 40 per input nonzero at construction, where capacity equals size
  (`G/src/state_build.cpp` lines 269 to 270, 285 to 286); 131 bytes per row; 88 bytes per column.
  The rows differ from the M0 image because today's activities hold, per side, `hi`, `lo`,
  `inf_count` (int32), `inf_slot` (int64), `max_term` and `updates` (uint32). M2 has to take its
  own count.
- The existing device build (stored runs): upload 12 bytes per nonzero plus the row and column
  arrays (waipa 3.09 GB), download 28 bytes per nonzero plus the column arrays (waipa 7.21 GB),
  device peak 16.53 GB for waipa, which is 64 bytes per nonzero with the temporary storage of the
  sort.
- The reserve of the column store that the plan now asks for (at least 2.051 times the input
  nonzeros, so about 61 bytes per nonzero for the two stores) is a figure "recomputed with this
  text ..., not measured" and is first measured in M5 and M6 (`PLAN.md` lines 630, 665).

---

## 3. The bit test of the shared headers under nvcc

Source: `m0/bits.json`; `M0_REPORT.md` lines 143 to 152. Machines: ipp2-0047 and viking-cr-194, one
H200 each, nvcc 12.9.86, g++ 14.4.0, glibc 2.39, CCCL 2.8.2. No instance set: generated inputs,
32 cases, 358,007,989 inputs per run (special values plus 10,485,760 random inputs per case).

### 3.1 What gives equal bits, and with which flags

- With `--fmad=false` for nvcc and `-ffp-contract=off` for the host compiler (for a CUDA source
  written as `-Xcompiler=-ffp-contract=off`), 0 of 358,007,989 inputs differ between host and
  device in each of five builds on each node (engine build, `-G` build, code for sm_70, cuOpt's
  option list plus the two options, a second seed): 0 of 3,580,079,890 in all. The host options of
  the engine are `-O2 -ffp-contract=off -mfma`.
- With nvcc's default contraction the test fails, as it must: 11,646,216 inputs differ, in
  `implied_tolerance`, `candidate_slack`, `integral_term`, `integral_side` and three copies of
  state arithmetic. `two_sum`, `two_prod`, `dd_add_product`, `dd_sub_product`, `dd_add`,
  `dd_residual` and the fold do not differ even then, because their products are used twice and
  nvcc 12.9 and g++ 14 do not fuse them; that is today's behaviour of these compilers, not a
  guarantee (`m0/bits.json`, `unsure`).
- The 21 functions that carry the host-and-device macro `GPRS_HD` in the test: in `numerics.hpp`
  `two_sum`, `two_prod`, `dd_value`, `dd_add_product`, `dd_sub_product`, `dd_add`, `dd_residual`,
  `is_infinite_term`, `min_activity_bound`, `max_activity_bound`, `activity_error`,
  `round_lower_integer`, `round_upper_integer`, `activity_lanes`; in `implied.hpp`
  `bound_rounding`, `implied_tolerance`, `side_readable`, `candidate_slack`; in `integral.hpp`
  `integral_term`, `integral_side`, `drift_within` (`m0/bits.json`, `tables` T7).
- The lane fold, as a device function with one thread per row and as a thread group with one
  lane per thread, equals the engine's stored activities on 3,040 generated rows (0 to 100,000
  entries, 0 to 100,000 infinite terms). A fold with a wrong merge order is caught on 1,851 rows.
  The fold is invariant under a rotation of the lanes. The one-lane-per-thread form is bit-equal
  also for rows with more than 65,535 infinite terms with int32 counts (`m0/bits.json`,
  `consequences`).
- Atomics that exist under nvcc 12.9.86: none for 8-bit integers; for 16 bits only `atomicCAS` on
  `unsigned short`; all nine for `int` and `unsigned int`; `atomicMin` for both 64-bit types.
- `thrust::reduce` and `cub::DeviceReduce::Sum` of doubles are repeatable but never give the host
  loop's bits for a whole array (0 of 5 sizes).
- Not the host's bits by nature: the bits of a NaN (about 1.01 million inputs per run; they also
  differ between debug and optimised device code); and `std::fmax` / `std::fmin` of two zeros of
  opposite sign (the device gives +0 for the maximum and -0 for the minimum, x86-64 glibc gives
  its second argument: 5,211,049 of 10,531,689 inputs).
- Link order: a second object that includes the engine's header without `-ffp-contract=off`
  changes the engine's bits by link order (g++ 14.4 and Apple clang).

**The macro is not at the head of the project branch.** `G/include/gprs/numerics.hpp` at
`d2e49ffc3` holds no `GPRS_HD` (I counted 0 occurrences); the functions are plain `inline`. The
macro, the bit test (`G/device/test/value_bits_test.cpp`, `bits_device.cu`, `bits_cases.hpp`) and
the self-test header are on the fork branch `origin/m0/bits` (`4f51bfbec`). The measured fold and
scan kernels are in `G/device/bench/m0_kernels.cu` on `origin/m0/device-kernels` (`d8ff363de`), the
device image and steps in `G/device/steps/` on `origin/m0/device-steps` (`b6907c1ac`). A scratch
patch of M0 that a later milestone uses is rebased on the base engine first (`PLAN.md` line 535).
The plan gives the macro and the self-test call to M1 (`PLAN.md` lines 536 to 537), and M2 runs
beside M1; see open point 7.8.

### 3.2 What AM-44 and AM-45 made of it

- AM-44 (`PLAN.md` lines 512 to 521): both options go on **every** C++ and CUDA source that
  includes an engine header, the cuOpt adapter included, in the standalone project and in cuOpt's
  build; the build files hold the list of the device sources. The engine has three explicit
  fused multiply-adds: `numerics.hpp:60`, `implied.hpp:176`, `rules_parallel_rows.cpp:451`; the
  third is in no case of the M0 bit test. The self-test names the groups in which contraction
  shows (the alias offset, `integral_term`, `implied_tolerance`, the plain forms `a*b+c`); it runs
  at the first host call and at device context creation and fails hard. The existing device
  target already carries both options (`G/device/CMakeLists.txt` line 67).
- AM-45 (`PLAN.md` lines 523 to 527): the bits of a NaN are outside the identity of host and
  device. No double stored in the state, in a record or in the result, and no double that enters
  a hash, may be a NaN; assertion builds test the state arrays; a comparison of arrays fails on a
  NaN. No shared value function calls `fmax` or `fmin` on two zeros whose signs can differ; where
  both can be zero the function states the result for the pair by a written comparison.

### 3.3 What a device kernel may and may not use from the host headers

May use, with both options set: the 21 functions listed above, once they carry the macro. For
the state build that is what the fold needs: `two_prod` (with its `std::fma`), the compensated
sums, `is_infinite_term`, `min_activity_bound`, `max_activity_bound`, `activity_lanes`, and the
lane constants `max_light_row = 64` and `max_activity_lanes = 256`
(`G/include/gprs/numerics.hpp` lines 159 to 164). Integer atomics on 32-bit and 64-bit words.
The stable radix sort of CUB on integer keys.

May not use: the five functions that take the state (`rest_finite`, `candidate_of_finite_rest`,
`candidate`, `row_rest` of `implied.hpp`, `integral_for` of `integral.hpp`) until M1 has split them;
`state_t::fold_row_activity` itself, which is a member that walks the state
(`G/src/state_build.cpp` lines 343 to 350), so the device needs its own kernel in the same lane
order; `std::fmax` or `std::fmin` where both arguments can be zeros of different sign; any value
that can be a NaN in a stored array; a library reduction of doubles (`thrust::reduce`,
`cub::DeviceReduce`, segmented reductions) for a sum whose bits matter; an 8-bit atomic or a
16-bit add, or, min; a floating-point atomic (`PLAN.md` line 67); cuSPARSE SpMV for an activity
(its sums are not the compensated lane sums, `PLAN.md` line 427).

What the comparisons did not cover: a second GPU type, a second compiler set, anything inside
cuOpt's build, the device time with and without `--fmad=false` (`m0/bits.json`, `not_done`).

---

## 4. The environment

### 4.1 The node (asked 2026-11-29, 12:12 to 12:27 CET, read-only, slot a, node ipp2-0041)

| Item | Answer |
|---|---|
| Container host name | `e2920f2e3635` |
| nvcc | `/opt/conda/envs/cuopt_dev/bin/nvcc`, CUDA compilation tools release 12.9, V12.9.86 |
| CUDA packages (conda) | cuda-version 12.9; cuda-nvcc 12.9.86; cuda-cudart, -dev and -static 12.9.79; libcusparse and -dev 12.5.10.65; libcublas 12.9.2.10; libcudss 0.7.1.4 |
| Host compiler | g++ (conda-forge gcc 14.4.0-7) 14.4.0; libgomp 16.2.0 |
| CMake, Ninja | cmake 4.4.4; ninja 1.13.2 |
| C library, kernel | glibc 2.39 (Ubuntu 2.39-0ubuntu8.9); Linux 6.17.0-35-generic; page size 4,096 |
| GPU | one NVIDIA H200, 143,771 MiB, driver 615.71.10, compute mode Default, persistence on, 0 MiB used at the query; `CUDA_VISIBLE_DEVICES` is set to one GPU UUID. nvidia-smi reports "Product Architecture: Hopper" and "Addressing Mode: HMM" |
| CPU, memory | AMD EPYC 7413, 1 socket, 48 logical CPUs, 1 NUMA node, x86_64; MemTotal 263,772,088 kB |
| Transparent huge pages | `enabled`: always [madvise] never. `defrag`: always defer defer+madvise [madvise] never. `shmem_enabled`: always within_size advise [never] deny force. `hpage_pmd_size` 2,097,152 |
| Reserved huge pages | HugePages_Total 0, HugePages_Free 0, Hugepagesize 2,048 kB, Hugetlb 0 kB; `vm.nr_hugepages` 0; `vm.nr_overcommit_hugepages` 0; AnonHugePages 0 kB at the query |
| Locked memory | `ulimit -l` unlimited |
| RMM | in the container: librmm and rmm 26.12.00a26 (rapidsai-nightly), `RMM_VERSION` 26.12.0, `librmm.so`, CMake package in `lib/cmake/rmm` |
| Other RAPIDS packages | libcudf and cudf 26.12.00a428; libraft, libraft-headers, pylibraft 26.12.00a32; rapids-logger 0.3.0; cupy 14.2.0; tbb 2023.1.0; libnuma present |
| CCCL | two copies: 2.8.2 with the CUDA toolkit (`targets/x86_64-linux/lib/cmake/cccl`, `CUB_VERSION 200802`) and 3.6.0 with RAPIDS (`lib/rapids/cmake/cccl`, headers in `include/rapids`, `CUB_VERSION 300600`) |
| Node scratch | `/home/scratch.acoerduek_sw`: 200 GB, 187 GB used, 14 GB free (94%) |

What the huge page settings mean for "huge pages on request": no reserved huge pages exist, so
explicit huge pages (`MAP_HUGETLB`) cannot be had in the container as it is. Transparent huge
pages are given on request only (`madvise`), which is what `glibc.malloc.hugetlb=1` uses and what
`madvise(MADV_HUGEPAGE)` on a region of the engine's own would use. With `defrag` at `madvise`
such a request may wait for the kernel to compact memory. The stored runs of section 1.3 were
made under the same `enabled` setting.

RMM's CMake package pulls more than RMM: `rmm-dependencies.cmake` sets `CCCL_ROOT` to the RAPIDS
copy and calls `find_package(CCCL 3.6.0)` and `find_dependency(rapids_logger)`; the target links
`CCCL::CCCL; dl; nvtx3::nvtx3-cpp; rapids_logger::rapids_logger; CUDA::cudart_static` and defines
`CUB_DISABLE_NAMESPACE_MAGIC`, `CUB_IGNORE_NAMESPACE_MAGIC_ERROR` and `THRUST_DISABLE_ABI_NAMESPACE`
on `CCCL::CCCL` (`/opt/conda/envs/cuopt_dev/lib/cmake/rmm/rmm-dependencies.cmake` lines 8 to 34,
`rmm-targets.cmake` line 63).

RMM's memory resource headers in the container (`include/rmm/mr`): `cuda_memory_resource`,
`cuda_async_memory_resource`, `cuda_async_managed_memory_resource`, `managed_memory_resource`
(`cudaMallocManaged`), `pinned_host_memory_resource` (`cudaHostAlloc`), `system_memory_resource`,
`sam_headroom_memory_resource`, `pool_memory_resource`, `arena_memory_resource`,
`binning_memory_resource`, `fixed_size_memory_resource`, and the adaptors `prefetch`, `limiting`,
`logging`, `statistics`, `tracking`, `aligned`, `thread_safe`, `failure_callback`, `callback`.

The CUDA 12.9 headers hold the device attributes a memory path could be chosen by:
`cudaDevAttrDirectManagedMemAccessFromHost = 101`, `cudaDevAttrConcurrentManagedAccess = 89`,
`cudaDevAttrPageableMemoryAccess = 88`, `cudaDevAttrHostRegisterSupported = 99`
(`targets/x86_64-linux/include/driver_types.h` lines 2008 to 2021).
`thrust::universal_host_pinned_vector` exists in both CCCL copies (`thrust/universal_vector.h`).

**Stored logs of earlier device builds** on the node scratch,
`/home/scratch.acoerduek_sw/gpu_presolve_deps/results/stage1c/dependents/<tag>/`. The tags present
are `s1c_m0` (2026-11-27 21:22), `s1c_m1` (11-28 11:09), `s1c_m1sw` (11-28 15:37) and `s1c_m2c`
(11-29 01:22); there is no `s1c_s0` and no `s1c_sw` directory. The script that writes them is
`G/cuopt_runs/build_against_engine.sh` (lines 47 to 50): it configures `G/device` against the
release library of the tag, builds with 16 jobs and runs ctest.

- `device_configure.log` (the same text in `s1c_m0` and `s1c_m2c` but for the seconds): CXX
  compiler GNU 14.4.0; CUDA compiler NVIDIA 12.9.86 with host compiler GNU 14.4.0; CUDAToolkit
  12.9.86; CCCL 2.8.2.0 (Thrust, CUB, libcudacxx) from the toolkit; configuring took 7.4 to 7.6 s.
- `device_build.log`: six steps (`state_build_test.cpp`, `state_build_bench.cpp`,
  `state_build.cu`, the static library `libgprs_device.a`, two executables); no warning line.
- `device_tests.log`: one test, `state_build_test`, passed: 13.94 s (`s1c_m2c`), 14.19 s
  (`s1c_m0`), 13.35 s (`s1c_m1`), 13.28 s (`s1c_m1sw`).
- In the build directory of the scratch there are older configure logs of the same project with
  the other CCCL: `gprs_device.configure.log` found CCCL 3.6.0 in `lib/rapids/cmake`, and
  `gprs_device_toolkit_cccl.configure.log` found 2.8.2 in the toolkit. The stored runs of section
  1.3 report CUB 3.6.0; the M0 work reports CCCL 2.8.2. So the existing device code has been
  built and run with both.

### 4.2 What cuOpt's own code uses for device, pinned and managed memory

Found by grep under `cpp/` (I read the matching lines, not the files).

- **Device memory.** cuOpt allocates through RMM's current device resource: `rmm::device_uvector`
  (2,321 matching lines under `cpp/src` and `cpp/include`) and `rmm::device_scalar` (225). The
  resource is set by the program, not by the library: `cuopt_cli.cpp` makes one
  `rmm::mr::cuda_async_memory_resource` per GPU and calls `rmm::mr::set_per_device_resource`
  (`cpp/cuopt_cli.cpp` lines 565 to 585); the gRPC worker makes an
  `rmm::mr::pool_memory_resource` over `rmm::mr::cuda_memory_resource` and calls
  `rmm::mr::set_current_device_resource` (`cpp/src/grpc/server/grpc_worker.cpp` lines 148 to 154);
  the tests choose among `cuda_memory_resource`, `cuda_async_memory_resource`,
  `managed_memory_resource`, a pool and a `binning_memory_resource`
  (`cpp/tests/utilities/base_fixture.hpp` lines 29 to 47). The memory limit is read through
  `rmm::mr::limiting_resource_adaptor` when one is set (`cpp/src/utilities/cuda_helpers.cuh` lines
  246 to 256). Early GPU heuristics hold about 120 bytes per nonzero during presolve
  (`DESIGN.md` line 827).
- **Pinned memory.** `thrust::universal_host_pinned_vector` in PDLP (43 matching lines, for
  example `cpp/src/pdlp/pdlp.cu` line 1956 and
  `cpp/src/pdlp/termination_strategy/termination_strategy.hpp` lines 127 to 146), and a small
  helper that allocates one object with `cudaMallocHost` and frees it with `cudaFreeHost`
  (`cpp/src/utilities/unique_pinned_ptr.hpp` lines 19 to 33). cuOpt has no pinned pool and no
  pinned staging buffer that I found.
- **Managed memory.** None in `cpp/src` and `cpp/include` (0 matches for `cudaMallocManaged` and
  `managed_memory_resource`); only the test fixture named above. "cuOpt has no Grace Hopper path
  today" (`HISTORY.md` line 205).
- **Huge pages.** The experimental fast MPS reader maps anonymous regions with `mmap` and asks
  for transparent huge pages with `madvise(..., MADV_HUGEPAGE)`
  (`cpp/src/io/experimental_mps_fast/fast_parser.cpp` lines 190, 1633, 1642;
  `cpp/src/io/experimental_mps_fast/mmap_region.hpp` lines 72 to 132). This is the one pattern in
  cuOpt for "huge pages on request" without a tunable for the whole process.
- **How cuOpt builds the engine today.** It globs `gpu_presolve/src/*.cpp` only
  (`cpp/src/presolve/CMakeLists.txt` line 8) and appends `-ffp-contract=off` per engine source
  (`cpp/CMakeLists.txt` lines 635 to 641). No device source of the engine is compiled there, and
  cuOpt's CUDA flags hold no `--fmad=false` (`m0/bits.json`, answer 6). cuOpt compiles as C++20
  with `-march=x86-64-v3 -fno-math-errno -fno-trapping-math` and finds `CCCL`, `RMM` and `RAFT`
  (`cpp/CMakeLists.txt` lines 32 to 35, 278 to 280, 614 to 618).

### 4.3 What a standalone gprs build can link without cuOpt

The owner's rule: the project is "a directory with its own CMake project in a cuOpt worktree; no
cuOpt target or header is used" (`DESIGN.md` line 301, lines 833 to 834).

Available without cuOpt, and already used by `G/device/CMakeLists.txt` (lines 51 to 68): the CUDA
runtime (`CUDA::cudart`), cuSPARSE (`CUDA::cusparse`) and CCCL (`CCCL::CCCL`, by default the
toolkit's 2.8.2). Everything a memory resource of its own needs is in the CUDA runtime:
`cudaMalloc`, `cudaHostAlloc`, `cudaMallocManaged`, `cudaMemAdvise`, `cudaMemPrefetchAsync`,
`cudaHostRegister`, `cudaDeviceGetAttribute`. `mmap` and `madvise` come from the C library. The
existing device code allocates with plain `cudaMalloc` (`G/device/src/state_build.cu` line 108) and
pins with `cudaHostAlloc` (lines 739 and 745).

Available without cuOpt, but a choice (open point 7.1): RMM. It is a separate library in the
container, and `find_package(rmm)` works without cuOpt. Linking it switches the device code to
CCCL 3.6.0 and adds rapids_logger and nvtx3 (section 4.1).

Only inside cuOpt's build: the caller's `raft::handle_t` and its stream; the device resource that
the caller set (asynchronous, pooled or limited); `rmm::device_uvector` arrays handed in or out;
cuOpt's CUDA flags, C++20 and warnings as errors; the byte budget next to cuOpt's heuristics. The
plan puts "the context and pools owned by the caller" and device arrays in and out into M12
(`final.json`, `milestones`, entry M12), and the bit test inside cuOpt's build into M6 and M12
(`PLAN.md` line 520).

---

## 5. Grace Hopper

### 5.1 What the owner and the plan say

- The owner, first message: "When doing host and device hybrid work, consider Grace Hopper
  low-latency unified memory workloads." (`HISTORY.md` lines 97 to 98).
- The owner, 2026-11-27: "GH is available but let's leave the benchmarking and perf optimization
  there to the end." (`HISTORY.md` line 2438).
- `DESIGN.md` amendment A10 (lines 177 to 178): "Benchmarking and performance work there come at
  the end; until then the design keeps the unified-memory path possible and nothing is measured
  there."
- `DESIGN.md` section 2.2 (lines 435 to 455): one memory resource owned by the presolve, with a
  pair `host_access(range, mode)` and `release`. On Grace Hopper the arrays are managed memory
  that the host reads in place; on x86 they are device memory. The Grace Hopper path "is selected
  by the device attribute for direct managed-memory access from the host and can be forced for
  tests". Facts read from documentation, not measured here: on Grace Hopper `cudaMalloc` memory is
  not host-accessible; managed memory without the accessed-by hint migrates 2 MB blocks on a CPU
  touch; kernels on CPU-resident data run at link speed.
- `PLAN.md` section 6 (line 135): "Grace Hopper: the same arrays in one managed slab with
  preferred location GPU and accessed-by host; host_access waits for the stream and returns the
  array itself; cudaMalloc memory is used for nothing the host must read. That path is functional
  only until a node is measured and is tested on x86 by forcing managed memory."
- `PLAN.md` line 124: the results are the same for "the pinned path on x86 and the managed path on
  Grace Hopper".
- AM-31 (`PLAN.md` lines 390 to 394): the managed path is tested by forcing it on x86; a run on a
  Grace Hopper node is not a condition for the go to Stage 2.
- The switches the plan names: `memory_path = auto | pinned | managed` and
  `huge_pages = off | on`, both time-only (`final.json`, field `assumptions`, the entry "The pinned
  path on x86 and the managed path on Grace Hopper give the same bits"; `PLAN.md` line 186).
  `ASSUMPTIONS.md` AS-308 (line 5660) says that no such switch is in the code yet.
- The M2 gate asks for equal hashes "three runs, both memory paths", so M2 builds the managed
  path at least as a forced path on x86.
- Open defect of the plan: "Grace Hopper: nothing is measured, and host loops on managed pages
  whose preferred location is the device are a new cost." (`final.json`, field `defects_open`).
  The research step found no source on unified memory in a presolve (`research.txt` line 194).
- The earlier device design (`stage1b_design/final_design.txt`, lines 96 to 100) words the same
  resource in more detail: a pure function `plan_memory(rows, columns, nonzeros, options)` gives
  the slab sizes; the slabs are made once; on x86 slabs from `cudaMalloc` and one pinned staging
  slab; on Grace Hopper the same arrays in one managed slab aligned to 2 MiB; "All engine code
  above host_access and release is the same on both paths, so the memory path cannot change a
  result."

### 5.2 What the memory resource interface must allow, so that a unified-memory path can be added at the end without changing the kernels

This list is my reading of the texts above; the texts give the first five points in other words,
the last three follow from them.

1. A kernel takes pointers and sizes (views), never the object that owns the memory. Then the
   same kernel runs on an array from `cudaMalloc` and on one from `cudaMallocManaged`.
2. Every array is asked from the resource with its purpose: memory the host never reads (sort
   scratch, candidate buffers) or memory the host reads or writes (the state arrays, the
   results). Only the second kind changes with the path; on Grace Hopper it must not come from
   `cudaMalloc`.
3. The host reaches an array only through the pair `host_access` and `release`. On the pinned
   path the pair copies (down before a read, up after a write). On the managed path it waits for
   the stream and returns the array's own address, and `release` gives the hint or the prefetch.
   The engine code above the pair is the same.
4. The host arrays of `state_t` can live in memory owned by the resource. Today they are
   `std::vector`s (`G/include/gprs/state.hpp` lines 62 to 69, 86 to 92, 266 to 300), which fill
   with zeros and own their memory. On Grace Hopper the host array and the device array are to be
   one allocation; on x86 the arrays the device built are moved in. Both need a container that
   takes memory from the resource and can adopt memory that exists. The earlier design named
   this as the change "of the array types in state.hpp for every rule"
   (`stage1b_design/final_design.txt` line 265).
5. The path is an option with a default `auto`, and `auto` reads one device attribute
   (`cudaDevAttrDirectManagedMemAccessFromHost` exists in CUDA 12.9). The managed path can be
   forced on x86. The path may change time only, never a result.
6. Hints and alignment (preferred location, accessed-by, prefetch, 2 MiB slabs) stay inside the
   resource; no rule and no kernel names them.
7. Sizes are planned from the model before the first allocation (`PLAN.md` line 132), and what
   happens when an allocation fails is an option of the resource (`PLAN.md` line 116).
8. The overhead columns keep their meaning on both paths: on the managed path "upload" and
   "download" are not copies but waits and page movements, and the report must still show them.
   A backend given by the caller (cuOpt's pools, M12) has to fit behind the same interface.

---

## 6. Figures that the plan calls a model or not measured, and that M2 measures for the first time

From AM-69 (`PLAN.md` lines 807 to 840), as far as M2 touches them:

- "the device state build on V (the model takes it from stored runs of another machine)"
  (line 826). No series exists with the device state build and the engine on one machine.
- "a cold call (the device context is in no figure)" (line 832). The stored context seconds are of
  the unnamed machine (section 2.5).
- "everything at the head of the project branch: every M0 figure is of aa757b81f" (line 837).
- "the numerical repair as a whole, and its row account on a host or on a device" (line 838).
- "a second GPU type; a second compiler set" (line 832); "anything inside cuOpt's build" (line 833).
- "the share of copies and first touch in the hybrid seconds" is a model (line 817).

From the other sources:

- The device state build in its integrated form: "Not measured in the integrated form"
  (`final.json`, `per_part`, first entry); "No integrated run exists" (`HISTORY.md` line 1945).
  The figures "22.8 s" and "12.7 s" for the constructor are arithmetic on parts. "With a pageable
  upload about 1.7 ns per nonzero" is the performance critic's model.
- The warm crossover by size class (section 1.4): the stored warm runs have three instances
  below 1e6 nonzeros (the first-build series four) and none between 852,384 and 1,283,181.
- The fold kernel inside a state build, with today's arrays as output and long rows in today's
  order (section 1.5 and open point 7.9), and the singleton counts of rows on a device.
- Landing into arrays that are moved in without a zero fill, with and without huge pages asked by
  the resource. The stored huge page figure is the glibc tunable for the whole process; a region
  of the engine's own with `madvise` was never measured in this project.
- Pinned memory as the state's own storage. Stored: pinned staging did not pay. M0: copies into
  pinned memory that exists are 2 to 4 times faster than into pageable memory, and creating
  pinned memory costs 0.26 to 0.32 s per GB against 0.39 to 0.45 s per GB for pageable memory
  (viking-cr-194).
- The managed path forced on x86, for the state build: no figure at all.
- The device bytes at the peak of the complete build (stored: 64 bytes per nonzero on waipa for
  the existing arrays alone).
- The device time with and without `--fmad=false` (`m0/bits.json`, `not_done`).
- The new overhead columns. Today the engine reports `seconds_state`, `seconds_start`,
  `seconds_storage`, `seconds_finish` and `seconds_hash` (`G/include/gprs/presolve.hpp` lines 524
  to 528; `G/results/stage1/overheads.csv`, header). Upload, download, device seconds and
  landing do not exist yet. The plan wants the context creation reported apart (`PLAN.md` line 148).
- Equal hashes with the device build forced, three runs, both memory paths, on the 240, the 40
  and the hand-made models: never run. What exists is 3,734 device builds of the eight derived
  arrays compared bit for bit (`HISTORY.md` line 1923), and the test `state_build_test` that
  passes on the node.

---

## 7. Open points

Each point names the sources that leave it open, and the options I see.

**7.1 RMM or not.** `DESIGN.md` line 834 lists the dependencies of the standalone project as
"CUDA, CCCL, rmm". The device project says "no cuOpt, no rmm" (`G/device/CMakeLists.txt` line 6;
`HISTORY.md` line 1910). The earlier device design used `find_package(rmm)` "only to obtain CCCL
and the CUDA runtime ... No rmm class is used and the process-wide rmm resource is never set"
(`stage1b_design/final_design.txt` line 63). Options: (a) a resource of the engine's own over the
CUDA runtime, as the code is today; (b) RMM classes behind the interface in the standalone build
(RMM 26.12 is in the container); (c) the engine's own interface with an RMM backend only inside
cuOpt. Option (b) changes the CCCL version, see 7.2.

**7.2 Which CCCL.** The toolkit's 2.8.2 is the default of `G/device/CMakeLists.txt` (lines 51 to
54) and the version of the M0 bit test and kernels; RAPIDS' 3.6.0 is what RMM and cuOpt use and
what the stored runs of section 1.3 were built with. Both have been built. The segmented sort
takes int sizes before CCCL 3 (`G/device/include/gprs/device/state_build.hpp` lines 31 to 33). The
M2 gate does not say with which copy the hashes are taken. Options: gate with one and build the
other as a check; or gate with both.

**7.3 What backs the host arrays of the state on the pinned path.** The plan says the host
arrays "come from the presolve's memory resource, so that device-built arrays are moved in
without a zero fill and huge pages can be asked for" (`PLAN.md` line 135). It does not say whether
these arrays are pageable or pinned in M2. Measured facts pull both ways (section 6). Options:
pageable with huge pages on request; pinned (the locked-memory limit on the node is unlimited);
either, by a switch that M2 measures.

**7.4 How huge pages are asked for.** Options: the glibc tunable for the whole process (measured,
but it is not a property of the engine's resource); `mmap` plus `madvise(MADV_HUGEPAGE)` on the
resource's own regions (works with the node's setting, the pattern of cuOpt's fast MPS reader,
never measured here); reserved huge pages (none on the node, would need the host's
administrator). The plan's switch is `huge_pages = off | on`; its default is not stated.

**7.5 Warm or cold, and the device context.** The gate says "The warm crossover is measured by
size class". The plan's convention is a warm call with the cold start reported apart
(`final.json`, `assumptions`, "Gates are measured on a warm call"; `PLAN.md` line 482). Whether a
cold call counts is the owner's open point (`PLAN.md` lines 779, 786). In the stored runs the
context alone (median 0.64 s) is larger than the whole host constructor of every stored instance
up to usafa (16.5 million nonzeros, 0.63 s), on the same machine.

**7.6 The base of the gate does not exist yet.** The gate is evaluated against the base engine,
which is the head of the project branch after the stateless milestones S0, M1, M3 and M2 of the
numerical repair (`PLAN.md` lines 473, 533, 746). At `d2e49ffc3` the last 60 commits of the log
hold the merge of S0 (`cc45f54fc`) and no merge of the repair's M1, M3 or M2. M2 is built on the
head of its start and rebased before its gate.

**7.7 The arrays of the row account and the dirty byte.** M2 reserves `row_left`, `row_err` and
`row_flags` in the layout (`PLAN.md` line 609); none of them exists in `G/include` or `G/src` at
the head (0 matches). Whether the dirty byte of the repair's M2 outlives its batch, and so is a
state array of this M2 and part of the hashes, is not decided: point Q4, to be settled "before
the repair's M2 is merged and before M2 of this plan fixes the layout" (`PLAN.md` line 799).

**7.8 The host-and-device macro is not at the head.** The fold kernel needs functions of
`numerics.hpp` on the device; the macro and the self-test are given to M1 (`PLAN.md` lines 536 to
537), and M2 runs beside M1 (`PLAN.md` line 746). Options: M2 takes the macro from `origin/m0/bits`
on its own branch and drops it at the rebase; or M2 waits for M1's commit for this one part; or
the device fold is a copy tied to the host by a bit test (the fallback that the old M0 gate
names, `final.json`, `milestones`, entry M0).

**7.9 Which count arrays the M2 fold writes.** The M2 gate is "every state array bit-equal" under
today's engine. Today's state holds per side an exact int32 count of infinite terms, the int64
sum of their slots, the largest term and a uint32 count of finite terms (`G/include/gprs/state.hpp`
lines 77 to 92; `G/src/state_build.cpp` lines 84 to 96, 216 to 223). The plan's device state, and
the review rules of PR 2372, have two uint16 count arrays capped at 2 and the rank of the single
infinite entry (`PLAN.md` lines 301, 317), and the M0 kernel was timed and compared in that form.
AM-16 says the count type follows the activities switch: "exact int32 counts in the position
incremental" (`PLAN.md` line 301), and incremental is today's position.
Options: M2 writes today's arrays only (bit-equal gate; the capped arrays come with M3); or M2
writes both and the gate compares today's. Either way the timing of the M0 fold is not the
timing of the kernel M2 needs.

**7.10 Long rows.** Folding rows above 8,192 entries in chunks is about 177 times faster on
sesia's longest row (9,483 against 53.5 microseconds, viking-cr-194) but changes stored words, and its switch belongs to M3 (`PLAN.md` lines 565 to 566).
Under the M2 gate the device has to fold them in today's order (one block per row: 9.48 ms for
sesia on viking-cr-194). Whether M2 builds the chunk kernel already, behind the switch in its old
position, is not said.

**7.11 After a failed device allocation.** The plan: the call runs on the host with a logged
warning, and a switch makes it an error (`PLAN.md` line 116). The register: "a failed allocation
is a hard error" (`ASSUMPTIONS.md` line 5461). The owner's decision D7 is open (`PLAN.md` lines
770, 785). The existing builder returns false and the caller builds on the host
(`G/device/include/gprs/device/state_build.hpp` lines 148 to 150).

**7.12 Rules for the timed runs of M2.** AM-70 (c) binds every timed comparison from now on:
within a pass the sides are ordered so that over the passes each side follows each other side
equally often; the reported ratio is the ratio of the sums, with the per-pass range beside it
(`PLAN.md` line 858). AM-70 (b) is written for M4 and M5 (a hot function that gets a second
caller keeps its inlining; the off position within 2% of the base in every size class, `PLAN.md`
line 857). M2 changes how `state_t` holds its arrays, which every hot loop reads, so the same
risk exists in M2; the plan does not extend the rule to M2. The M2 gate has its own bound for the
default switch (no instance slower than the host by more than the larger of 5% and 2 ms).
The lock helper for timed runs is not fair and "is repaired before two works share a node again"
(`PLAN.md` line 756).

**7.13 The machine.** The reservation of ipp2-0041 ends today; the M0 machines are gone; the
stored device runs are of a machine without a name. Every figure of this file is a size, not a
base. The node scratch has 14 GB free, and the large scratch is not mounted in the containers
(`PLAN.md` line 782), which limits dumps and result files of M2.

**7.14 The addressing mode.** nvidia-smi on ipp2-0041 reports "Addressing Mode: HMM". I ran no
program, so I do not know what this changes for managed memory forced on x86 or for transfers
from pageable memory. The Stage 0 figure for managed memory on x86 is of another machine.

---

## What I did not read

- On the node: nothing was built or run; I read versions, settings, three log files of one tag
  and the pass lines of the other three tags, two configure logs in the build directory, and a
  few lines of RMM's and CUDA's installed headers and CMake files.
- `m0/amendments_workflow.json`, `m0/prototype.json`, `m0/prototype_node.json`,
  `m0/probe_state.json`, `m0/probe_families.json`: not read. `m0/m0b_batch_time.json`: searched
  for the state build only. Of `m0/device_steps.json`, `m0/model.json`, `m0/report.json` and the
  two audits I read the summaries and the entries about the state build, memory, copies, the
  context and landing, not every entry. `m0/report_text.txt` is the same text as the lower part
  of `M0_REPORT.md`, which I read in full.
- `PLAN.md`: lines 1 to 203, 282 to 325, 366 to 566, 600 to 636, 662 to 705 and 737 to 867; the
  rest (AM-1 to AM-12, AM-21 to AM-27, AM-50 to AM-52, AM-54 to AM-56, AM-63 to AM-66) not.
- `final.json`: the milestones M0, M2, M6, M12, the first three entries of `per_part`, and the
  entries of `assumptions`, `defects_open`, `open_for_owner` that name memory. `measured.json` and
  `research.json`: only the lines that name the state build or unified memory. `verification.json`,
  the critiques and the three designs: not read.
- `DESIGN.md`: lines 1 to 66, 154 to 329, 395 to 456, 800 to 840. `ASSUMPTIONS.md`: AS-288, AS-304,
  AS-307, AS-308. `HISTORY.md`: lines 88 to 104, 194 to 206, Entry 32, the owner's words of Entries
  33 and 45. `REPAIR_DESIGN.md`: not read.
- `stage1b_design/`: of `final_design.txt` the lines that name the memory resource, the build
  project and the conventions; `result.json`, `critiques.txt` and the two notes files not.
- Code: `G/device/src/state_build.cu`, `state_build_bench.cpp`, `state_build_test.cpp` by search
  only; `G/src/state_build.cpp` lines 236 to 353; `G/include/gprs/state.hpp` lines 55 to 110 and
  246 to 345; `state_ops.cpp`, `state_storage.cpp`, `hash.cpp`, `presolve.cpp` not read.
- cuOpt sources: matching lines of a search for `rmm::mr`, pinned, `cudaMallocHost`, managed
  memory and huge pages; no file in full.
- Stored device results: the 15 `.review` files and their variants through two scripts; the
  `.wide`, `.reverse_rows` and `.fault_*` files not.
