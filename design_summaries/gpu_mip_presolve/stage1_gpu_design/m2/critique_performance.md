# Critique of SPEC_draft.md (milestone M2, the device state build): performance, memory and the measurements

Written on 2026-11-29. The spec is `SPEC_draft.md` beside this file (2,205 lines); I read all of
it. Nothing in the repository was changed. Short names as in the spec: `G/` is `gpu_presolve/`,
`PLAN:n` is line n of `stage1_gpu_design/PLAN.md`, `R/` is
`G/results/stage1/device/state_build_m1/` (the stored runs of the existing device build).

## What I read and ran

Read: the spec completely; PLAN lines 78, 88, 107, 110 to 119, 124, 132, 135, 145 to 148, 170 to
178, 186, 456, 458, 473, 474, 482, 546, 547, 609, 688 to 692, 746, 750, 756, 844 to 867;
`final.json` lines 5 to 18, 225 to 230, 553 to 590; `m0/device_kernels.json` (summary, all
figures, the tables), `m0/audit_measurements.json` completely, `m0/model.json` (every statement
on copies, first touch, pinning and the state build), `m0/m0b_batch_time.json` (the machine and
the audit's findings on the inline and on the order of the sides); `DESIGN.md` lines 148 to 200,
425 to 460, 498 to 560; `ASSUMPTIONS.md` entries AS-304, AS-307, AS-308; `HISTORY.md` Entry 32;
`G/src/presolve.cpp` lines 440 to 593; `G/src/state_build.cpp` lines 56 to 354;
`G/src/state_ops.cpp` lines 165 to 200; `G/device/src/state_build.cu` lines 20 to 961;
`G/device/include/gprs/device/state_build.hpp` lines 40 to 100; `G/device/test/state_build_test.cpp`
lines 1 to 30, 60 to 80, 318 to 440; `G/device/bench/state_build_bench.cpp` lines 20 to 45 and
220 to 252; `G/tools/with_node_lock.sh`; `G/analysis/overheads.py` lines 1 to 80.

Ran (read-only Python on stored files; the scripts are in `tools_perf/` beside this file):

- the spec author's `tools/sb_table.py` on `R/` for the suffixes `.review`, `.review.hugetlb`,
  `.review.untouched`, `.review.untouched.hugetlb`, `.review.quiet`;
- my own summary of the 24 files `R/*.review.quiet.cold.jsonl` (first and second build of a fresh
  process);
- a count of long allocation and free intervals over all stored runs of `R/`;
- three A/A tests on the per-run records of the run m0b
  (`G/results/gpu_s1_m0b/time/*.runs.csv.gz`, node ipp2-0041, one process at a time, load 3.6 to
  7.7): one engine side against itself on disjoint passes (`aa_noise.py`, `aa_class.py`,
  `aa_gate.py`);
- counts on the two testbed lists.

Not read: `scope_plan.md`, `scope_code.md`, `scope_m0.md` and `spec_parts/` (except two greps in
`scope_m0.md`); `M0_REPORT.md`; `REPAIR_DESIGN.md`; the M0 prototype of the fold on
`origin/m0/device-kernels`; the CCCL sources; the cuOpt adapter; `G/src/state_storage.cpp` and
`G/src/hash.cpp` beyond greps. Nothing was built and nothing ran on a node.

## The picture the stored figures give (what the implementer should expect)

The device work is not what M2's seconds are made of. On neos-4535459-waipa (2.57e8 nonzeros) the
stored device build takes 0.048 s on the device, 0.31 s for the upload, and 3.10 s for the
download, of which 2.70 s is the host sizing the result vectors (`R/neos-4535459-waipa.review.json`).
M0 gives the same picture as rates: a copy down runs at 15 GB/s, the first touch of pageable host
memory costs 0.43 s per GB, pinning 0.31 s per GB (`m0/model.json`, figure 8 of its list). The
state has 40 bytes per nonzero, so creating its pages costs about 17 ns per nonzero on the host
side and on the device side alike, of the 37 to 40 ns per nonzero that the host constructor takes
today. Without huge pages and without a pool the device path of M2 therefore cannot be much more
than 1.8 times faster than the host constructor on the largest instances, whatever the kernels do.
HISTORY Entry 32 has the same arithmetic (34 s to 22.8 s on 15 instances, 12.7 s with huge pages).
The spec should say this in section 1, so that an implementer who measures a factor of 1.5 to 2
does not look for a defect in the kernels, and one who measures less looks at the landing first.

## Findings

Each finding has: what the spec says, what is wrong, the evidence, and the wording the spec should
have. Severity: blocking (the spec cannot be built as written, or the result is wrong), serious
(the gate fails for a reason that is not M2's, or passes with a misleading figure), minor.

### 1. Blocking. On the managed path a state array of C elements cannot be the device block of C + 1 elements

The spec says the device arrays `csc_start` and `csc_size` have C + 1 elements, "the walks need
it", and that C of them land (section 2.2, table of outputs; section 4.7). It also says "On the
managed path the host array itself is the block the kernels write" (section 2.2, last paragraph)
and `attach` gives "managed: a.host itself" with one `bytes` field for both sides (section 3.3).
The two do not fit: the state's `csc.start` has C elements, and the kernels write element C
(`cudaMemsetAsync` over `ncols + 1` elements at `G/device/src/state_build.cu:456`, the scan over
`a.ncols + 1` at `:458-462`, `column_lines_kernel` at `:300-308`) and read it in every walk
(`next_line`, `:202-209`; `locks_kernel`, `:339`). Built as written, the managed path writes one
element past two host arrays. A managed allocation is rounded up to whole pages, so the write is
silent unless 8 C or 4 C is a multiple of the page size, and then it lands in another allocation
or faults. The gate would most likely not see it.

Wording the spec should have: "On the managed path the two arrays `csc.start` and `csc.size` of
the state are allocated with room for C + 1 elements and have the size C. `array_t` gets
`resize_for_overwrite(n, room)` (size n, capacity at least room) for this; `shared_array_t` holds
the device bytes and the host bytes apart. The unit test has models whose column count is a
multiple of 512 and of 1,024 on the managed path, built with the outputs poisoned and with a guard
array after each managed block." (The alternative, two device-only arrays of C + 1 elements and a
device copy into the shared arrays, costs 12 bytes per column and a copy, and is the smaller
change to `array_t`. One of the two has to be chosen in the spec.)

### 2. Serious. The default landing is the form that was measured as the slowest, the fastest measured form has no switch, and the current form is not in the benchmark

The spec lands the outputs by `resize_for_overwrite` followed by `cudaMemcpyAsync` into memory
that nobody touched (section 4.7), with `host_arrays = pageable` as the default (section 4.9).
That is exactly the option `untouched_destination` of the existing builder
(`G/device/include/gprs/device/state_build.hpp:83-86`: "as a vector type without value
initialisation would offer it"). It was measured on five instances, with and without huge pages,
and the download was slower in all ten cases than a zero fill followed by the copy:

| Instance | zero fill, then copy (s) | copy into untouched memory (s) | with huge pages: zero fill, then copy | untouched |
|---|---|---|---|---|
| neos-5116085-kenana | 0.0283 | 0.0490 | 0.0177 | 0.0219 |
| usafa | 0.1953 | 0.2351 | 0.0908 | 0.1158 |
| a2864-99blp | 0.2354 | 0.2871 | 0.1082 | 0.1382 |
| neos-4332810-sesia | 0.7415 | 0.9046 | 0.3326 | 0.4325 |
| neos-4535459-waipa | 3.1026 | 3.7735 | 1.3503 | 1.7344 |

(Download seconds with the sizing inside; `R/*.review.json`, `*.review.untouched.json`,
`*.review.hugetlb.json`, `*.review.untouched.hugetlb.json`; 20% to 73% slower.) HISTORY Entry 32
says it in one line: "downloading into never-touched memory is slower". The spec knows the figure
(sections 3.7 and 4.7, risk 2) and still makes it the default, and the list of landing variants
that M2 measures (section 4.7: pageable; pageable with huge pages; page-locked) does not contain
the form that is fastest in the stored runs, pages created by the host before the copy. Section
3.7 names "a pre-fault where that variant is on", but no option, no line of section 4.9 and no
test defines it. The review rule of PR 2372 that the owner binds this work to ("every kernel
variant benchmarked before it replaces the current one", PLAN:147) is not met either: the current
landing is the zero-filled vector, and it is not among the variants.

One more thing the spec should say, because the content line "no zero fill" invites a wrong
expectation: a page of new host memory is zeroed by the kernel when it is first touched, also in a
page-locked block and (as far as I know; I did not verify it) in a managed block. "No zero fill"
removes the second, user-space write of pages only; the 0.43 s per GB of page creation stays in
every variant except huge pages (2.70 s to 0.95 s for the sizing on waipa) and a pool (M6).

Wording the spec should have, in sections 3.5, 4.7 and 4.9: "`host_arrays` has four positions:
`zero_filled` (the arrays are sized with `resize`, as today's vectors; the current form and the
default until the benchmark), `prefault` (sized without a fill, then one write per page by the
host, or `madvise(MADV_POPULATE_WRITE)` where the kernel has it), `untouched` (sized without a
fill, the copy creates the pages), `locked`. Each is measured with and without `huge_pages`; what
`locked` together with `huge_pages` does is defined (proposal: the huge-page mapping registered
with `cudaHostRegister`) or refused. The default is the position that the benchmark of T11 gives
under the rule of AS-307, measured as finding 4 says and on the seconds finding 3 names. The time
clauses of the gate run with that default." If the orchestrator wants the largest lever on large
instances considered: page creation is kernel work per thread, and a pre-fault of the state's
blocks by several host threads inside the memory resource would cut the 0.43 s per GB; it is not
in the plan and was never measured here, so it is a point for section 9, not a requirement.

### 3. Serious. The release of the state and the later phases are outside every figure that decides a memory variant

`presolve` reads `result.seconds` at `G/src/presolve.cpp:589` and returns at `:590`; the state `st`
(line 582) is destroyed after that. So the freeing of the state's memory is in no timed figure
today: not in `seconds_state`, not in `seconds`, not in an overhead column. For pageable arrays
this is the same on both sides and cancels. For the variants of M2 it does not: page-locked arrays
are freed by `cudaFreeHost`, managed arrays by `cudaFree`, huge-page blocks by `munmap`. No stored
run times `cudaFreeHost` (the bench frees its staging outside every interval,
`state_build.cu:752-762`). The spec decides the default of `host_arrays` in the state-build bench
(section 4.10, T11: "the four overhead columns and the total" of `state_build_bench`), which ends
before the engine runs. A variant can win there by moving cost to places that the bench does not
see:

- the release at the end of the call;
- growth during the rules: `move_column_to_end` resizes the three slot arrays of the column store
  (`G/src/state_ops.cpp:179-181`), which doubles 20 bytes per nonzero. A pageable block of the
  doubled size costs page creation only where it is written; a page-locked block is created and
  locked in full at once (0.26 to 0.32 s per GB, PLAN:692), 10.3 GB on waipa at the first move;
- rebuilds: the temporary column store of `rebuild` is on the state's resource (spec section 3.2),
  so every rebuild allocates and frees through it;
- on the managed path without a prefetch, the migration of the pages when the host first reads
  them, which falls into the seconds of the first rule that touches them (64 MiB cost 14.4 ms in
  Stage 0, DESIGN.md section 2.2).

Wording the spec should have: "`result_t` gets `seconds_release`: the driver destroys the state
inside a timed interval before it returns (the state is held so that it can be reset), on every
side, host builds included. It is an overhead column of its own and is not part of `seconds`, so
that `seconds` stays comparable with the base engine. The default of `host_arrays`, of
`huge_pages` reporting and of the managed prefetch is decided on whole-call seconds plus
`seconds_release` of `gprs_presolve_device`, not on the state-build bench. Clause 5 of the gate is
printed for the state seconds (the condition) and beside it for whole call plus release; a default
whose sum of whole call plus release is not smaller from the threshold up is not shipped."

### 4. Serious. The benchmark of the variants must be taken in the regime of the gate: one build per fresh process

Section 4.10 reports each variant "as the smallest of five runs" of `state_build_bench` and does
not say whether the five runs are five processes. The existing bench times builds "in a process
that has built before" and says itself that this is not "the one a presolve call gets"
(`G/device/bench/state_build_bench.cpp:28-32`). For the landing the difference is large in the
size range of the crossover. Sizing the result vectors, same series, same day
(`R/*.review.quiet.json` against the first call of `R/*.review.quiet.cold.jsonl`):

| Instance | nonzeros | repeated in one process (s) | first build of a process (s) |
|---|---|---|---|
| neos-4306827-ravan | 639,474 | 0.0067 | 0.0079 |
| bab6 | 1,283,181 | 0.0092 | 0.0140 |
| neos-5116085-kenana | 3,032,792 | 0.0228 | 0.0372 |
| neos-5052403-cygnet | 4,898,304 | 0.0440 | 0.0500 |
| usafa | 16,485,102 | 0.1655 | 0.1719 |
| neos-4535459-waipa | 256,963,402 | 2.6824 | 2.7683 |

The first build of a process pays up to 63% more for the sizing than a repeated build (kenana),
because the allocator hands a repeated build memory that it has touched before. The host resources of the spec differ in exactly this
(plain memory goes through the allocator, the huge-page resource maps and unmaps every block), so
a comparison of them by repetitions in one process is biased toward the plain one.

Wording the spec should have, in section 4.10: "Every figure of a variant that involves host
memory (`host_arrays`, `huge_pages`, the managed prefetch, the slab of finding 6) is taken as the
gate takes it: one process per run, the context and the warm-up before the one timed call, five
processes per variant and instance, alternating with the default. Repetitions inside one process
are allowed only for the seconds of a single kernel."

### 5. Serious. The per-instance clause fails on noise alone in half of the evaluations on a node of the kind that is available, and the spec's remedy is to run again

The spec evaluates "no instance slower by more than the larger of 5% and 2 ms" on 280 instances,
for whole-call seconds and for state seconds, against two hosts, on passes 1 to 3 and on passes 1
to 4, and asks that all of them hold (section 6.5; open decision 9.11). Its risk 3 says that one
loaded pass can fail an instance and that the remedy is "a quiet node and a new series".

I measured how often the clause fails when both sides are the same engine. Stored records of the
run m0b (ipp2-0041, one process at a time under the lock, load 3.6 to 7.7), one side against itself
on disjoint passes, the smallest of two runs per side (the run has five passes, so two disjoint
groups of three do not exist; the nine have three passes and are taken two against one), the 240,
the 31 and the nine, whole-call and state seconds. Of 20 evaluations (four engine sides, five ways
to split the passes; they share runs, so they are not 20 independent trials) 10 fail on at least
one instance; 18 of 11,200 cells fail, with ratios of 1.056 to 1.107. 14 of the 18 are state
seconds. The instances are netdiversion, neos-4306827-ravan, var-smallemery-m6j6, rd-rplusc-21,
eilA101-2, neos-848589, bab6, mushroom-best and physiciansched6-2: 188,735 to 1,283,181 nonzeros,
seven of the nine between 6e5 and 1.3e6, with failing seconds of 26 to 65 ms (and one whole call
of 213 ms). That is where the 2 ms allowance ends and where the crossover lies. (Side B of that
run, the slowest engine, has no failing cell; sides T, P and O have.) The smallest of three will
fail somewhat less often than the smallest of two; the spec asks for eight overlapping
comparisons instead of one, and the device side adds stalls of its own (finding 6). A gate that is repeated until no cell fails cannot tell a
real loss of 6% from noise, and it is not a gate that can be evaluated on a shared node.

The class sums are a different matter and are fine: in the same A/A test the whole-call sum of
every size class stays within 0.989 to 1.011, so the 2% rule of series 1 can be resolved on such
a node. (State seconds alone stray to 0.984 and 1.026 in the three classes below 2e5 nonzeros, so
the 2% condition has to stay on whole-call seconds, as the spec has it.)

Wording the spec should have, in section 6.5: "Below the threshold the default side and the host
side of the device tool run the same code. Their comparison is the noise floor of the series: the
script prints how many cells fail there, and those cells are not failures of the gate. A cell
that fails at or above the threshold, or against the base engine, is decided by a confirmation
that is fixed before the series starts: the instance is run eight more times in alternating order
on both sides, and the clause is evaluated once on the smallest of all runs of each side. It
fails if it fails then. No series is repeated as a whole because a cell failed. The script prints
for every side the median and the largest seconds beside the smallest." The orchestrator should
also name one reading for the condition (AS-304 words the test as "three alternating timing runs
above the switch size", and AS-307 as "against the host path of the same engine"); two metrics
times two hosts times two pass sets is eight chances to fail on noise.

### 6. Serious. About forty device allocations per build, inside "device seconds" and inside the kernel intervals; one block from the layout table removes a measured fixed cost and the stalls from the timings

The spec gives every device array its own block ("every output is a block of device memory that
is copied into the host array and freed", section 2.2; `attach` and `detach` per array, section
3.3), counts allocation and freeing as "device seconds" (section 3.7), and leaves a pool to M6.
Today's build makes 20 `cudaMalloc` calls: 13 for inputs and outputs (`state_build.cu:786-798`)
and 7 inside the device interval (`:468, 470, 471, 499, 508` and two buffers of CUB through
`cub_call`, `:393-401`). M2 adds
two inputs, 13 outputs, the class byte, the class list and its sort buffers: about forty.

Stored figures, first build of a fresh process (`R/*.review.quiet.cold.jsonl`, medians):

| Instance | nonzeros | allocation (ms) | freeing (ms) | whole device path (ms) |
|---|---|---|---|---|
| neos-4306827-ravan | 639,474 | 1.9 | 1.9 | 18.3 |
| rd-rplusc-21 | 852,384 | 0.6 | 0.7 | 16.0 |
| bab6 | 1,283,181 | 0.6 | 0.7 | 22.1 |
| savsched1 | 1,770,507 | 1.0 | 1.1 | 31.8 |
| neos-5116085-kenana | 3,032,792 | 1.0 | 1.1 | 53.6 |

That is 4% to 21% of the device path at the size of the crossover, for 13 of the 20 blocks, and it
does not shrink with the model. And the calls stall: in 88 of 1,384 stored repeated runs the
allocation and freeing intervals together are more than 20 ms above the median of their variant,
and in 90 of 1,680 stored first and second builds they are above 20 ms, up to 0.59 s (my count over
`R/`). The spec's risk 7 has this ("one stored run in twenty") and answers that the smallest of
the passes hides it. It hides it from the gate, not from a caller, and it sits inside the interval
of whichever kernel allocates, so the "seconds of the kernel it changes" of section 4.10 can be
wrong by a thousand times the difference between two variants.

Wording the spec should have: "`build_state` asks the device for one block per build, sized by
`state_build_bytes`, and gives every array of the layout table its place in it; arrays whose
lives do not overlap (the buffers of the sort, the buffers of the fold) share bytes. Nothing is
allocated after the first kernel has started; CUB gets its temporary storage from the block. A
failed allocation is then known before the upload. Allocation and freeing are two columns of
their own (`state_device_alloc`, `state_device_free`) and are not inside `state_device`. One
block against one block per array is a benchmarked variant (the per-array form is the current
one). The page-locked host resource hands out the arrays of a state from one locked block for the
same reason." This is not the pool of M6: the block lives for one build.

### 7. Serious. The warm-up has to be shown to leave nothing for the timed call; a small model cannot take the library's large-input kernels

The timed call follows `warm_up()`, "a build of a small fixed model that takes every kernel"
(sections 3.4 and 6.4). The cost of a kernel's first use is measured: in the stored first builds
the device interval is 2.4 to 2.9 ms where the second build of the same process takes 1.0 to 1.4
ms (bab6 2.4 against 1.0, kenana 2.7 against 1.2, rd-rplusc-21 2.5 against 1.0;
`R/*.review.quiet.cold.jsonl`), after a prewarm that touches no kernel of the library
(`state_build_bench.cpp:227-237`). 1.4 ms is as much as the allowance of the clause at the
crossover (5% of a state build of 30 to 60 ms, or 2 ms). Library calls choose their kernels by the
size of the input (the radix sort of CUB has a path of its own for small inputs; I state this from
memory of its dispatch and did not re-read CCCL 2.8.2), and the fold has one launch per class, so a
model that is small does not load what a model of 1e6 nonzeros runs. The spec has no test that
the warm-up is complete, and sections 3.4 ("on both memory paths") and 6.4 ("on the path of the
call") disagree on what it runs.

Wording the spec should have: "The warm-up model is fixed in the source and is chosen so that
every library call takes the code path it takes on a model of 1e6 nonzeros and every launch of
the build runs: rows in each of the seven length classes and one row above 8,192 entries, 32-bit
positions, the path of the call only. Test (device project, registered): for one instance of
about 1e6 nonzeros, the device seconds of the first build after `warm_up()` are within 0.2 ms of
the smallest of five later builds in the same process; the tool prints both figures in every run
(`state_device` and, with `--warm-check`, the second build), and the gate tables print their
difference per size class."

### 8. Serious. The rule that sets the threshold counts 29 instances twice, is fitted and judged on the same series, and has no end

Section 6.4 takes as crossover the allowed candidate "with the smallest summed time over both
sets" and section 6.5 runs series 2 again whenever the crossover differs from the threshold the
default side ran with.

- 29 of the 40 are instances of the 240 (my count from the two testbed lists; PLAN:848 has "28 of
  the 31", and the audit of m0b says the three sets "are not three samples"). A sum over both sets
  counts them twice.
- The sum is carried by the largest instances, which every candidate keeps on the device. What a
  candidate changes is a handful of instances near it, by differences of a few milliseconds. The
  A/A test of finding 5 shows 6% to 11% of noise on exactly those instances, so the smallest sum
  and the condition "no instance at or above it slower" are decided by noise there.
- If the chosen value is the one that the series ran with, the clause is evaluated on the data
  that chose it. If it is another one, the series is repeated, and the next series can choose yet
  another.
- The value is called "one of the inputs of `device_min_nnz`" (section 6.4). It is a crossover
  with the whole state landing in host memory, which is three quarters of the device path
  (AS-304) and "does not arise when the state stays on the device" (final.json:9).

Wording the spec should have: "An instance that is in two sets counts once. The summed time is
the state seconds. The crossover is computed from side D against side B of series 2; the default
is set to the smallest instance size S above the crossover at which the device is at least 10%
faster in the sum of the instances from S to 2 S (a margin, so that the clause is not evaluated
at the break-even); it is set once. Series 2 is then run once more with that default, and the
clauses are evaluated on that second series with the confirmation rule of finding 5; the
threshold is not moved again in M2. The table also gives, per size class, the device side
without download and landing (upload plus device seconds) against the host, and the stored value
is labelled 'with the state landed in host memory'; only the first is an input of
`device_min_nnz`." (The margin is my proposal and departs from "smallest summed time, ties to the
host" of AS-307 by one step toward the host; the value stays provisional until M12 either way.)

### 9. Serious. Overheads that the plan names get no column

The owner asks that the overheads are tracked in every run (DESIGN.md A9); PLAN:148 lists "upload,
download, ... landing of results in host memory, context creation apart", and AM-61 (PLAN:691)
asks that "the first touch of host memory" is reported beside upload and landing. The spec adds
four columns to `overheads.csv` (section 3.7). Missing:

- First touch. With the spec's default it is inside "download" and cannot be separated (section
  3.7 says so), and "landing" is then the cost of an allocation call, close to zero, while the
  figure that is 85% of the device path has no name. With the position `zero_filled` or
  `prefault` of finding 2 the landing column is the first touch. In every position the tool can
  report the page faults of the build (`getrusage`, minor faults before and after), which costs
  nothing.
- Context creation and the warm-up: in the JSON of the device tool only, not in `overheads.csv`.
- Device allocation and freeing (finding 6) and the release of the state (finding 3).
- The host part of a device build (`state_host`): printed by the tools, not a column.
- The seconds of a device attempt that failed and fell back: section 3.8 fills `fallback`, and
  section 3.7 says the four seconds are 0 for a host build; where the seconds of the failed
  attempt go is not said, so they would be read as host seconds.
- The spread: every gate table shows the smallest of the passes only (finding 6, stalls).

Wording the spec should have: "Columns of `overheads.csv` for a device build: `state_upload`,
`state_device_alloc`, `state_device`, `state_device_free`, `state_download`, `state_landing`
(first touch where the host creates the pages), `state_host`, `state_failed_attempt`,
`state_release`, and apart from every sum `context` and `warm_up`. The JSON also holds the minor
page faults of the state build. The gate tables print the median and the largest beside the
smallest for the device sides, and the number of runs whose state seconds are more than 1.5 times
the smallest."

### 10. Serious. The only test above 2^31 nonzeros needs the whole GPU and most of the host memory, and its model cannot show a 32-bit slot in the new kernels

Section 7.3 runs `state_build_test --big <nonzeros>` "once for the gate". The existing device
build peaks at 64 bytes per nonzero (16.53 GB on waipa); with the fold outputs of M2 a model of
2^31 nonzeros with 32 entries per row needs about 143 to 145 GB of a GPU that has 143,771 MiB
(150.8 GB), and on the host the model, the reference and the result need about 150 GB (about 200
GB if two whole states are compared) of 251 GB on a node that others use. A run that prints "the
device has not the memory" returns 1 (`state_build_test.cpp:414-417`); the spec does not say
that this is not a pass, nor that the test needs the node alone. Positions switch to 64 bits only
above 4.29e9 nonzeros (`state_build.cu:782`), which no GPU of this size can hold, so that path is
reached by `wide_positions` on small models only.

The model of the test has bounds [0, 1] on every column (`set_columns`,
`state_build_test.cpp:68-75`; `big_test`, `:370-398`). The quantities that M2 adds and that
exceed 32 bits are the slot of an entry (`row_start[r] + k`) and the sum of slots `inf_slot`.
With finite bounds every `inf_slot` is 0, and a kernel that forms the slot in 32 bits passes.
The thread index of the lane-group kernel can exceed 2^31 only above 2^31 nonzeros and with rows
of 33 to 64 entries, which does not fit the device either; it can be kept right only by a rule of
the source.

Wording the spec should have: "The big model of M2 has rows of 33 entries, columns with infinite
bounds so that rows whose slots lie above 2^31 have one, two and many infinite terms on each
side, and its nonzero count is the largest that the layout table gives for the free memory of the
device, but above 2^31. It is run under the node lock with nothing else on the GPU; the report
states the device and host bytes it needs; 'the device has not the memory' is a failed gate item,
not a pass. Every kernel of the build forms thread indices, entry positions and slots in 64 bits
(as the existing kernels do, `state_build.cu:218, 231, 249`); the review of T9 and T10 checks
this line by line, because no test of this gate can reach it."

### 11. Minor. The effect of the new array type on the host is measured for the first time at the gate; the device tool's host position has no class condition

- T3 says its effect on the host's seconds "is measured by the off series of the gate (section
  6.5), not here". That is after every later task and after a rebase, when a miss is costly to
  repair.
  The class sums can be resolved on the node (finding 5). The spec should have T3 and T5 end with
  an off series of their own (the commit before against the commit, the 240, four passes, 1.02
  per size class), and with a comparison of the symbol sizes of the rule and state objects
  between the two builds (`nm --size-sort`), which is how the audit of m0b found the lost inline
  (PLAN:848). The fold functions themselves are safe under GCC: they carry `always_inline`
  (`G/src/state_build.cpp:62, 75, 99, 115, 132, 216, 228`; `fold_heavy_row` at `:176` is an
  ordinary function that has two callers already).
- A point of the making that I cannot prove and that the off series decides: `std::vector` holds
  three pointers, and a store of an integer cannot change a pointer under the aliasing rules; an
  `array_t` that holds its size as an integer gives the compiler less in loops that call `size()`
  and store 64-bit integers. Keeping the three-pointer form costs nothing.
- Series 1 puts the 2% condition on the host tool. In series 2 the host position of the device
  tool (side B: context, warm-up, then the host build) is compared with the base engine per
  instance only, where a loss of 10% on an instance of 5 ms passes the 2 ms allowance. The shipped
  hybrid always holds a context below the threshold, so the class sums of side B over side A
  should be printed with the same 1.02 condition, or the spec should say why not. Side A starts
  its timed call as the first work of its process and sides B to D after half a second of device
  set-up; if that changes anything (I did not measure it) it is a difference between the sides
  that is not M2's, and the report should name it.
- T14 "is done after the first off series of the gate has passed" and T15 "depends on: all". The
  order has to be written out: the off series has three sides (base, M2 without T14, M2 with
  T14), and series 2 runs with T14 in.

### 12. Minor. `state_build_bytes` cannot be read from a table of arrays alone, and it counts the managed outputs as zero

- CUB's temporary storage is asked from CUB at run time (`cub_call`, `state_build.cu:393-401`).
  For the radix sort on waipa it was 2,096,023,039 bytes, which is 8 bytes per nonzero plus 40
  MB (`library_buffer_bytes` in `R/neos-4535459-waipa.review.json`); the rest depends on the
  library version. The test "the plan is at least the measured peak" (section 3.8) fails with a
  table of the engine's arrays. Wording: "the sort and the scan are called with buffers of the
  layout table where CUB offers it (double buffers), and the rest of CUB's storage is bounded in
  the layout table by a stated formula that the test checks for both CCCL versions."
- All 114 stored result files of `R/` were made with CUB 3.6.0 (`"cub": 300600`), the gate build
  uses 2.8.2 (section 7.2). The 64 bytes per nonzero and the stored seconds are figures of the
  other version.
- `state_build_bytes_t::outputs` is "0 on the managed path" (section 3.8). The managed outputs
  live in device memory while the kernels write them (preferred location GPU), 7.2 GB on waipa,
  and `image_memory_t::device_bytes_peak` does not count them either, so the budget and its test
  are empty on that path. Wording: "on the managed path the outputs are counted as device bytes
  in the plan and in the measured peak."

### 13. Minor. Room for unified memory: the inputs have no way to stay where they are

Rule 2 of section 3.3 makes every array "device-only or shared", and section 4.1 uploads the
inputs by `cudaMemcpyAsync` outside the interface. The kernels need no change for a third path,
as the spec says. The build does: on a machine where the device reads host memory, the 12 bytes
per nonzero of the input would still be copied. Wording: "`image_memory_t` has a third kind, an
input of the host that the device reads: `device_view(host pointer, bytes)` gives a device
pointer (pinned path: a device block and the copy; a unified path: the pointer itself) and
`drop_view` gives it back. The upload of section 4.1 is this call." The node already reports
"Addressing Mode: HMM" (spec risk 8).

### 14. Minor. Untimed campaigns without the lock, and other processes on the GPU

The array and hash commands of sections 6.2 and 6.3 run four to eight processes at a time for
hours "no lock, the seconds are not used". The lock is one for every node that shares the scratch
(`G/tools/with_node_lock.sh:6-9`), and it exists so that timed runs of other works are not
disturbed; these campaigns disturb them. The driver records the processes on the GPU "before
every pass" (section 6.5), and the spec does not say what follows if there is one. Wording: "The
untimed campaigns of M2 run while no other work holds the lock, and take it in chunks like the
timed ones. The driver records load and the processes on the GPU before every run; a run with a
foreign process on the GPU is void and is repeated." For planning: one side over the 240, the 31
and the nine took about 130 s of wall time in the run m0b (my sum of its `wall` column for side
T), so series 1 is about 17 minutes and series 2 about 80 minutes with the contexts of three
sides.

### 15. Minor. One number of nonzeros for a cost that also grows with rows and columns

The device builds 28 of the 40 bytes per nonzero but only 84 of about 155 bytes per row and 20 of
about 104 per column; the rest stays host work. Between 6e5 and 4e6 nonzeros the row and column
bytes of the state are 0.01 to 1.87 times its slot bytes (my count over both lists;
neos-4306827-ravan 1.87, gfd-schedulen180f7d50m30k18 1.59 at 1,233,372 nonzeros). In the stored
runs ravan loses on the device by 5.6 ms of a 39 ms state build while bab6, twice as large, wins
by 22 ms. The fold has the same shape effect: on neos-4332810-sesia the host folds all rows in
0.23 s, and the device has to bring 1.6 GB of activity arrays down. The plan fixes the switch as
a count of nonzeros (final.json:7), so this is not to be changed in M2. Wording: "The crossover
table also prints every instance between half and twice the threshold with its rows and columns
per nonzero, and the seconds of the device side by group (transpose with locks, singleton
counts, fold) against the host's seconds for the same group, so that M6 and M12 can judge
whether a count of nonzeros is the right measure."

### 16. Minor. Figures that the spec quotes with the wrong meaning

- Section 3.7: "a download into untouched memory took 4.146 s against 3.492 s". These are the
  totals of the build; the downloads are 3.774 s and 3.103 s.
- Section 4.6 quotes the fitted lines of M0 (10.5 microseconds + 0.0105 ns per nonzero against
  12.8 + 0.0160; 29 microseconds + 0.0108 ns per line) as measured costs. The audit found that
  these lines understate the measured seconds by 2.6 times in the sum for the fold
  (`m0/audit_measurements.json`, second finding). They can order two variants; they are not what
  the fold will cost, and M0 timed another output form, as the spec says in section 10.

## What I checked and found right

- The order of the sides: the four orders ABDC, BCAD, CDBA, DACB hold each ordered pair of sides
  exactly once inside an instance (I enumerated the twelve pairs), which is what AM-70 (c) asks.
- 25 instances of the 240 and 18 of the 40 have at least 1.3e6 nonzeros (9 are in both, 34 in the
  union).
- 64 bytes per nonzero at the peak of the existing build (16.53 GB on waipa); the positions are
  32-bit up to 4.29e9 nonzeros and 64-bit above, chosen by the code (`state_build.cu:782`).
- The 2% rule per size class on whole-call seconds can be resolved on a node like ipp2-0041
  (finding 5).
- The stored crossover (the device loses up to 852,384 nonzeros and wins from 1,283,181 as the
  first build of a process) fits the default of 1.3e6.
- Rows above 8,192 entries in one block cost at most 9.48 ms (sesia) against a host fold of 0.23
  s there; the sort over all entries is 34 microseconds + 0.0246 ns per nonzero in M0. Neither
  scales badly from 1e7 nonzeros.

## Not checked

- Whether the UVM driver zeroes a managed page at its first population, and how CUB 2.8.2 chooses
  its sort path by input size: both stated from memory, not read.
- The cost of `cudaFreeHost`, of `munmap` of huge-page blocks, and of `cudaMallocManaged` per
  call: no stored figure exists.
- Whether the engine copies a `state_t` anywhere, and every use of vector members on state arrays
  in the rule sources.
- The fold prototype of M0 (its index types, its allocations).
- The A/A test uses the smallest of two runs per side, because the stored run has five passes;
  the rate for the smallest of three is lower and is not measured.
- The stored device runs are of a machine without a name in the files and under a load of 26 to
  41; none of their seconds may be compared with a second of the gate's node.
- The scope files of the spec's author, `M0_REPORT.md`, `REPAIR_DESIGN.md`, the cuOpt adapter.
