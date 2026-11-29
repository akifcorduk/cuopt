# Implementation spec of milestone M2 of the GPU plan: the device state build (draft)

Written on 2026-11-29 for an implementer who has not seen the plan. The repository is
`/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve`, branch `feat/gpu-presolve`, head
`d2e49ffc32f122524f31b686784a6cc5fdf2e3b1`. Nothing in it was changed, built or run for this
text. The owner is away; the orchestrator decides the points of section 9.

## How to read this file

Short names of paths:

- `G/` is `gpu_presolve/` in the repository.
- `PLAN:n` is line n of `design_summaries/gpu_mip_presolve/stage1_gpu_design/PLAN.md` (a line is a
  whole paragraph). "AM-n" is an amendment in that file.
- `final.json:n` is line n of `.../stage1_gpu_design/final.json`. It holds the plan before the
  amendments AM-40 to AM-71 (PLAN:456), so its text of M2 is read together with them.
- `DESIGN:n`, `ASSUMPTIONS` (entries "AS-n") and `HISTORY` are the files of
  `design_summaries/gpu_mip_presolve/`.
- `DEPS` is `/home/scratch.acoerduek_sw/gpu_presolve_deps` on the node.

Every requirement names the place it comes from. A requirement that I add myself is marked
"(mine: reason)". A sentence that starts with "Proposed" is a form I chose where the plan gives
none; each such choice is listed again in section 9 with its options.

There are two milestones called "M2". This text is about M2 of the GPU plan. "The repair's M2" is
a milestone of the numerical repair on the host (PLAN:744) and is named so where it is meant.

What I read. The three scope files of this workflow completely (`scope_plan.md`, `scope_code.md`,
`scope_m0.md` beside this file). Myself, to check them and to close gaps: PLAN lines 34, 67, 78, 88, 107,
110, 111, 116, 119, 124, 132, 135, 145 to 148, 154, 170 to 186, 301 to 317, 375, 376, 393, 423,
427, 456 to 488, 516 to 537, 543 to 566, 600 to 613, 634, 665, 677, 691, 692, 740 to 758, 762 to
803, 844 to 867; `final.json` lines 5 to 18, 227 to 229, 277 to 279, 553 to 585; `G/include/gprs/state.hpp`
lines 1 to 130 and 246 to 345; `G/include/gprs/numerics.hpp` completely; `G/src/state_build.cpp`
completely; `G/src/presolve.cpp` lines 455 to 593; `G/src/hash.cpp` lines 130 to 182;
`G/src/state_storage.cpp` lines 36 to 56, 224 to 240, 296 to 345, 766 to 792; `G/src/state_ops.cpp`
lines 171 to 197; `G/include/gprs/presolve.hpp` lines 160 to 185, 300 to 320, 395 to 425, 440 to
470, 505 to 535, 630 to 673; `G/device/CMakeLists.txt` and `G/CMakeLists.txt` completely;
`G/device/include/gprs/device/state_build.hpp` completely; `G/device/src/state_build.cu` lines 20
to 235, 300 to 360, 500 to 875; `G/device/test/state_build_test.cpp` lines 440 to 508;
`G/device/bench/reference.hpp` lines 60 to 100; `G/cuopt_runs/build_against_engine.sh` and
`G/tools/with_node_lock.sh` completely; `G/tools/stage1c_engine_runs.sh` completely;
`G/tools/run_engine.py` lines 1 to 110 and 196 to 236; `G/tools/gprs_presolve.cpp` lines 1 to 120
and 240 to 335; `G/analysis/overheads.py` lines 36 to 75, 140 to 165, 196 to 240; the heads of
`G/analysis/stage1c_identity.py`, `G/analysis/stage1c_time.py`, `G/tools/compare_runs.py`,
`G/tools/gprs_numeric.cpp`, `G/build_host_local.sh`; `ASSUMPTIONS` entries AS-288, AS-304, AS-307,
AS-308, AS-531; `DESIGN` lines 150 to 276, 432 to 456, 498 to 560. On branches of the fork:
`origin/m0/device-kernels` (`d8ff363de`), file `gpu_presolve/device/bench/m0_kernels.cu` lines 281
to 700 and `m0_ops.hpp` lines 180 to 275; `origin/m0/bits` (`4f51bfbec`), `numerics.hpp` lines 10
to 30, `device/test/bits_fold.hpp` completely, `device/CMakeLists.txt` lines 60 to 140;
`origin/m0b/batch-time`, `tools/m0b_time.py` lines 1 to 110 and `tools/m0b_build.sh` completely.

What I ran: read commands of `git`, `grep`, `sed`, `wc`, and one Python reader of the two testbed
lists (counts by size). Nothing was built, no test and no engine ran, nothing ran on a node.

What I did not read: `REPAIR_DESIGN.md`; `HISTORY.md`; `ASSUMPTIONS` beyond the five entries;
`M0_REPORT.md` beyond lines 88 to 93 (the scope files quote the rest); the `m0/*.json` files;
`G/src/state_ops.cpp` and `G/src/state_storage.cpp` outside the lines named; the device test and
bench outside the lines named; the reader of text models in `gprs_numeric.cpp`; the cuOpt adapter;
the diffs of the repair branches `numeric-m1` and `numeric-m3` (the scope file of the code gives
their file lists).

Where the three scope files disagree or leave a gap, and which place I followed:

1. "The host" of the time clause. The plan reader takes it as the base engine (AM-40, PLAN:473).
   Criterion 6 of the plan says "the host path of the same engine" (PLAN:174). I followed both
   places: the clause is evaluated against both (section 6.5, open decision 9.11).
2. Bytes per row of today's state. The M0 reader counts 131 with the list mask of two bytes; I
   count 129 without it from `state.hpp` (section 2.1). The plan's 119 and 136 are figures of the
   device image of M0, which is another layout (PLAN:609).
3. The fold prototype. The local branch `m0/device-kernels` points at the bit-test commit
   `4f51bfbec` and does not hold the kernel file; the file is on `origin/m0/device-kernels`
   (`d8ff363de`). I read it there.
4. "The hand-made models". The plan reader names the models of the device test or the unit
   models, the code reader the text models under `G/tools/numeric/models`. I looked at both; the
   gate does not say (open decision 9.4).
5. "Landing". The code reader takes it as sizing, first touch and any copy from staging, the plan
   reader as the arrival of device results in host memory. AM-61 keeps the landing and the first
   touch as figures of their own (PLAN:691). I define the four columns in section 3.7.
6. The review rule on counts. `DESIGN:540-544` words it as two `uint16_t` arrays with exact
   counts; AM-16 words it as counts capped at 2, and exact int32 counts in today's position of
   the activities switch (PLAN:301). For M2 the second sentence of AM-16 decides (open decision
   9.2).

---

## 1. Scope

### 1.1 What M2 delivers

M2 lets a GPU build the state of a presolve call while every rule still runs on the host, without
changing any result (final.json:227-228; AM-67 item 4, PLAN:746). In the plan's words the content
is: "Device context and the memory resource with the pinned and the managed path; the existing
device build plus the singleton counts of rows and the fold kernels in lane order (fold on the
input bounds; the start step stays on the host as today); state_t takes arrays that are moved in
(no zero fill, huge pages on request); a size switch; the overhead columns for upload, download,
device seconds and landing" (final.json:228). Two items come from the amendments: the memory
resource interface with a host backend and the huge-page option (AM-47, PLAN:546), and the three
arrays of the row account reserved in the layout (AM-53 (f), PLAN:609).

Delivered, item by item:

1. A device context: one object that owns the CUDA stream, the library handles and the memory of
   the device image, exists before a call, and can later be handed in by a caller
   (final.json:228; M12 lets the caller own context and pools, final.json:278). Its creation time
   is reported apart from every other figure (PLAN:148, PLAN:482).
2. A memory resource: an interface in the host library with a host backend that hands out memory
   without writing it, with huge pages on request (AM-47); in the device library the pinned path
   (x86: device memory, results copied to host memory) and the managed path (one managed block
   that host and device both reach, forced on x86 for tests) (PLAN:135, AM-31 at PLAN:393).
3. The device state build: the eight arrays the existing device code builds (column store with
   both twin arrays, locks), plus the singleton counts of rows, plus both activities of every row
   in the host's lane order, folded on the bounds of the input model (final.json:8, 228). The
   start step runs on the host afterwards, unchanged (final.json:16, 372).
4. A host state that takes those arrays by a move, without a zero fill, on memory of the
   resource (final.json:228; PLAN:135).
5. A size switch with three positions: host, device forced, and a default that sends a model to
   the device from a number of input nonzeros up (final.json:7, 229).
6. Four overhead columns in every run: upload, device seconds, download and landing
   (final.json:228; DESIGN:154-157, the owner's A9).
7. The three arrays of the row account named in the layout and in the size count, not filled
   (AM-53 (f), PLAN:609; open decisions 9.7 and 9.21).
8. With the gate: the warm crossover by size class, measured on one machine (final.json:229).

### 1.2 Against which engine

Every gate clause is against the base engine: "the head of the project branch after the stateless
milestones of the numerical repair", with the repair's switches at their new defaults and every
switch of the GPU plan in its old position (AM-40, PLAN:473). For M2 the old positions mean:
activities updated incrementally, lists in the order of the first event, the chain hash, a row
above 8,192 entries folded as one fold of 256 lanes, no row account (PLAN:186, 565, 610).

"M2 is built on the head of its start and is rebased on the base engine before its gate"
(PLAN:746). So the work starts on `d2e49ffc3`. At that head only S0 of the repair is merged
(`cc45f54fc`); its M1, M3 and M2 are not (the M0 reader, from the log). The gate is run after the
rebase, with the base engine built from the commit that M2 is rebased onto (section 6.1, open
decision 9.5). The repair branches touch no state, hash, build or device file (the code reader's
diff stats), so the rebase is expected to conflict only where section 5 says.

### 1.3 On which machine it is measured

No machine is fixed. Both sides of a time gate are measured on one machine in alternating passes,
and no stored second of an earlier node is the base of a later gate (AM-40, PLAN:473; PLAN:756).
Every stored figure of the device build is of a machine that is gone or has no name in the files,
and the reservation of node ipp2-0041 ended on 2026-11-29 (the M0 reader). So every second of the
gate is taken new, on the node of slot a at the time of the gate, and every result file names the
host, the GPU and the CPU set (PLAN:458). The environment that was read on ipp2-0041 is the
reference for the build: nvcc 12.9.86, g++ 14.4.0, cmake 4.4.4, one H200 with 143,771 MiB,
transparent huge pages on request only (`madvise`), no reserved huge pages, no limit on locked
memory, CCCL 2.8.2 with the toolkit and 3.6.0 with RAPIDS (the M0 reader, section 4.1 of its
file).

### 1.4 What M2 leaves alone

- Every rule, the driver, the start step, storage, output, hash and postsolve: host code, not
  touched except for the lines section 5 names (final.json:227: "no result changes").
- The form of the state: today's arrays, today's lists, today's hash. Activities as values, marks,
  capped counts, the chunk fold, the row account as working arrays and list sets are M3; the
  state that stays on the device, the device start step, the hand-over and the hybrid rule are M6
  (section 8).
- `device_min_nnz` of the hybrid rule: it stays at 100,000, provisional (AM-59, PLAN:677). The
  switch of M2 is a narrower one (open decision 9.1).
- cuOpt's build: nothing of `G/device` is compiled there before M6 (AM-44 (e), PLAN:520). M2 only
  has to keep the host sources compiling in cuOpt, which takes `G/src/*.cpp` by pattern (the code
  reader, from `cpp/src/presolve/CMakeLists.txt:8`).
- Grace Hopper: no node is in any gate; the managed path is tested by forcing it on x86 (AM-31,
  PLAN:393; DESIGN:177-178, the owner's "leave the benchmarking and perf optimization there to
  the end").

---

## 2. The data

### 2.1 Every array of today's state, and who fills it when the device builds the state

`state_t` is declared at `G/include/gprs/state.hpp:251`. The gate compares every array of it
between a state the host constructor built and a state built through the device, before the start
step (final.json:229; PLAN:78: "'device equals host' is tested array by array"). "Device" in the
last column means: computed by a kernel or a library call on the GPU and landed in host memory.
"Host" means: written by the host also when the device builds the state; the reason is in section
8.2. Lengths: R = rows, C = columns, N = nonzeros of the input model. Right after a build a line
owns exactly its entries, so both stores have N slots (`G/src/state_build.cpp:269-270, 285-286`).

| Array | Element | Length | Host today (`state_build.cpp`) | Filled in M2 by |
|---|---|---|---|---|
| `csr.start` | int64 | R | `row_start` without its last element (264) | host, copy of the input |
| `csr.size`, `csr.used`, `csr.capacity` | int32 | R each | differences of `row_start`, two copies (265-270) | host, derived from the input |
| `csr.index` | int32 | N | copy of `col_index` (271) | host, copy of the input |
| `csr.value` | double | N | copy of `value` (272) | host, copy of the input |
| `csr.twin` | int64 | N | slot of the entry in its column (304) | **device** (exists) |
| `csc.start` | int64 | C | running sum of the counts (279-284) | **device** (exists) |
| `csc.size` | int32 | C | entries per column (275-278) | **device** (exists) |
| `csc.used`, `csc.capacity` | int32 | C each | copies of `csc.size` (285-286) | host, copies of the landed `csc.size` |
| `csc.index` | int32 | N | row of the entry, columns in increasing row order (302) | **device** (exists) |
| `csc.value` | double | N | coefficient (303) | **device** (exists) |
| `csc.twin` | int64 | N | slot of the entry in its row (304) | **device** (exists) |
| `row_lower`, `row_upper` | double | R each | copies (250-251) | host, copy of the input |
| `row_alive` | uint8 | R | all 1 (312) | host, constant |
| `row_free_size` | int32 | R | copy of `csr.size` (313) | host, derived |
| `row_version` | uint32 | R | all 0 (314) | host, constant |
| `row_singletons` | int32 | R | columns with one entry, counted at the row of that entry (315-318) | **device** (new) |
| `min_act.hi`, `max_act.hi` | double | R each | lane fold of the finite terms, high part (335-337) | **device** (new) |
| `min_act.lo`, `max_act.lo` | double | R each | the same, low part | **device** (new) |
| `min_act.inf_count`, `max_act.inf_count` | int32 | R each | number of infinite terms, exact | **device** (new) |
| `min_act.inf_slot`, `max_act.inf_slot` | int64 | R each | sum of the row-store slots of the infinite terms | **device** (new) |
| `min_act.max_term`, `max_act.max_term` | double | R each | largest \|coefficient * bound\| of the finite terms | **device** (new) |
| `min_act.updates`, `max_act.updates` | uint32 | R each | number of finite terms | **device** (new) |
| `col_lower`, `col_upper`, `cost` | double | C each | copies (252-254) | host, copy of the input |
| `col_type` | uint8 enum | C | cast of the input (320-323) | host, copy of the input |
| `col_status` | uint8 enum | C | all live (324) | host, constant |
| `down_locks`, `up_locks` | int32 | C each | counted in the transpose loop (305-308) | **device** (exists) |
| `implied_lower`, `implied_upper` | double | C each | -inf, +inf (325-326) | host, constant |
| `implied_lower_row`, `implied_upper_row` | int32 | C each | -1 (327-328) | host, constant |
| `implied_lower_version`, `implied_upper_version` | uint32 | C each | 0 (329-330) | host, constant |
| `row_frontier`: `pending` and 11 lists | uint16 per row; int32 per listed row | R; R for each of the six construction lists | every row on the construction lists, ascending (339) | host, today's code (open decision 9.8) |
| `col_frontier`: `pending` and 5 lists | uint16 per column; int32 per listed column | C; C for each of the four lock lists | every column on the lock lists, ascending (340) | host, today's code |
| `objective_offset` | pair of doubles | 1 | (model offset, 0) (255) | host |
| `nrows`, `ncols`, `tol`, `live_rows`, `live_cols`, `live_nnz`, `fixed_nnz`, the three change counters | scalars | 1 | from the model (247-259) | host |
| `lane_scratch`, `slot_visits` | host scratch, a test counter | | not part of the state (`hash.cpp:137-139`) | host; not compared |
| `row_left`, `row_err` | double | R each | do not exist at this head | **reserved only** (AM-53 (f), PLAN:609) |
| `row_flags` | uint8 | R | does not exist at this head | **reserved only** (open decision 9.7) |

So the device fills 21 arrays: 28 bytes per nonzero, 20 bytes per column and 84 bytes per row. The
host fills the rest: 12 bytes per nonzero, 66 bytes per column and 45 bytes per row, plus the
lists (my count from the types above; the whole state is 40 bytes per slot, 129 per row and 86 per
column without the lists and their masks).

What "the bits of the host" means for the device-built arrays, from the host code:

- The entries of a column are in increasing row order, which is increasing position in the row
  store (`state_build.cpp:294-304`).
- Locks: an entry a > 0 in a row with a finite upper side locks up, with a finite lower side
  locks down; a < 0 the other way round (`state_build.cpp:295-296, 305-308`).
- `row_singletons[r]` counts the columns with exactly one entry whose entry lies in row r. The
  column status is not looked at: a column with lower == upper counts until the start step fixes
  it (`state_build.cpp:315-318`; the code reader, from `G/tests/test_state_build.cpp:480-510`).
- The activities: section 4.6.

At the rebase the table is checked against the base engine: every array that `state.hpp` and
`hash.cpp` of the base engine have and this table lacks gets a row, a filler and a place in the
comparison (mine: the repair's M2 may add the dirty byte, Q4 at PLAN:799).

### 2.2 The device image of M2

The device image is the set of arrays that exist on the device during one state build. In M2 it
lives from the first allocation of a build to the end of the download; nothing stays on the device
between calls (M6 keeps the result there, final.json:8, 248). Element types are those of the host
arrays, so that a landing is a copy of bytes (PLAN:78).

Inputs, uploaded from the model's pageable vectors (PLAN:88: "Upload from pageable memory"):

| Device array | Element | Length | From |
|---|---|---|---|
| `row_start` | int64 | R + 1 | `model.row_start` |
| `col` | int32 | N | `model.col_index` |
| `value` | double | N | `model.value` |
| `row_lower`, `row_upper` | double | R each | the sides (for the locks) |
| `col_lower`, `col_upper` | double | C each | the bounds (new in M2, for the fold) |

The infinite-term limit `tol.infinite_term` goes to the fold kernel as a value. Uploaded: 12 bytes
per nonzero, 24 per row (with the starts), 16 per column.

Outputs, each with the element type and the content of the state array of the same name:

| Device array | Element | Length on the device | Elements that land |
|---|---|---|---|
| `csc_start` | int64 | C + 1 (the last is N; the walks need it, `state_build.cu:149-170`) | C |
| `csc_size` | int32 | C + 1 | C |
| `csc_index`, `csc_value`, `csc_twin`, `csr_twin` | int32, double, int64, int64 | N each | N each |
| `down_locks`, `up_locks` | int32 | C each | C each |
| `row_singletons` | int32 | R | R |
| per side: `hi`, `lo`, `max_term` | double | R each | R each |
| per side: `inf_count` | int32 | R | R |
| per side: `inf_slot` | int64 | R | R |
| per side: `updates` | uint32 | R | R |

Temporaries of the build, never seen by the host: the row of every entry (int32, N), the entry
positions and their sort buffers (4 or 8 bytes per nonzero each; CUB's radix sort takes a second
buffer of keys and values), two bits per row for the finite sides, and for the fold a length class
per row with the list of the rows by class (one byte and one int32 per row, plus its sort
buffer). The stored peak of the existing build is 64 bytes per nonzero (16.53 GB on
neos-4535459-waipa, the M0 reader, section 2.6); M2 adds about 16 bytes per column and about 95
per row. The peak of the complete build is a figure M2 measures and reports (section 3.7).

Reserved, with a name and a place in the layout table and no memory in M2: `row_left` (double, R),
`row_err` (double, R), `row_flags` (uint8, R); 17 bytes per row once they exist (PLAN:604).

Proposed: one layout table in the device library (`G/device/include/gprs/device/layout.hpp`) that
names every array of the image with its element size, its length as a function of (R, C, N), and
its kind (input, output, reserved). The allocation, the upload loop, the landing loop, the size
function of section 3.8 and the comparison tool all read this one table, so that M3 and M6 add an
array in one place (mine: today `for_each_input` and `for_each_output` in `state_build.cu:516-539`
and the size formulas in `reserve_staging`, `:731-733`, each hold their own list).

On the pinned path every output is a block of device memory that is copied into the host array
and freed. On the managed path the host array itself is the block the kernels write (section
3.3). The inputs and the temporaries are device memory on both paths: the plan asks only that
"cudaMalloc memory is used for nothing the host must read" (PLAN:135), and the host never reads
them.

---

## 3. The interfaces

The declarations below are the proposed form. Names can change in review; what each has to do is
the requirement. The host library stays plain C++17 without CUDA and is the whole engine in a
build without CUDA (PLAN:78; criterion 12, PLAN:178); the device code stays in `G/device`, which
links the host library and not the other way round (`G/device/CMakeLists.txt:65-68`).

### 3.1 The memory resource of the host library (AM-47; PLAN:135)

New header `G/include/gprs/memory.hpp`, new source `G/src/memory.cpp`.

```cpp
namespace gprs {

struct memory_counters_t {
  size_t bytes_now        = 0;  // bytes handed out and not given back
  size_t bytes_peak       = 0;
  int64_t allocations     = 0;
  size_t huge_bytes_asked = 0;  // bytes of blocks for which huge pages were asked
};

// Where the arrays of a state come from. A block is never written by the resource: there is no
// zero fill. One call at a time; a resource is not shared between threads.
class memory_resource_t {
 public:
  virtual ~memory_resource_t() = default;
  // `bytes` bytes aligned to 64 bytes, or nullptr when the memory cannot be had.
  virtual void* allocate(size_t bytes) = 0;
  virtual void deallocate(void* block, size_t bytes) noexcept = 0;
  virtual memory_counters_t counters() const = 0;
  virtual const char* name() const = 0;  // "plain", "huge", "locked", "managed"
};

// Ordinary host memory (aligned operator new). Lives as long as the process.
memory_resource_t& plain_host_memory();

// Host memory with huge pages on request: a block of at least 2 MiB is an anonymous private
// mapping aligned to 2 MiB with madvise(MADV_HUGEPAGE); a smaller block comes from
// plain_host_memory(). Where the system has no such call the blocks are plain and
// huge_bytes_asked stays 0. Lives as long as the process.
memory_resource_t& huge_page_host_memory();

}  // namespace gprs
```

Requirements:

- No block is written by the resource (final.json:228 "no zero fill"; PLAN:135).
- Huge pages are a request, off unless asked (`huge_pages = off | on`, final.json:572). Proposed
  form of the request: the engine's own mapping with `madvise`, because the node gives
  transparent huge pages on request only and has no reserved ones (the M0 reader, section 4.1),
  and because a tunable for the whole process is not a property of the engine's resource. The
  only measured form so far is the glibc tunable (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`,
  34.06 s to 24.24 s for the host constructor on 15 instances, stored runs of 2026-11-27); the
  `madvise` form is measured for the first time in M2 (open decision 9.14).
- Whether the pages were granted cannot be promised. The tools report the bytes asked, and on
  Linux the `AnonHugePages` figure of `/proc/self/smaps_rollup` after the build (mine: without it
  a huge-page figure cannot be read).
- A new host source is compiled into cuOpt by pattern, so `memory.cpp` compiles with cuOpt's
  flags (C++20, warnings as errors) and guards the Linux calls with `#if defined(__linux__)`
  (mine: the Mac build `G/build_host_local.sh` takes every `src/*.cpp` too).

### 3.2 The array type of the state, and how `state_t` takes arrays that are moved in

Today every state array is a `std::vector` with the default allocator, and sizing a vector writes
it (`state.hpp:62-70, 86-93, 266-300`). An array "from the presolve's memory resource ... moved in
without a zero fill" (PLAN:135) cannot be that type. Proposed: one array type of the engine's own,
in a new header `G/include/gprs/array.hpp` (open decision 9.17 has the alternative, a
`std::vector` with an allocator).

```cpp
namespace gprs {

// The array type of the state: the part of std::vector that the engine uses, on memory of a
// memory_resource_t. T is trivially copyable.
template <typename T>
class array_t {
 public:
  array_t() noexcept;                                 // memory of plain_host_memory()
  explicit array_t(memory_resource_t& memory) noexcept;
  array_t(const array_t& other);                      // a copy on the memory of `other`
  array_t(array_t&& other) noexcept;                  // takes the block; no element is touched
  array_t& operator=(const array_t& other);           // keeps its own memory resource
  array_t& operator=(array_t&& other) noexcept;       // takes block and resource of `other`
  ~array_t();

  size_t size() const noexcept;
  bool empty() const noexcept;
  T* data() noexcept;
  const T* data() const noexcept;
  T& operator[](size_t i) noexcept;
  const T& operator[](size_t i) const noexcept;
  T* begin() noexcept;
  T* end() noexcept;
  const T* begin() const noexcept;
  const T* end() const noexcept;

  // As std::vector: new elements are value-initialised (zero), or copies of `value`.
  void resize(size_t n);
  void resize(size_t n, const T& value);
  void assign(size_t n, const T& value);
  template <typename It>
  void assign(It first, It last);
  void clear() noexcept;

  // Size n with undefined content: nothing is written. The caller writes every element before
  // anything reads it. Elements below the old size keep their value when the array grows.
  void resize_for_overwrite(size_t n);

  memory_resource_t& memory() const noexcept;
};

template <typename T>
bool operator==(const array_t<T>& a, const array_t<T>& b);
template <typename T>
bool operator==(const array_t<T>& a, const std::vector<T>& b);
template <typename T>
bool operator==(const std::vector<T>& a, const array_t<T>& b);

}  // namespace gprs
```

Requirements:

- `resize` and `assign` keep the meaning they have today, so that no existing line of the engine
  changes its behaviour; only the new `resize_for_overwrite` leaves memory unwritten (mine: a
  silent change of what `resize(n)` leaves in new elements would be a defect class of its own in
  an engine whose results are compared bit by bit).
- Growth is geometric as in `std::vector`: when n exceeds the capacity the new capacity is at
  least twice the old one. `move_column_to_end` grows the three slot arrays of the column store
  once per moved column and relies on it (`G/src/state_ops.cpp:179-181`).
- An allocation that the resource refuses throws `std::bad_alloc`, as a vector does.
- Every array of a state is on the state's resource, also after `rebuild` has replaced the
  column store: the temporary store of `rebuild` is made on that resource
  (`G/src/state_storage.cpp:308-309, 341`).
- In a build with assertions `resize_for_overwrite` fills the new elements with the byte 0xff, so
  that an element nobody wrote is a NaN or -1 and not a plausible zero (mine: the device builder
  has the same aid, `build_options_t::poison`, `state_build.hpp:80-82`).
- The comparison with a `std::vector` exists so that the test lines that compare a state array
  with a vector literal compile unchanged (about 49 lines, the code reader, 1.7).

What changes type: the members of `line_store_t`, of `activity_t` and the row and column arrays
of `state_t` (`state.hpp:62-70, 86-93, 266-300`). What does not: `model_t` (the caller's input
and the reduced model), the work lists and their masks, `lane_scratch`, the postsolve stack. The
uses of vector members on state arrays are in three files only: `state_build.cpp`,
`state_storage.cpp` (`resize_lines`, `truncate`, the temporary column store of `rebuild` that is
moved in at line 341) and `state_ops.cpp:179-181` (my grep over `G/src` and `G/include`); the
hasher takes an array as its length and its elements (`hash.cpp:49-56`) and gets the same
overload for `array_t`, which gives the same hash.

`state_t` gets a reference to its resource and two more constructors:

```cpp
// Arrays of a state that something else than the host constructor filled: the device build.
// A group that is left empty is derived by the host constructor that takes them.
struct built_arrays_t {
  explicit built_arrays_t(memory_resource_t& memory);
  // Group 1, the column store: all six or none.
  array_t<int64_t> csc_start;   // C
  array_t<int32_t> csc_size;    // C
  array_t<int32_t> csc_index;   // N
  array_t<double> csc_value;    // N
  array_t<int64_t> csc_twin;    // N
  array_t<int64_t> csr_twin;    // N
  // Group 2, the locks: both or none.
  array_t<int32_t> down_locks;  // C
  array_t<int32_t> up_locks;    // C
  // Group 3.
  array_t<int32_t> row_singletons;  // R
  // Group 4, both activities on the bounds of the model: all twelve or none.
  activity_t min_act;
  activity_t max_act;
};

struct state_t {
  // As today; the arrays are on plain_host_memory().
  state_t(const model_t& model, const tolerances_t& tolerances);
  // The same build on memory of `memory`.
  state_t(const model_t& model, const tolerances_t& tolerances, memory_resource_t& memory);
  // Takes the groups of `built` that are filled (a move of blocks: no copy, no fill) and
  // derives everything else as the constructor above does. `built` must be on `memory`.
  state_t(const model_t& model,
          const tolerances_t& tolerances,
          memory_resource_t& memory,
          built_arrays_t&& built);
  ...
};
```

Requirements:

- The three constructors give states that are equal array by array for the same model
  (final.json:229, first clause). The third asserts the size of every array it takes.
- The host fold functions of `state_build.cpp` (`fold_light_row`, `fold_heavy_row`,
  `store_row_activity`) are not touched and get no second caller that changes their inlining
  (AM-70 (b), PLAN:857, written for M4 and M5; the same care is taken here, open decision 9.12).
- The groups exist so that a task can land with the device building a part and the host the
  rest, and each part can be attacked on its own (mine).

### 3.3 The memory of the device image: the pinned path and the managed path

New header `G/device/include/gprs/device/memory.hpp`. It follows the pair `host_access(range,
mode)` and `release` of the design (DESIGN:437; PLAN:135).

```cpp
namespace gprs {
namespace device {

// An array of the device image that the host can reach.
struct shared_array_t {
  void* host   = nullptr;  // memory of host_arrays(): what the state holds
  void* device = nullptr;  // what kernels read and write; the same address on the managed path
  size_t bytes = 0;
};

enum class access_t : uint8_t { read = 1, write = 2, read_write = 3 };

// The memory of the device image on one memory path. Owned by the context.
class image_memory_t {
 public:
  virtual ~image_memory_t() = default;
  virtual memory_path_t path() const = 0;  // pinned or managed, never automatic

  // Device memory that the host never reads: uploaded inputs, sort buffers, flags, the list of
  // rows by class. nullptr when the device has not the memory.
  virtual void* allocate_device(size_t bytes) = 0;
  virtual void free_device(void* block, size_t bytes) noexcept = 0;

  // The resource of the host arrays of a state on this path.
  //   pinned:  plain_host_memory(), huge_page_host_memory(), or page-locked host memory
  //            (cudaHostAlloc), as `options` says;
  //   managed: managed memory (cudaMallocManaged) with the hints of the plan.
  virtual memory_resource_t& host_arrays(const state_options_t& options) = 0;

  // Gives a.device for a.host. pinned: a block of allocate_device(). managed: a.host itself.
  // False when the device has not the memory.
  virtual bool attach(shared_array_t& a) = 0;
  // The host is about to touch a.host; valid after the stream is synchronised.
  //   pinned:  read copies device to host; write copies nothing;
  //   managed: no copy (the block is one); the wait is the caller's stream synchronisation.
  virtual void host_access(void* stream, const shared_array_t& a, access_t mode) = 0;
  // The host is done; the device may touch a.device again.
  //   pinned:  write and read_write copy host to device; managed: nothing.
  virtual void release(void* stream, const shared_array_t& a, access_t mode) = 0;
  // Gives a.device back. pinned: frees the device block. managed: nothing.
  virtual void detach(shared_array_t& a) noexcept = 0;

  virtual size_t device_bytes_now() const = 0;
  virtual size_t device_bytes_peak() const = 0;
};

}  // namespace device
}  // namespace gprs
```

(`stream` is a `cudaStream_t`; the public header keeps CUDA types out, as the existing header
does, so that the test and the bench compile as plain C++.)

Requirements:

- The pinned path, the x86 path of the plan (PLAN:124, 135): outputs are device memory; the host
  array is filled by one copy from the device into memory that nobody wrote before; the device
  block is freed after the copy. Which host memory backs the host arrays on this path is a
  switch that M2 measures: pageable, pageable with huge pages, or page-locked (open decision
  9.14). A failed page-locked allocation must not abort as `cudaHostAlloc` failures do today
  (`state_build.cu:739, 745`): it makes the build return false (section 3.8).
- The managed path: "the same arrays in one managed slab with preferred location GPU and
  accessed-by host; host_access waits for the stream and returns the array itself; cudaMalloc
  memory is used for nothing the host must read" (PLAN:135). The host arrays of the state are
  managed memory, the kernels write them in place, nothing is downloaded. It "is functional only
  until a node is measured and is tested on x86 by forcing managed memory" (PLAN:135; AM-31).
  Proposed: one managed allocation per array in M2; one slab with a 2 MiB alignment is the form
  of the finished engine and needs the size plan of M6 (section 8).
- Room for a unified-memory path later without a change of the kernels (the owner: "consider
  Grace Hopper low-latency unified memory workloads", HISTORY:97-98 as the M0 reader quotes it).
  It is kept by four rules: (1) a kernel takes pointers and lengths and never an owner of memory;
  (2) every array is asked from `image_memory_t` either as device-only or as shared, and only the
  shared kind differs between paths; (3) the host touches a shared array only between
  `host_access` and `release`; (4) hints, alignment, prefetch and copies live inside the
  implementation of `image_memory_t`, and no kernel and no rule names them. A third path is then
  one more implementation of this class and one more value of `memory_path_t`.
- `automatic` resolves by one device attribute, direct managed-memory access from the host
  (`cudaDevAttrDirectManagedMemAccessFromHost`; DESIGN:447-448). It can change time only, because
  both paths give the same bits (PLAN:124; final.json:571).
- In M2 the build uses `attach`, the kernels, `host_access(read)` and `detach`. `release` and the
  write modes are implemented and covered by one round-trip test, so that M6 does not change the
  interface (mine: DESIGN:437 names the pair; the unused half is a few lines).
- No RMM class is used in M2; the memory comes from the CUDA runtime (open decision 9.18).

### 3.4 The device context

New header `G/device/include/gprs/device/context.hpp`; the stream, the handles and the memory
tracker move out of the private `session_t` of `state_build.cu:132-147`.

```cpp
namespace gprs {
namespace device {

struct context_options_t {
  int device = -1;  // CUDA device ordinal; -1: the current device of the calling thread
};

struct context_info_t {
  std::string gpu_name;
  size_t gpu_memory_bytes    = 0;
  int cuda_runtime_version   = 0;
  int cub_version            = 0;
  bool direct_managed_access = false;  // the attribute that `automatic` reads
  double context_seconds     = 0;      // first CUDA call to a usable stream
  double warm_up_seconds     = 0;      // 0 until warm_up() ran
  bool self_test_ran         = false;  // AM-44 (d); false until M1's self-test is called here
};

// Everything of the device that outlives one call: the stream, library handles (made at their
// first use), the memory of both paths. One call at a time. Not copyable.
class context_t {
 public:
  explicit context_t(const context_options_t& options = context_options_t());
  ~context_t();
  context_t(const context_t&)            = delete;
  context_t& operator=(const context_t&) = delete;

  const context_info_t& info() const;
  // pinned or managed for a value of the option; automatic by the device attribute.
  memory_path_t resolve(memory_path_t path) const;
  image_memory_t& memory(memory_path_t path);
  // One state build of a small fixed model that takes every kernel and library call of the
  // build, on both memory paths, so that the next call is a warm call. Returns its seconds.
  double warm_up();

 private:
  struct impl_t;
  impl_t* impl;
};

}  // namespace device
}  // namespace gprs
```

Requirements:

- The context is an object a caller can own and hand in, not a hidden global (final.json:278,
  M12: "the context and pools owned by the caller").
- Its creation seconds are reported apart and are in no other figure (PLAN:148, 482). The stored
  figure is a median of 0.64 s per process on a machine without a name (the M0 reader, 2.5).
- The self-test of the arithmetic "runs at the first host call and at device context creation and
  fails hard"; M1 puts the call into both libraries (AM-44 (d), PLAN:519). The constructor of the
  context has the call site; until M1's self-test is in the tree it calls an empty function and
  `self_test_ran` is false (open decision 9.6).
- The cuSPARSE handle is made at the first use of the cuSPARSE transpose, which is a benchmarked
  variant and not the default (AM-36, PLAN:427), so a context costs no cuSPARSE time by itself
  (mine: today the builder makes it in its constructor, `state_build.cu:677-680`).
- Every CUDA error other than a failed allocation still ends the process with a message, as
  today (`state_build.cu:32-58`). M2 does not change that; a failed allocation is section 3.8.

### 3.5 The size switch and the other options of the state build

Proposed: one small struct of options, declared above `options_t` in
`G/include/gprs/presolve.hpp`, and one member of that type directly after `tolerances_t tol;`
(line 171). The place is chosen because both repair branches change the end of `options_t` and
`choices_in_range` (the code reader, 5.2), and M2 is rebased over them.

```cpp
namespace gprs {

// Who builds the state at the start of a call.
enum class state_build_t : uint8_t { automatic = 0, host = 1, device = 2 };
// The memory of the device image and of the host arrays of the state.
enum class memory_path_t : uint8_t { automatic = 0, pinned = 1, managed = 2 };
// What backs the host arrays on the pinned path.
enum class host_arrays_t : uint8_t { pageable = 0, locked = 1 };
// What a call does when the device cannot build the state.
enum class device_failure_t : uint8_t { host = 0, error = 1 };

// Time only: every value gives the same result bits. Nothing here is read from the machine
// except by memory_path = automatic, which reads one device attribute.
struct state_options_t {
  state_build_t state_build          = state_build_t::automatic;
  int64_t state_build_min_nnz        = 1300000;
  memory_path_t memory_path          = memory_path_t::automatic;
  host_arrays_t host_arrays          = host_arrays_t::pageable;
  bool huge_pages                    = false;
  device_failure_t on_device_failure = device_failure_t::host;
  int64_t byte_budget                = 0;  // device bytes a state build may take; 0: no budget
};

}  // namespace gprs
```

The size switch is `state_build` with its number `state_build_min_nnz`:

| Position | Meaning | Use |
|---|---|---|
| `automatic` (default) | The device builds the state when a device is given to the call and the model has at least `state_build_min_nnz` input nonzeros; otherwise the host does. | the shipped behaviour; the time clauses of the gate |
| `host` | The host builds the state of every model. | the off position; a build without CUDA behaves so in every position |
| `device` | The device builds the state of every model. A call without a device is refused (the tool ends with a usage error). | "with the device build forced" of the gate |

Requirements:

- The default threshold is 1.3e6 input nonzeros "until the warm crossover is measured"
  (final.json:7); the gate measures the crossover and M2 sets the provisional default from it
  (section 6.4). The value is a count of input nonzeros and a setting: "Nothing is read from the
  machine" (PLAN:107).
- The switch is not `device_min_nnz`. That value belongs to the finished hybrid rule, stays at
  100,000 and may not exceed 200,000 without the owner's consent (AM-59, PLAN:677; criterion 2,
  PLAN:170). The switch of M2 decides only who builds the state while the engine runs on the
  host, and ends when M6 lets the device own the state (open decision 9.1).
- `huge_pages` also works without a device: it selects `huge_page_host_memory()` for a host
  build (PLAN:135: "The host arrays of every path come from the presolve's memory resource").
- The switches change time only (PLAN:186 lists the executor, the memory path, huge pages, the
  byte budget and the behaviour after a failed allocation as time-only switches). They are not
  added to the random option draw of the campaign tools in M2, because those tools link no
  device; M6 adds the draw with the executor (PLAN:107: "tested by forcing each value low and
  high and by drawing them at random").

Tool flags, parsed in a new header `G/tools/state_flags.hpp` and not in `option_flags.hpp`, which
both repair branches extend: `--state-build auto|host|device`, `--state-build-min-nnz <n>`,
`--memory-path auto|pinned|managed`, `--host-arrays pageable|locked`, `--huge-pages`,
`--on-device-failure host|error`, `--byte-budget <bytes>`; in the device tool also `--warm <n>`
(untimed warm-up calls before the timed call, default 1) and, in both tools, `--phase-hashes`
(section 6.3).

### 3.6 How the engine reaches the device build

The driver constructs the state itself (`G/src/presolve.cpp:582`), and the host library cannot
call the device library. Proposed: a hook in the host library that the device library fills
(open decision 9.16 has the alternative, an entry point in the device library).

New header `G/include/gprs/state_source.hpp`:

```cpp
namespace gprs {

// Something that can build arrays of a state for presolve(): the device.
class state_source_t {
 public:
  virtual ~state_source_t() = default;
  // The resource of the host arrays of this call's state, for these options.
  virtual memory_resource_t& host_arrays(const state_options_t& options) = 0;
  // Fills `out` (on host_arrays(options)) from the model on its bounds as given.
  // False: nothing was built, `out` is empty and report.fallback says why.
  virtual bool build(const model_t& model,
                     const options_t& options,
                     built_arrays_t& out,
                     state_build_report_t& report) = 0;
};

// As presolve(model, options), with the state built by `source` where the size switch says so.
// source == nullptr is presolve(model, options).
result_t presolve(const model_t& model, const options_t& options, state_source_t* source);

}  // namespace gprs
```

In the device library (`G/device/include/gprs/device/state_build.hpp`):

```cpp
namespace gprs {
namespace device {

// Kernel variants and test aids. The engine uses the defaults (section 4.9).
struct build_variants_t {
  transpose_t transpose     = transpose_t::radix_sort;
  fold_counts_t fold_counts = fold_counts_t::atomic_when_nonzero;  // or tree
  light_rows_t light_rows   = light_rows_t::lane_groups;           // or one_thread
  singletons_t singletons   = singletons_t::column_map;            // or in_fold
  lock_adds_t lock_adds     = lock_adds_t::always;                 // or when_nonzero
  bool wide_positions       = false;
  bool poison               = false;
  fault_t fault             = fault_t::none;
};

// The device state build. From the model on its bounds as given it fills, with the bits of
// state_t(model, tol): csc.start, csc.size, csc.index, csc.value, csc.twin, csr.twin, both lock
// arrays, row_singletons and the twelve activity arrays. `out` is on
// context.memory(path).host_arrays(options); its arrays come back sized without a zero fill.
// False when the byte budget is exceeded or the device or the host resource has not the
// memory: nothing stays allocated on the device, `out` is empty, report.fallback says why.
bool build_state(context_t& context,
                 const model_t& model,
                 const tolerances_t& tol,
                 const state_options_t& options,
                 const build_variants_t& variants,
                 built_arrays_t& out,
                 state_build_report_t& report);

// The hook for presolve().
class state_source_t final : public gprs::state_source_t {
 public:
  explicit state_source_t(context_t& context, const build_variants_t& variants = {});
  memory_resource_t& host_arrays(const state_options_t& options) override;
  bool build(const model_t& model,
             const options_t& options,
             built_arrays_t& out,
             state_build_report_t& report) override;
};

// gprs::presolve(model, options, &source) with a source of this context.
result_t presolve(context_t& context, const model_t& model, const options_t& options);

}  // namespace device
}  // namespace gprs
```

What `presolve(model, options, source)` does at the place of today's line 582, in this order:

1. It picks the side: the device when `source` is not null and (`state_build` is `device`, or it
   is `automatic` and `model.nnz() >= state_build_min_nnz`); otherwise the host.
2. Host side: `state_t(model, tol, memory)` with `memory` = `huge_page_host_memory()` when
   `huge_pages` is set, otherwise `plain_host_memory()`.
3. Device side: `built_arrays_t built(source->host_arrays(options.state))`, then
   `source->build(...)`. On true: `state_t(model, tol, memory, std::move(built))`. On false:
   section 3.8.
4. `result.seconds_state` is taken as today, after the state exists (`presolve.cpp:583`), and the
   engine runs on the state as today. The start step is not touched (final.json:16).

The existing class `state_builder_t` of the device header and its `build_options_t` are replaced
by `context_t`, `build_state` and `build_variants_t`; the bench and the test move to them.

### 3.7 The overhead columns

`result_t` gets one member next to `seconds_state` (`presolve.hpp:524`):

```cpp
enum class built_by_t : uint8_t { host = 0, device = 1, host_after_device = 2 };
enum class fallback_t : uint8_t { none = 0, byte_budget = 1, device_memory = 2, host_memory = 3 };

struct state_build_report_t {
  built_by_t built_by = built_by_t::host;
  fallback_t fallback = fallback_t::none;
  // Parts of result_t::seconds_state; all 0 when the host built the state.
  double seconds_upload   = 0.;  // the model's arrays to the device
  double seconds_device   = 0.;  // device allocation, kernels, library calls, free
  double seconds_download = 0.;  // device arrays to host memory
  double seconds_landing  = 0.;  // creating the host arrays and moving them into the state
  int64_t bytes_uploaded    = 0;
  int64_t bytes_downloaded  = 0;
  int64_t device_bytes_peak = 0;
  int64_t host_bytes        = 0;  // bytes of the host arrays the device path created
  int64_t huge_bytes_asked  = 0;
  memory_path_t memory_path = memory_path_t::automatic;  // the resolved path of a device build
};
```

Definitions (final.json:228 names the four columns; PLAN:148 and AM-61 at PLAN:691 name upload,
landing and first touch as figures of their own; the owner's A9, DESIGN:154-157, asks for the
overheads with every run):

- Upload: from the first `cudaMemcpyAsync` of an input to the stream being idle after the last.
- Device seconds: allocation of device memory, every kernel and library call of the build, and
  the freeing of device memory; the stream is idle at its end.
- Download: from the first copy of an output to the stream being idle after the last. On the
  pinned path this holds the page faults that the copy causes in host memory nobody touched
  before; the clock cannot separate them from the copy (stored: a download into untouched memory
  took 4.146 s against 3.492 s into sized vectors on waipa, the M0 reader, 1.3). On the managed
  path it is the wait for the stream and, if the variant is on, the prefetch to the host.
- Landing: the host seconds of creating the host arrays of the device-built groups (allocation,
  page locking where the arrays are page-locked, a pre-fault where that variant is on) and of
  moving them into the state.
- What is left of `seconds_state` after the four is the host part of a device build: the record
  stack, the copies of the input, the constants and the lists. The tools print it as
  `state_host`.
- The seconds of the context and of the warm-up are not in `seconds` at all; the device tool
  prints them once per process (PLAN:148 "context creation apart").

Where they are reported:

- The JSON report of the tool: four more keys inside `"seconds_outside_rules"`
  (`"state_upload"`, `"state_device"`, `"state_download"`, `"state_landing"`), and one new object
  `"state_build"` with `built_by`, `fallback`, the byte counts, the resolved memory path, the
  host array kind, `huge_pages`, the values of the size switch, and in the device tool
  `context_seconds`, `warm_up_seconds`, the GPU name and the library versions. Keys inside
  `"seconds_outside_rules"` reach the runner's summary without an edit of `run_engine.py`
  (`run_engine.py:214-215`), which avoids the key list that a repair branch also extends.
- `G/analysis/overheads.py` and `G/analysis/stage1c_time.py`: a second tuple of the four names,
  printed and written as the columns `state_upload_seconds`, `state_device_seconds`,
  `state_download_seconds`, `state_landing_seconds` of `G/results/stage1/overheads.csv`. They are
  parts of `state_seconds` and are not added to the overhead sum a second time (`overheads.py:40`
  sums the tuple `PARTS`).

### 3.8 When the device cannot build the state

The plan: "when plan_memory(rows, columns, nonzeros, options) exceeds the byte budget, the whole
call runs on the host. After a failed device allocation the call runs on the host with a logged
warning (a switch makes it an error)" (H7, PLAN:116; switches `byte_budget` and
`on_device_failure = host | error`, final.json:581-583). The register says the opposite for the
engine as a whole, "a failed allocation is a hard error" (AS-288), and the owner's answer is open
(D7, PLAN:785). Proposed for M2 (open decisions 9.9 and 9.10):

```cpp
namespace gprs {
namespace device {

struct state_build_bytes_t {
  size_t uploaded = 0;  // inputs on the device
  size_t outputs  = 0;  // device blocks of the outputs (0 on the managed path)
  size_t scratch  = 0;  // sort buffers and the other temporaries at their peak
  size_t peak     = 0;  // largest sum during the build
  size_t host     = 0;  // host arrays of the device-built groups
};

// A function of the sizes and the options only: nothing is read from the machine.
state_build_bytes_t state_build_bytes(int32_t nrows,
                                      int32_t ncols,
                                      int64_t nnz,
                                      memory_path_t path,
                                      const build_variants_t& variants);

}  // namespace device
}  // namespace gprs
```

- Before the first allocation `build_state` computes `state_build_bytes(...)` from the layout
  table. When `byte_budget` is not 0 and `peak` exceeds it, the build returns false with
  `fallback_t::byte_budget` and touches no device memory ("Sizes are planned from the model
  before the first allocation", PLAN:132). This is the size plan of M2's own arrays only; the
  `plan_memory` of the whole engine, with the uploaded input kept for the output, the reduced
  model, the records and the reserve of the column store (AM-29, PLAN:375; AM-57, PLAN:665), is
  M6's.
- When a device allocation fails, the build frees what it holds and returns false with
  `fallback_t::device_memory`, as the existing builder does (`state_build.cu:844-850`). When the
  host resource of the path refuses a block (a page-locked or a managed allocation), it returns
  false with `fallback_t::host_memory`.
- After a false: with `on_device_failure = host` (default) `presolve` builds the state on the
  host on `plain_host_memory()` or `huge_page_host_memory()`, sets `built_by =
  host_after_device`, and goes on. The host library has no logger (my grep: its only output is
  the assertion message), so the "logged warning" is the field of the report, and the tools print
  one warning line to standard error for it. With `on_device_failure = error` `presolve` returns
  at once with `status_t::failed` and the report filled; the tool ends with exit code 3. (`failed`
  is today "an assertion in this project and is never returned", `presolve.hpp:440`; its comment
  gets the new case.)
- The result bits do not depend on which side built the state, so the fallback changes time only
  (PLAN:186).
- The test: `state_build_bytes(...).peak` is at least the measured `device_bytes_peak` of every
  build of the unit test and of the gate (mine: a size function that undercounts makes the budget
  worthless).

---

## 4. The kernels

Rules that hold for every kernel of the build:

- No floating-point atomic anywhere (PLAN:67; DESIGN:554-558; the
  owner: "Use reductions instead of atomics if needed"). Integer atomics are allowed where the
  sum does not depend on order (DESIGN:557-558). No library reduction of a floating-point sum
  (PLAN:124); `thrust::reduce` and `cub::DeviceReduce::Sum` of doubles are repeatable but never
  the host loop's bits (measured in M0, the M0 reader, 3.1).
- Contraction is off on every source that includes an engine header: `--fmad=false` for nvcc and
  `-ffp-contract=off` for the host compiler, for a CUDA source written as
  `-Xcompiler=-ffp-contract=off` (AM-44 (a), PLAN:516). The only fused multiply-add of the fold is
  the explicit one of `two_prod` (`numerics.hpp:57-62`).
- No stored double is a NaN, and a comparison of arrays fails on a NaN (AM-45, PLAN:526). A
  well-formed model has no NaN (`state_build.cpp:34-44`), so a NaN in a built array is a defect.
  No maximum of two zeros of unknown sign through `fmax` (AM-45): the fold uses the written
  comparison of the host, and its operands are never -0 (section 4.6).
- A kernel takes pointers and lengths (section 3.3).
- Every kernel variant is benchmarked before it replaces the current one, and the tests use MIP
  variable types (the review rules of cuOpt PR 2372, PLAN:147; DESIGN:530-550). Section 4.9 and
  4.10 say how.

How every array is tested against the host, bit by bit. Three levels, the same for all kernels:

1. The unit test of the device project builds each of its small models on the device (both
   memory paths, every variant, poisoned outputs) and compares every device-built array with the
   array of `state_t(model, tol)` by `memcmp` (today `reference.hpp:101-144` does this for eight
   arrays; it grows to 21). A planted fault per group must be reported in the arrays it touches
   and in no other (today `fault_t::reverse_column` and `drop_lock`, `state_build.hpp:49-57`).
2. The comparison tool of section 6.2 does the same for whole states on the 240, the 40 and the
   hand-made models: all arrays of the state, also the ones the host fills.
3. The phase hashes of a whole presolve with the device forced equal those of the base engine
   (section 6.3). The state hash covers every state array with the lists (`hash.cpp:137-180`), so
   this is a second check through the whole call.

### 4.1 Upload (exists; two more arrays)

`cudaMemcpyAsync` from the model's vectors into device blocks, on the context's stream (the
function `upload` of `state_build.cu`, which starts at line 543). New: `col_lower` and `col_upper`. No arithmetic. The pinned staging
transfers of the existing code (`transfer_t::pinned`, `pinned_chunked`) did not pay in the stored
runs (waipa 4.08 s against 3.51 s pageable, the code reader, 2.10); they stay variants of the
bench and are not in the engine path.

### 4.2 Column counts and column starts (exist)

- `column_counts_kernel` (`state_build.cu:247-251`): one integer `atomicAdd` per entry on the
  count of its column. Independent of thread timing because integer addition is associative and
  commutative.
- `cub::DeviceScan::ExclusiveScan` over the counts gives `csc_start` (`state_build.cu:458-461`):
  a library scan of integers.
- Outputs: `csc_size`, `csc_start`. Inputs: `col`, N, C.

### 4.3 Transpose with both twin arrays (exists)

- The entry positions 0, 1, 2, ... are sorted by column with `cub::DeviceRadixSort::SortPairs`,
  which is documented as stable (`state_build.cu:474-477`; `state_build.hpp:30`). A stable sort
  of ascending positions by column is the sort on the unique key (column, position), so the
  result does not depend on thread timing and the entries of a column come out in increasing
  position, which is increasing row (PLAN:124: "sorts on unique integer keys").
- `entry_rows_kernel` gives the row of every entry (`:213-226`); `gather_kernel` writes
  `csc_index`, `csc_value`, `csc_twin` and `csr_twin` from the permutation (`:264-282`). Both are
  maps: every thread writes its own elements.
- Variants that stay in the bench and the test and are not the engine's: `cusparseCsr2cscEx2`
  (its order inside a column is only observed, AM-36 at PLAN:427) and the scatter with a cursor
  per column followed by a sort inside each column (`:253-261, 485-497`), whose intermediate
  order depends on thread timing until the sort. The engine path takes the radix sort only.
- Bit-equal to the host in 3,856 of 3,856 stored warm builds and 1,680 of 1,680 stored cold
  builds (the code reader, 2.10).

### 4.4 Locks (exist; one variant added)

- `finite_sides_kernel` gives two bits per row (`:312-319`); `locks_kernel` lets a thread own 32
  slots of the column store, sum its locks locally and add them to the column with an integer
  `atomicAdd` when it leaves the column and at its end (`:323-355`). Integer sums: independent
  of order.
- The kernel adds also when its local sum is zero (`:340-341, 353-354`). The review rule "one
  integer atomic only if its local count is nonzero" is worded for the counts of infinite terms
  (DESIGN:540-541), and the pattern is the same. Proposed variant `lock_adds_t::when_nonzero`,
  benchmarked against the current kernel; it replaces it only if it is not slower (mine: the same
  rule applied to the same pattern; it changes no bit).

### 4.5 Singleton counts of rows (new)

`row_singletons[r]` is the number of columns of size 1 whose entry lies in row r (section 2.1).
Inputs after the transpose: `csc_size`, `csc_start`, `csc_index`. Two forms give the same
integers:

- `singletons_t::column_map`, the form of the plan ("singleton counts of rows by a map over
  columns", final.json:8): the output is zeroed; a thread per column tests `csc_size[j] == 1` and
  then adds 1 to `row_singletons[csc_index[csc_start[j]]]` with an integer `atomicAdd`. Only
  columns of size 1 make an atomic. Independent of order: an integer sum.
- `singletons_t::in_fold`: the fold of section 4.6 already visits every entry of a row; each
  thread also counts its entries whose column has `csc_size == 1`, and the count goes with the
  other integer counts of the fold. No write to shared memory outside the row's own group.

Both are built and benchmarked; the default is `column_map` unless `in_fold` is faster (PLAN:147).
Test: the three levels above; the unit models need rows with zero, one and many singleton columns,
a fixed singleton column (lower == upper, which still counts) and an empty column (size 0, which
does not).

### 4.6 The fold of both activities in lane order (new)

What the host does, and what the device has to reproduce in every bit
(`G/include/gprs/numerics.hpp:154-170`; `G/src/state_build.cpp:75-242`):

- The n entries of a row, in storage order, are dealt to `activity_lanes(n)` lanes, entry k to
  lane k mod lanes. The lane count is 1 for n up to 2, then the smallest power of two with
  2 * lanes >= n up to n = 64, and 256 for every row above 64 entries (`numerics.hpp:159-170`).
- Per entry with coefficient a in column j, for each of the two sides: the bound is `a > 0 ?
  lower : upper` for the minimum and the other way for the maximum (`numerics.hpp:126-134`). The
  term is infinite when `!(fabs(a * bound) <= tol.infinite_term)` (`numerics.hpp:120-123`). An
  infinite term adds 1 to the count of the side and its row-store slot to the slot sum, and
  enters its lane as `a * 0` (`state_build.cpp:83-86`). Every term is added to its lane with
  `dd_add_product` (`numerics.hpp:83-90`): the product and its exact error by one explicit fused
  multiply-add, the sum and its exact error by `two_sum`, both errors collected in `lo`. The
  first term of a lane is written by the host as `hi = 0 + product`, `lo = 0 + error`, which is
  `dd_add_product` on (+0, +0) with the zeros taken out (`state_build.cpp:68-74, 87-90`).
- `max_term` of a side is the maximum of `fabs(a * finite bound)` over its entries, with the
  written comparison `m > max ? m : max` (`state_build.cpp:94-95`). `updates` is the number of
  finite terms (`:96, 223`).
- The lanes are merged by the fixed tree: `for (off = lanes / 2; off > 0; off /= 2) lane[l] =
  dd_add(lane[l], lane[l + off])` for l < off (`numerics.hpp:157`; `state_build.cpp:115-125`).
  The host leaves out merges with lanes that hold no term, because such a merge changes no bit
  (`state_build.cpp:116-118`).
- The fold is on the bounds of the model as given. The start step, which rounds integer bounds
  and fixes columns, runs afterwards on the host and updates activities term by term
  (final.json:16, 372; `presolve.cpp:462-479`).

What "lane order" fixes: which entry belongs to which lane, the order of the terms inside a lane
(ascending k), the form of the first term and of an infinite term, the lane count as a function
of n, and the merge tree. It does not fix which thread computes a lane or when: lanes are
independent until the tree, and the tree has one shape. That is why the result does not depend on
thread timing: there is no atomic and no library reduction in the floating-point part, only one
thread per lane and a tree of fixed shape. Measured in M0: this fold on a device differs from the
engine's activities on 0 of 38,731,171 rows per pass and variant, and on 0 of 3,040 generated
rows up to 100,000 entries (PLAN:474; the M0 reader, 3.1).

Where compensated sums are needed for the host's bits: in `hi` and `lo` of both sides and nowhere
else in the build. Every lane is a compensated accumulator and every merge is `dd_add`. The other
ten arrays are integer sums and one maximum.

The device form (the form of the M0 prototype, `m0_kernels.cu:499-622` on
`origin/m0/device-kernels`; PLAN:88, PLAN:132, final.json:8):

- Rows up to 64 entries ("light rows", six classes by lane count 1, 2, 4, 8, 16, 32): a row is
  folded by a group of `lanes` neighbouring threads of one warp. Thread l of the group adds entry
  l and, if it exists, entry l + lanes; the tree runs over warp shuffles; thread 0 writes the
  row's outputs. One launch covers the six classes. Variant `light_rows_t::one_thread`: one
  thread per row with its lanes in registers (measured in M0 as slower in every length class, the
  M0 reader, 1.5; it is the variant the default is benchmarked against).
- Rows above 64 entries ("heavy rows"): one block of 256 threads per row, thread l is lane l and
  adds the entries l, l + 256, l + 512, ...; the lanes go to shared memory and the tree is walked
  by the block, one level between two barriers. All 256 lanes are merged, also the empty ones of
  a row below 256 entries; an empty lane is (+0, +0) and its merge changes no bit, as the host's
  comment says and M0 measured.
- Rows above 8,192 entries are folded by the same block kernel in M2: this is today's order
  (`long_row_order` in its old position, PLAN:473, 565). It costs 1.3 to 2.5 ns per entry, 9.48
  ms for the row of 3,732,481 entries of neos-4332810-sesia (PLAN:566). The chunk form is M3's
  and changes stored words (open decision 9.3).
- The scheduling: the kernels need the rows by length class. A map gives the class of every row
  (0 to 5 for the light classes, 6 for heavy rows) from `row_start`; a stable sort of the row
  indices by class gives the list and seven class boundaries (measured in M0: 29 microseconds +
  0.0108 ns per line, the M0 reader, 1.5). The list is a temporary of the build. Its order
  cannot change a result, because every row writes only its own outputs. The persistent
  scheduling lists of the device state are M6's (PLAN:132: made "after a build, a rebuild or a
  column merge"; open decision 9.8).
- The value functions come from `numerics.hpp` (`two_prod`, `dd_add_product`, `dd_add`,
  `is_infinite_term`, `min_activity_bound`, `max_activity_bound`, `activity_lanes`, the two lane
  constants). They need the host-and-device macro, which is on `origin/m0/bits` and not at the
  head (the M0 reader, 3.1; open decision 9.20). One term of one side is a small function of
  values in a device header, taken from `fold_term` of `device/test/bits_fold.hpp` on that
  branch, with the slot in the place of the rank.
- The composition (which entry to which lane, the tree) is then written twice, in
  `state_build.cpp` for the host and in the kernel for the device, and the two are tied by the
  bit comparisons. M2 does not rewrite the host fold: M3 writes the fold "into the fold of
  numerics.hpp as one function for both executors, before the host fold is fixed" (AM-49,
  PLAN:565), and a change of the host's hot fold functions would risk the host's seconds
  (AM-70 (b), PLAN:857).

The integer outputs and the maximum:

- `inf_count` (int32, exact) and `inf_slot` (int64 sum of slots; the slot of entry k of row r is
  `row_start[r] + k` at the build) per side. Proposed default `fold_counts_t::
  atomic_when_nonzero`, the form the review of PR 2372 asks for (PLAN:147: "counted in the scan
  with one integer atomic only when nonzero"): in the block kernel every thread counts during its
  one scan and makes one integer `atomicAdd` per side on a counter of the block, and one on the
  slot sum, only when its own count is not zero; thread 0 writes the outputs after the barrier
  (the form of `fold_block_atomic_kernel`, `m0_kernels.cu:622-680`). In a lane group of a warp
  the counts go through the same shuffle tree as the sums ("the thread group that owns the row
  reduces", AM-16, PLAN:301). Variant `fold_counts_t::tree`: the block kernel also takes the
  counts through its tree. Measured in M0 for rows of 65 to 8,192 entries: 10.5 microseconds +
  0.0105 ns per nonzero with the atomic against 12.8 + 0.0160 through the tree (the M0 reader,
  1.5). Both forms are integer sums: independent of order.
- The type is int32 in M2, not uint16: the gate compares today's `inf_count`, and "the count
  type follows the activities switch: exact int32 counts in the position incremental" (AM-16,
  PLAN:301). The counts stay in arrays of their own, separate from `hi` and `lo`, as the review
  rule asks. The two uint16 arrays capped at 2 and the rank of the single infinite entry belong
  to the state without history (M3 on the host, M6 on the device; open decision 9.2).
- `updates` = n minus the count of infinite terms of the side, written by the thread that writes
  the row. It equals the host's count of finite terms.
- `max_term`: a maximum over the lanes with the host's written comparison, taken through the
  tree. It does not depend on order: every operand is `fabs` of a finite product, so it is
  finite, not a NaN and never -0, and the maximum of such values is one value whatever the
  order.

Tests of the fold, beside the three levels above (PLAN:147 "tests with MIP variable types";
AM-16 "New step-equality cases: 65,535, 65,536 and 65,537 infinite terms", PLAN:301):

- Column types: continuous, integer and binary columns in every model of the unit test (today
  every model has continuous columns with bounds [0, 1] only, `state_build_test.cpp:68-75`).
- Bounds: finite, minus and plus infinity on either side, lower == upper, lower > upper (the
  model contract allows it, `state.hpp:22`), zero bounds with coefficients of both signs, bounds
  that make |a * bound| just below, exactly at and just above `tol.infinite_term`.
- Row lengths at every border of the lane count and of the kernels: 0, 1, 2, 3, 4, 5, 8, 9, 16,
  17, 32, 33, 64, 65, 255, 256, 257, 8,192, 8,193, 20,000, and one row above 65,536 entries.
- Counts of infinite terms of 0, 1, 2, 65,535, 65,536 and 65,537 in one row, on each side.
- Coefficients of extreme magnitude and rows whose terms cancel, so that `lo` carries the value.
- A planted fault `fault_t::fold_merge_order` (the lanes merged one after the other instead of
  by the tree, the wrong fold of the M0 bit test, `bits_fold.hpp`) must be reported in the four
  arrays `hi` and `lo` of both sides and in no other.
- Every model through both memory paths and every variant of section 4.9.

### 4.7 Landing

On the pinned path `host_access(read)` issues one `cudaMemcpyAsync` per output into the host
array, which `resize_for_overwrite` sized without writing it; the arrays of `csc_start` and
`csc_size` land C of their C + 1 elements. On the managed path nothing is copied. Then the arrays
are moved into the state by the constructor of section 3.2. No arithmetic; the bits are the
device's.

Variants that M2 measures before it fixes the default (stored figures say that an untouched
pageable destination alone does not pay, section 3.7): pageable; pageable with huge pages;
page-locked; and on the managed path with and without a prefetch to the host
(`cudaMemPrefetchAsync` before the host's first read).

### 4.8 What the device does not compute in M2

The copies of the input, the constants, the derived per-line sizes and the work lists are written
by the host (section 2.1). Section 8.2 gives the reason and the plan place for each.

### 4.9 Variants and their defaults

| Choice | Default | Variant | Why this default before M2 measures |
|---|---|---|---|
| transpose | `radix_sort` | `cusparse`, `scatter_sort` (bench and test only) | stable by documentation; equal within a few percent in the stored runs (AM-36) |
| lock adds | `always` (the current kernel) | `when_nonzero` | the current one stays until the variant is measured (PLAN:147) |
| singletons | `column_map` | `in_fold` | the plan's wording (final.json:8) |
| light rows | `lane_groups` | `one_thread` | faster in every length class in M0 |
| counts in the block kernel | `atomic_when_nonzero` | `tree` | the review rule of PR 2372; faster in M0 |
| host arrays, pinned path | `pageable` | `pageable` with `huge_pages`, `locked` | the stored default; open decision 9.14 |
| managed path | no prefetch | prefetch to the host | functional only (PLAN:135) |

Every variant gives the same bits; the unit test runs all of them.

### 4.10 The benchmark of the variants (PLAN:147)

`G/device/bench/state_build_bench.cpp` gets the context, the complete build and one option per
choice of the table. A new runner `G/device/bench/run_state_build_m2.sh` runs, under the node
lock, one process at a time, every variant against its default on a fixed list: the 15 instances
of the stored runs (71,477 to 256,963,402 nonzeros) and the six instances of the 240 between
878,812 and 1,233,372 nonzeros, where the stored runs have none (my count from
`G/testbed/benchmark240.json`). Per variant it reports the seconds of the kernel it changes, the
device seconds, the four overhead columns and the total, each as the smallest of five runs, and
that every run was bit-equal to the host. `G/device/bench/state_build_m2_table.py` prints one
table per choice. A variant replaces a default only when it is faster in the sum and on no
instance slower by more than the larger of 5% and 2 ms (the rule of AS-307, PLAN:119). The table
goes into the report of the milestone, and the chosen defaults into the register.

---

## 5. Tasks

The work is done on a branch of the fork that starts at `d2e49ffc3` (proposed name `gpu-s1-m2`),
one commit per task, so that each task can be reviewed and attacked alone. Every task ends with
the host unit tests passing in the release and the assertion build on the Mac
(`G/build_host_local.sh`) and, where it touches device code, with the device tests passing on the
node. The register entries are written when the task is done (DESIGN:171-176: every assumption
with its switch; AM-35, PLAN:423: an assumption gets "a switch or a stated reason why none can
exist"). The highest entry at this head is AS-533; new entries take the next free numbers at the
time of writing, because the repair's milestones add entries too.

Files that both this work and the repair branches change, and how each task keeps out of the
way, are named in the tasks; the list is in the structured output of this workflow as well.

### T1. The host-and-device macro on `numerics.hpp`

- Changes: `G/include/gprs/numerics.hpp`: the macro `GPRS_HD` (empty in a host build,
  `__host__ __device__` under nvcc) and its use on the functions of that header, taken from
  `origin/m0/bits` (`4f51bfbec`, `numerics.hpp` lines 14 to 24 and 14 functions).
- Depends on: nothing.
- Why here: the fold kernel calls these functions on the device; the plan gives the macro to M1,
  and M2 runs beside M1 (AM-46 (e), PLAN:537; PLAN:746). Open decision 9.20.
- Tests: the host unit tests (the macro is empty there). The header compiles under nvcc with both
  contraction options (seen in T10 at the latest).
- Switch: none (no behaviour). Register: none; the history entry says that the commit drops out
  at the rebase if M1 has brought the macro.
- Done when: the host tests pass and no host object file changes its code (the macro expands to
  nothing).

### T2. The memory resource of the host library

- Adds: `G/include/gprs/memory.hpp`, `G/src/memory.cpp`, `G/tests/test_memory.cpp`.
- Depends on: nothing.
- Content: section 3.1.
- Tests: blocks are aligned to 64 bytes; the counters follow allocate and deallocate; a block of
  the huge-page resource of 64 MiB is usable and, on Linux, the test prints the `AnonHugePages`
  figure after touching it (printed, not asserted: the system may refuse); a block below 2 MiB
  comes from plain memory; on the Mac the huge-page resource hands out plain blocks.
- Switch: `huge_pages` (the option itself arrives with T5; the resource is selected by it).
- Register: the entry AS-308 is extended (the interface exists; the switch `huge_pages` exists);
  a new entry for the form of the request (own mappings of at least 2 MiB with `madvise`, off by
  default; alternative: the glibc tunable for the whole process, or reserved huge pages).
- Done when: the tests pass on the Mac and on the node, and `memory.cpp` compiles in cuOpt's
  build (step `adapter_build` of `G/cuopt_runs/build_against_engine.sh`).

### T3. The array type, and the state on it

- Adds: `G/include/gprs/array.hpp`, `G/tests/test_array.cpp`.
- Changes: `G/include/gprs/state.hpp` (the member types of `line_store_t`, `activity_t` and
  `state_t`; a reference to the resource; the constructor with a resource),
  `G/src/state_build.cpp` (the copies from the model become `assign`; nothing else),
  `G/src/state_storage.cpp` (`resize_lines`, `truncate`, the temporary column store),
  `G/src/hash.cpp` (the overload for `array_t`), `G/device/bench/reference.hpp` (the types of
  `reference_t`).
- Depends on: T2.
- Content: section 3.2 without the constructor that takes built arrays. No `resize` becomes
  `resize_for_overwrite` in this task: the behaviour of every existing line stays.
- Tests: `test_array.cpp` (every member against `std::vector` on random operation sequences;
  growth is geometric; `resize_for_overwrite` writes nothing in a release build and 0xff in an
  assertion build; a move takes the block); every existing unit test unchanged; the reduced-model
  hashes of the 17 local dumps on the Mac equal the stored ones.
- Switch: none: a change of the source. Register: a new entry (the state arrays are the engine's
  own array type on a memory resource; `resize` keeps value initialisation; no switch can exist,
  the alternative is a `std::vector` with an allocator, open decision 9.17).
- Conflicts: none expected; neither repair branch touches these files (the code reader, 5.1).
- Done when: all host tests pass in both builds on the Mac and on the node, the hashes above are
  equal, the cuOpt adapter still compiles, and the device project still builds and passes its
  test. Its effect on the host's seconds is measured by the off series of the gate (section 6.5),
  not here.

### T4. The comparison of two states, array by array

- Adds: `compare_states` in `G/include/gprs/state.hpp` and `G/src/state_compare.cpp`,
  `G/tests/test_state_compare.cpp`.
- Declaration: `bool compare_states(const state_t& a, const state_t& b, std::string& report);`
  It compares every array and scalar of section 2.1 by its bytes (`memcmp`), the lists in their
  order, and reports per array the number of differing elements and the first one. A NaN in a
  floating-point array of either state is reported as a failure of its own (AM-45, PLAN:526).
  `lane_scratch` and `slot_visits` are not compared.
- Depends on: T3.
- Tests: two builds of one model are equal; for every array one changed element is found and
  named (the test walks all arrays, so an array the function forgets fails the test); a planted
  NaN is reported; and for random models `compare_states` equal implies `state_hash` equal.
- Switch and register: none (a test aid).
- Done when: the tests pass.

### T5. The options, the hook, the constructor that takes arrays, the report

- Adds: `G/include/gprs/state_source.hpp`, `G/tools/state_flags.hpp`,
  `G/tests/test_state_source.cpp`.
- Changes: `G/include/gprs/presolve.hpp` (the struct `state_options_t` above `options_t` and one
  member after `tol`; `state_build_report_t` and one member of `result_t` next to
  `seconds_state`; the second `presolve`; one sentence on `status_t::failed`),
  `G/src/presolve.cpp` (the function `presolve`, lines 574 to 591), `G/src/state_build.cpp` (the
  constructor that takes `built_arrays_t`, as a new function below the existing one),
  `G/tools/gprs_presolve.cpp` (one include, one call in the flag loop, the four keys and the
  object `"state_build"` in the report).
- Depends on: T3, T4.
- Content: sections 3.2 (third constructor), 3.5, 3.6 (host half), 3.7, 3.8 (host half).
- Tests, all without CUDA, with a test source that builds the arrays on the host (it constructs a
  second `state_t` and moves the 21 arrays out of it): a state from all four groups equals the
  host state by `compare_states`; the same with every subset of the groups; `presolve` with the
  source gives the result and the phase hashes of `presolve` without it on models of the test
  generator (`G/tests/oracle.cpp`, "the generator and the exact oracle of the tests",
  `G/CMakeLists.txt:56-58`) with integer and continuous columns; a source that returns false gives the host result with `built_by =
  host_after_device`, and `status_t::failed` with `on_device_failure = error`; the positions of
  the switch (below and at the threshold, `host`, `device`); the four seconds are 0 for a host
  build.
- Switches: `state_build`, `state_build_min_nnz`, `huge_pages`, `on_device_failure`,
  `byte_budget`, `memory_path`, `host_arrays` (the last three are read by the device source).
- Register: a new entry for the size switch (default 1.3e6 input nonzeros until the warm
  crossover is measured, final.json:7; it replaces "no switch yet: needs one" of AS-304 and is
  named in AS-455 as one of the two things that will set `device_min_nnz`); a new entry for the
  behaviour after a failure (default host, switch to error; it names the contradiction with
  AS-288 and the owner's open D7).
- Conflicts: `presolve.hpp` (the repair branches append at the end of `options_t` and edit
  `choices_in_range`; this task adds above the struct and after its first member, and next to
  the seconds of `result_t`); `gprs_presolve.cpp` (a repair branch edits its header comment and
  adds two lines after line 184); `presolve.cpp` (other places than lines 574 to 591).
- Done when: the tests pass in both builds, and the report of `gprs_presolve` on a host build
  differs from today's only by the new keys.

### T6. The row account reserved in the layout

- Changes: `G/include/gprs/state.hpp` (the members `row_left`, `row_err` of type
  `array_t<double>` and `row_flags` of type `array_t<uint8_t>`, empty; a comment that names
  AM-53), `G/src/state_storage.cpp` (`consistency_error`: each of the three has 0 or `nrows`
  elements), `G/src/state_compare.cpp` (they are compared; two empty arrays are equal).
- Depends on: T4. The device half (three reserved entries of the layout table, counted by
  `state_build_bytes` only when asked) is part of T7.
- Not done: no fill, no switch `row_account`, no entry in a hash. "The account is built once,
  with M3 of this plan, behind the switch row_account" (AM-53 (g), PLAN:610); the arrays enter
  the hashes "in the new position of the switch only" (AM-53 (e), PLAN:608).
- Tests: the existing ones (no hash changes); the size check accepts 0 and `nrows` and refuses
  another length.
- Register: AS-465 gets one sentence (reserved by the device state build: names and size count,
  no fill). Open decisions 9.7 and 9.21.
- Done when: every stored hash on the Mac is unchanged and the members exist.

### T7. The device context, the image memory with both paths, and the existing build on them

- Adds: `G/device/include/gprs/device/context.hpp`, `.../memory.hpp`, `.../layout.hpp`,
  `G/device/src/context.cu`, `G/device/src/memory.cu`, `G/device/src/self_test.cu` (the empty
  function the context calls, open decision 9.6), `G/device/test/context_test.cpp`.
- Changes: `G/device/src/state_build.cu` (the session moves into the context; the eight existing
  outputs land in a `built_arrays_t` through `attach`, `host_access` and `detach`; the timing
  fills `state_build_report_t`; `state_build_bytes` and the budget), the device header, the
  bench, the test, `G/device/CMakeLists.txt` (T12 does the build rules; this task only adds the
  sources).
- Depends on: T2, T3, T5 (for `built_arrays_t`, the options and the report).
- Content: sections 2.2 (layout table), 3.3, 3.4, 3.7 (device half), 3.8 (device half). No new
  kernel.
- Tests: the context is created and destroyed twice in one process; both paths allocate, attach,
  give access, detach and free without a leak (`device_bytes_now` is 0 after each build); the
  round trip of `release` with a write; the managed path forced on the x86 node; the existing 24
  models of the unit test give the eight arrays bit-equal on both paths and with each kind of
  host array; `state_build_test --memory` (the build returns false exactly when the device has
  not the memory, and nothing stays allocated); a byte budget below the plan returns false
  without an allocation; `state_build_bytes().peak` is at least the measured peak.
- Switches: `memory_path`, `host_arrays`, `byte_budget` take effect here.
- Register: AS-308 is extended (both paths exist; the managed path is forced on x86 in the
  tests; one managed allocation per array, no slab yet); a new entry for what backs the host
  arrays on the pinned path (provisional `pageable`, to be set by the benchmark of T11).
- Done when: the tests pass on the node on both paths, and the bench reports the context seconds
  and the four columns for the eight-array build.

### T8. The device source, the device tool and the comparison tool

- Adds: `device::state_source_t` and `device::presolve` in `G/device/src/state_build.cu` or a
  new `G/device/src/state_source.cu`; the target `gprs_presolve_device`, built from
  `G/tools/gprs_presolve.cpp` with the definition `GPRS_WITH_DEVICE` (it creates a context, runs
  `--warm` warm-up calls, calls `device::presolve`, prints the context and warm-up seconds); the
  tool `G/device/tools/gprs_state_compare.cpp` (section 6.2).
- Depends on: T5, T7.
- Tests: `gprs_presolve_device --state-build device` on the unit models and on the 17 local
  dumps copied to the node gives the hash of the host tool (at this point the device delivers
  groups 1 and 2 and the host derives groups 3 and 4); `--state-build host` gives a report with
  `built_by` host and four zeros; `--state-build device` without a device (the host tool) ends
  with exit code 2.
- Register: a new entry for the warm call of the M2 measurements (section 6.4; open decision
  9.15).
- Done when: the three tools build on the node and the tests pass.

### T9. The singleton counts of rows on the device

- Changes: `G/device/src/state_build.cu` (the kernel of `column_map`; `in_fold` arrives with
  T10), the layout table, the unit test, the bench.
- Depends on: T7.
- Content: section 4.5.
- Tests: section 4.5; a planted fault `fault_t::singleton_plus_one` is reported in
  `row_singletons` only.
- Switch: `build_variants_t::singletons`. Register: with T11.
- Done when: group 3 is delivered by the device and equal to the host on the unit models, both
  paths.

### T10. The fold kernels

- Adds: `G/device/src/fold.cuh` (one term of one side as a function of values; the kernels for
  light and heavy rows; the class map and the list by class), included by `state_build.cu`.
- Changes: `state_build.cu` (upload of the column bounds, the twelve outputs), the layout table,
  the unit test (the models and cases of section 4.6), the bench.
- Depends on: T1, T7. T9 for the `in_fold` variant of the singleton counts.
- Content: section 4.6, with both variants of the light rows and of the counts.
- Tests: section 4.6.
- Switches: `build_variants_t::light_rows`, `::fold_counts`.
- Register: a new entry (the counts of infinite terms are exact int32 arrays on the device in
  M2; the uint16 form follows the activities switch, AM-16; open decision 9.2); a new entry (a
  row above 8,192 entries is folded by one block in today's order in M2; the chunk order is M3's
  switch `long_row_order`; open decision 9.3); a new entry (the composition of the fold exists
  twice until M3 writes it once; the tie is the bit comparison).
- Done when: group 4 is delivered by the device; every model of the unit test is equal on both
  paths in every variant; the planted fault is found; the test time stays within a few minutes.

### T11. The benchmark of the variants and the defaults

- Adds: `G/device/bench/run_state_build_m2.sh`, `G/device/bench/state_build_m2_table.py`.
- Changes: `G/device/bench/state_build_bench.cpp`.
- Depends on: T9, T10.
- Content: sections 4.9 and 4.10, on the node of the gate, under the node lock.
- Result files: `G/results/gpu_s1_m2/variants/`.
- Register: one entry with the defaults of the kernel variants and of the host arrays, each with
  its switch and its measured table; the entry of T7 gets its measured value.
- Done when: the tables exist, every run was bit-equal, and the defaults in the code are the
  ones the tables give.

### T12. The build rules of the device project

- Changes: `G/device/CMakeLists.txt`: a list variable of the device sources (AM-44 (a): "The
  build files hold the list of the device sources", PLAN:516); one function that gives a target
  the contraction options (for CUDA sources `--fmad=false -Xcompiler=-ffp-contract=off`, for C++
  sources `-ffp-contract=off` and `-mfma` on x86-64), called for every target of the project;
  the new targets; `CMAKE_EXPORT_COMPILE_COMMANDS`.
- Adds: `G/device/test/flags_check.py`, registered with CTest: it reads `compile_commands.json`
  and fails when a source of the project lacks its options (mine: the options are written by
  hand per target today, `G/device/CMakeLists.txt:67, 72, 79`, and a missing one changes bits by
  link order, PLAN:521). `G/tools/m2_build.sh` (section 7.1).
- Changes: `G/cuopt_runs/build_against_engine.sh`: the device step also builds and tests the
  assertion build, and runs `state_build_test --memory`.
- Depends on: T7.
- Done when: a build from a clean directory on the node gives all targets, CTest passes, and the
  check fails when an option is taken off one target on purpose.

### T13. The scripts of the gate

- Adds: `G/tools/m2_handmade.py`, `G/testbed/handmade_m2.json`, `G/tools/m2_arrays.py`,
  `G/tools/m2_hashes.py`, `G/tools/m2_time.py` (from `tools/m0b_time.py` of branch
  `m0b/batch-time`), `G/tools/m2_gate.py`.
- Changes: `G/analysis/overheads.py` and `G/analysis/stage1c_time.py` (the four columns).
- Depends on: T8.
- Content: section 6.
- Tests: each script on three small instances on the node; `m2_gate.py` on a made-up series in
  which each clause fails once, and it must end with exit code 1 each time.
- Register: a new entry for the hand-made models of the gate (open decision 9.4); a new entry
  for the timing protocol (four passes in a balanced order, both evaluations; open decision
  9.13).
- Done when: a dry run of every gate command works on three instances.

### T14. The host constructor without double writes (mine)

- Changes: `G/src/state_build.cpp`: in the constructor, the arrays that the following loops
  overwrite in full are sized with `resize_for_overwrite` (`csr.twin`, `csc.start`, `csc.index`,
  `csc.value`, `csc.twin`, the twelve activity arrays: 28 bytes per nonzero and 80 bytes per row
  that are written twice today, the code reader, 1.5).
- Depends on: T3. It is done after the first off series of the gate has passed, so that its
  effect is measured alone.
- Reason: the array type makes the saving free, and without it the host side of the crossover
  carries a cost that M2 itself removed on the device side, which would set the threshold too
  low. It is not named by the plan.
- Tests: every unit test in the assertion build (the 0xff fill shows an element nobody wrote);
  the hashes.
- Switch: none (time only, one source change). Register: one entry with the measured effect.
- Done when: the hashes are equal and a timed comparison against the commit before it is stored.
  The orchestrator may leave it out (open decision 9.23).

### T15. Rebase, gate, report

- Depends on: all, and on the stateless milestones of the repair being merged (open decision
  9.5).
- Steps: rebase the branch on the base engine (PLAN:746); T1 drops out if the macro is there;
  the call of M1's self-test replaces the empty function if it exists; check section 2.1 against
  the base engine's `state.hpp` and `hash.cpp`; run sections 6 and 7 on one node; write the
  report with the tables of every clause, the kernel variants, the crossover and the overheads;
  write the register entries and the history entry; one commit, pushed (AM-35, PLAN:423).
- Done when: every clause of section 6 holds, or a clause that does not hold is reported with its
  figures and the milestone is not called done.

---

## 6. The gate, clause by clause

The gate in the plan's words (final.json:229): "Every state array bit-equal on the 240, the 40 and
the hand-made models. Every stored hash equal with the device build forced, three runs, both
memory paths. The warm crossover is measured by size class. With the default switch no instance
is slower than the host by more than the larger of 5% and 2 ms (smallest of three alternating
runs), and the state build is faster in the sum from its threshold up." Every gate also adds: one
commit, pushed; the register entries with their switches; the history entry (AM-35, PLAN:423).

No clause is weakened below. Where a clause does not say enough to be evaluated, the form used
here is the strictest reading, and the point is listed in section 9.

### 6.1 Builds, sets and places

All commands run on one node, inside the dev container, from the root of the synced worktree, as
the existing node scripts do (`G/tools/stage1c_engine_runs.sh:14-16`). `DEPS` is
`/home/scratch.acoerduek_sw/gpu_presolve_deps`.

Builds (made by `G/tools/m2_build.sh`, section 7.1):

| Name | What | Where |
|---|---|---|
| base | the base engine: the commit that the M2 branch is rebased onto, host project only | `$DEPS/build/m2_base/release/gprs_presolve` |
| base with the flag | the same commit plus the tool flag `--phase-hashes` and nothing else (a patch of `tools/` only; not needed if M1's harness prints the phase hashes at that commit) | `$DEPS/build/m2_baseh/release/gprs_presolve` |
| M2 host | the M2 commit, host project, release and assertions | `$DEPS/build/m2/release`, `$DEPS/build/m2/assert` |
| M2 device | the M2 commit, device project, release and assertions, CCCL of the toolkit | `$DEPS/build/m2/device`, `$DEPS/build/m2/device_assert` |
| M2 device, second CCCL | the same with `-DCCCL_DIR` of the RAPIDS copy (3.6.0) | `$DEPS/build/m2/device_cccl3` |

Instance sets (the paths are those of `stage1c_engine_runs.sh:72-75` and `run_engine.py:51-65`):

| Set | Instances | Dumps on the node | List |
|---|---|---|---|
| the 240 | 240 (233 main and 7 status entries) | `$DEPS/csr_dumps_bench` | `G/testbed/benchmark240.json`, `--set all` |
| the 31 | 31 | `$DEPS/csr_dumps_dev` | `G/testbed/testbed.json`, `--set dev` |
| the nine | 9 | `$DEPS/csr_dumps` | `G/testbed/testbed.json`, `--set large` |
| the four status instances | 4 (not asked by the gate; cheap, run with the 31) | `$DEPS/csr_dumps_dev` | `G/testbed/testbed.json`, `--set status` |
| the hand-made models | see below | `$DEPS/csr_dumps_m2_handmade` (new) | `G/testbed/handmade_m2.json` (new) |

"The 40" are the 31 and the nine (PLAN:34, 458).

The hand-made models. The gate does not define them (open decision 9.4). Proposed: both groups
that exist. (a) The 133 text models under `G/tools/numeric/models` (84 in `catalogue`, 47 in
`critics`, 2 in `tests`; lines `M`, `C`, `R` as the header of `G/tools/gprs_numeric.cpp`
describes them). (b) The models that the device unit test makes (`state_build_test.cpp:453-506`,
with the additions of T9 and T10), written out by a new option `state_build_test --dump-models
<directory>`. `G/tools/m2_handmade.py --out $DEPS/csr_dumps_m2_handmade` converts group (a) to
dumps in the format of `G/include/gprs/io.hpp:16-21`, calls the test for group (b), writes the
list `G/testbed/handmade_m2.json`, and prints the number of models written and the names of the
models it left out because they are not well-formed (a dump holds well-formed models only,
`io.hpp:23-25`). The list holds them as status entries, because the runner counts a status
without a reduced model as a failure on the main set (`run_engine.py:14-16`) and a model of this
kind may end infeasible; the commands below then take `--set status` for this list.

Result files: below `G/results/gpu_s1_m2/` in the synced tree, as the run m0b wrote below
`G/results/gpu_s1_m0b/` (PLAN:847). Subdirectories `builds/`, `tests/`, `arrays/`, `hashes/`,
`time_off/`, `time_on/`, `variants/`, `logs/`. No state and no step is dumped: the node scratch
is 93% full and the large scratch is not mounted in the containers (PLAN:756, 782). The gate
writes small JSON and CSV files only; the hand-made dumps are a few megabytes.

Every result file names the host, the GPU, the CPUs allowed and the commit and checksum of the
tool (PLAN:458; `run_engine.py` already records the identity of a run, lines 11-18).

### 6.2 Clause 1: "Every state array bit-equal on the 240, the 40 and the hand-made models"

The tool `gprs_state_compare <model.csr> --memory-path pinned|managed [--json <file>]` (device
project, T8) reads a dump, builds state A with `state_t(model, tol, memory)` on the host and
state B exactly as a presolve with the device forced builds it (`build_state` with poisoned
outputs, then the constructor that takes the arrays), both before the start step, and calls
`compare_states` (T4). It prints one JSON line: instance, sizes, path, number of arrays compared,
the names of the arrays that differ with the first difference of each, the number of NaN, and
`equal`. Exit code 0 when equal, 3 when not.

Commands (one per set and path; `--jobs` processes at a time, no lock, the seconds are not used):

```
python3 gpu_presolve/tools/m2_arrays.py --tool $DEPS/build/m2/device/gprs_state_compare \
  --dumps $DEPS/csr_dumps_bench --testbed gpu_presolve/testbed/benchmark240.json --set all \
  --paths pinned,managed --jobs 4 --out gpu_presolve/results/gpu_s1_m2/arrays/bench240
python3 gpu_presolve/tools/m2_arrays.py --tool $DEPS/build/m2/device/gprs_state_compare \
  --dumps $DEPS/csr_dumps_dev --set dev --paths pinned,managed --jobs 4 \
  --out gpu_presolve/results/gpu_s1_m2/arrays/dev31
python3 gpu_presolve/tools/m2_arrays.py --tool $DEPS/build/m2/device/gprs_state_compare \
  --dumps $DEPS/csr_dumps --set large --paths pinned,managed --jobs 1 \
  --out gpu_presolve/results/gpu_s1_m2/arrays/large9
python3 gpu_presolve/tools/m2_arrays.py --tool $DEPS/build/m2/device/gprs_state_compare \
  --dumps $DEPS/csr_dumps_m2_handmade --testbed gpu_presolve/testbed/handmade_m2.json \
  --set status --paths pinned,managed --jobs 4 --out gpu_presolve/results/gpu_s1_m2/arrays/handmade
```

`m2_arrays.py` prints per set and path one line "instances, arrays compared, arrays that differ,
NaN, instances not run" and ends with exit code 1 unless every instance of the set was run and
every array is equal. The clause holds when all eight lines show zero differences, zero NaN and
no instance missing. The comparison covers the three arrays of the row account "once they exist"
(AM-53 (f), PLAN:609): in M2 they are empty on both sides.

The gate asks for both memory paths in its second clause only; the array clause is run on both
as well, because it costs minutes (mine).

### 6.3 Clause 2: "Every stored hash equal with the device build forced, three runs, both memory paths"

Which hashes. Two kinds are stored for the base engine: the hash of the reduced model, which
every runner summary holds (`run_engine.py:207-208`), and the sequence of phase hashes (the state
hash with the hash of the record stack after every phase), which M1's harness stores for the
base engine on the unit models, the 240 and the 40 (AM-47, PLAN:546). Both are compared. The
tool flag `--phase-hashes` sets `options_t::phase_hashes` and writes the sequence into the
report as `"phase_hashes"`; at this head only `gprs_numeric` reaches that option (the code
reader, 1.6).

The reference. If the report of M1 exists at the time of the gate, its stored hashes of the base
commit are the reference (AM-40, PLAN:473: "The report of M1 names its commit and stores its
hashes"). In every case the base build is run again in this campaign on the same node, and its
hashes must equal M1's stored ones where those exist (open decision 9.5).

Commands. The reference, once per set (shown for the 240; the same for `--set dev`, `status`,
`large` of the testbed and for the hand-made list):

```
python3 gpu_presolve/tools/run_engine.py --tool $DEPS/build/m2_baseh/release/gprs_presolve \
  --dumps $DEPS/csr_dumps_bench --testbed gpu_presolve/testbed/benchmark240.json --set all \
  --reps 1 --jobs 8 --tool-arg=--phase-hashes \
  --out gpu_presolve/results/gpu_s1_m2/hashes/base/bench240
```

The device build forced, three runs, once per set and memory path (shown for the 240 and the
pinned path; the same with `--tool-arg=managed`, and for the other sets, the nine with
`--jobs 1`):

```
python3 gpu_presolve/tools/run_engine.py --tool $DEPS/build/m2/device/gprs_presolve_device \
  --dumps $DEPS/csr_dumps_bench --testbed gpu_presolve/testbed/benchmark240.json --set all \
  --reps 3 --jobs 4 --tool-arg=--state-build --tool-arg=device \
  --tool-arg=--memory-path --tool-arg=pinned --tool-arg=--phase-hashes \
  --out gpu_presolve/results/gpu_s1_m2/hashes/pinned/bench240
```

The comparison, once per set and path:

```
python3 gpu_presolve/tools/m2_hashes.py gpu_presolve/results/gpu_s1_m2/hashes/base/bench240 \
  gpu_presolve/results/gpu_s1_m2/hashes/pinned/bench240
python3 gpu_presolve/tools/compare_runs.py gpu_presolve/results/gpu_s1_m2/hashes/base/bench240 \
  gpu_presolve/results/gpu_s1_m2/hashes/pinned/bench240
```

`m2_hashes.py` reads the reports of every repetition and prints per set: instances, repetitions,
reports whose `"hash"` differs from the reference, reports whose `"phase_hashes"` differ, and
reports whose `"state_build"."built_by"` is not `device`. It ends with exit code 1 on any of the
three. The last test is needed because a forced run that fell back to the host would pass the
hash comparison without testing anything (mine). `compare_runs.py` exists and compares status,
sizes, hash, offset, rounds, rebuilds and the counters of every family
(`G/tools/compare_runs.py:1-20`).

The clause holds when, for the 240, the 31, the nine and the hand-made models, on both paths, in
all three runs, no hash and no phase hash differs and every state was built by the device. The
runs use several processes at a time on the 240 and the 31, so the three runs also run beside a
GPU load of their own kind; the plan's determinism test names a co-running load (PLAN:145), the
gate of M2 does not ask for it.

One more run that the gate does not ask for and that costs minutes: the 240 once with the device
forced, built with the second CCCL (`$DEPS/build/m2/device_cccl3`), compared in the same way
(open decision 9.19).

### 6.4 Clause 3: "The warm crossover is measured by size class"

Warm. "Gates are measured on a warm call (context and pools exist); the cold start is reported
apart" (final.json:576-578). Proposed meaning for M2, where one process serves one instance
(`run_engine.py` starts the tool once per run): the device tool creates the context, runs
`context_t::warm_up()` once (a build of a small fixed model that takes every kernel, on the
path of the call), and then makes the one timed call on the instance. The instance itself is not
built before the timed call, so the host memory of the timed call is as new as it is for the
host side, which also runs in a fresh process. The context seconds and the warm-up seconds are
printed and are not in the timed seconds (PLAN:148, 482). The first-call figure (`--warm 0`: the
context exists, nothing has run) is taken in one extra pass and reported apart. Open decision
9.15.

Crossover. "Device forced against host, per part and size class" (H1, PLAN:110): the sides are
the M2 build with `--state-build device` and with `--state-build host`, in the series of section
6.5. The size classes are the six of the plan: below 5e4, 5e4 to 1e5, 1e5 to 2e5, 2e5 to 1e6, 1e6
to 1e7, from 1e7 input nonzeros (PLAN:458).

`m2_gate.py crossover` prints, for the 240, the 31 and the nine, per size class: the number of
instances; the summed state seconds of the host side and of the forced device side (each
instance at its smallest over the passes); the ratio of the sums with its range per pass
(AM-70 (c), PLAN:858); the number of instances on which the device is faster; the four overhead
columns and the host part of the device side; and the same for the whole call. Below the table
it prints the measured crossover by the rule the plan has for every threshold (AS-307, PLAN:119:
"smallest summed time, ties to the host, no instance slower than the host path by more than the
larger of 5% and 2 ms"). The candidates are the instance sizes. A candidate is allowed when no
instance of the 240 and the 40 at or above it is slower on the device than on the host by more
than the larger of 5% and 2 ms. Among the allowed candidates the one with the smallest summed
time over both sets is the crossover; of two equal sums the larger threshold is taken. The
script also lists every instance between the old default and the new one.

The clause holds when the table exists for all six classes from one series on one machine. Its
result sets the provisional default of `state_build_min_nnz` (final.json:7: "1.3e6 nonzeros
until the warm crossover is measured"). The value stays provisional; the plan fixes every
threshold once, at M12 (PLAN:119), and the measured crossover is stored as one of the inputs of
`device_min_nnz` (H1, PLAN:110; criterion 2, PLAN:170).

### 6.5 Clauses 4 and 5: the time clauses

"With the default switch no instance is slower than the host by more than the larger of 5% and
2 ms (smallest of three alternating runs), and the state build is faster in the sum from its
threshold up."

The protocol (AM-40, PLAN:473; AM-70 (b) and (c), PLAN:857-858; PLAN:756):

- One machine. Every side of a comparison is run on it in the same series. No stored second is
  one side (PLAN:473).
- One process at a time, under the lock helper: `m2_time.py drive` calls its own `chunk` mode
  through `G/tools/with_node_lock.sh m2-time ...` until nothing is left, as the driver of the run
  m0b did (`tools/m0b_time.py` on branch `m0b/batch-time`, its header). The helper "is not fair;
  it is repaired before two works share a node again" (PLAN:756); M2's series run only while no
  other timed work is on the node, and the driver records the load average and the processes on
  the GPU before every pass (open decision 9.22).
- Alternating passes: in a pass every instance is run by every side of the series before the
  next instance. The order of the sides inside a pass changes from pass to pass so that "over the
  passes each side follows each other side equally often" (AM-70 (c)). With two sides A and B the
  orders are AB, BA, AB, BA. With four sides A, B, C, D they are ABDC, BCAD, CDBA, DACB, in which
  each side follows each other side exactly once. No HiGHS side is in these series.
- Four passes, not three. Three passes cannot give that balance for two or for four sides. The
  clause "smallest of three alternating runs" is therefore evaluated twice, on passes 1 to 3 as
  written and on all four passes, and it has to hold both times (open decision 9.13).
- The ratio that is reported is the ratio of the sums, with the range per pass beside it
  (AM-70 (c)).
- The driver is restartable at every run and keeps everything a run reports, one JSON line per
  run in `<out>/<set>.runs.jsonl` (AM-35: "Device campaigns run under restartable drivers").
- `m2_gate.py` refuses a series whose runs name more than one host or more than one GPU.

Series 1, the off position against the base engine, before the on position is timed
(AM-70 (b), PLAN:857, applied to M2: open decision 9.12). Sides: A = the base build, B = the M2
host build with `--state-build host`. Whole-call seconds.

```
python3 gpu_presolve/tools/m2_time.py drive --series off --set bench240 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_off
python3 gpu_presolve/tools/m2_time.py drive --series off --set dev31 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_off
python3 gpu_presolve/tools/m2_time.py drive --series off --set large9 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_off
python3 gpu_presolve/tools/m2_gate.py off gpu_presolve/results/gpu_s1_m2/time_off
```

`m2_gate.py off` prints per set and size class the summed seconds of both sides, the ratio and
its range per pass, the same for the state seconds, and the instances of at least 10 ms above
1.03. It ends with exit code 1 unless, on the 240, the M2 host build is at most 1.02 times the
base engine in every one of the six size classes ("the time of the base engine within 2% in
every size class on the 240, in alternating passes; a miss is repaired before the batch position
is timed", PLAN:857). The 31 and the nine are printed and are no condition. A miss is repaired
and series 1 is run again before series 2 starts. Both sides must give equal hashes; the driver
checks it in every run.

Series 2, the on position. Sides: A = the base build; B = the M2 device tool with
`--state-build host`; C = the same tool with the default switch; D = the same tool with
`--state-build device`. All with the default memory path and without huge pages; B, C and D each
create the context and run the warm-up before the timed call, so that the three differ only in
who builds the state.

```
python3 gpu_presolve/tools/m2_time.py drive --series on --set bench240 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_on
python3 gpu_presolve/tools/m2_time.py drive --series on --set dev31 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_on
python3 gpu_presolve/tools/m2_time.py drive --series on --set large9 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_on
python3 gpu_presolve/tools/m2_gate.py crossover gpu_presolve/results/gpu_s1_m2/time_on
python3 gpu_presolve/tools/m2_gate.py default gpu_presolve/results/gpu_s1_m2/time_on
```

`m2_gate.py default` evaluates clauses 4 and 5 and ends with exit code 1 when one fails:

- Clause 4, per instance of the 240, the 31 and the nine: with t(side) the smallest seconds of
  the instance over the passes, t(C) is at most the larger of 1.05 t(host) and t(host) + 2 ms.
  The clause names neither the seconds nor the host exactly (open decision 9.11), so the
  strictest reading is used: it must hold for the whole-call seconds and for the state seconds,
  and against both hosts, the base engine (side A; AM-40, PLAN:473) and the host path of the
  same engine (side B; criterion 6, PLAN:174). It is evaluated on passes 1 to 3 and on passes 1
  to 4. The script prints every instance that fails any of these, with its figures.
- Clause 5, on the 240 and on the 40, each alone: over the instances with at least
  `state_build_min_nnz` input nonzeros, the sum of the state seconds of side C (with its upload,
  device, download, landing and host part: all of `seconds_state`) is smaller than the sum of
  the state seconds of side B and smaller than that of side A. With the default 1.3e6 these are
  25 instances of the 240 and 18 of the 40 (my count from the two testbed lists).
- It prints the overheads of side C per size class (the four columns and the host part), the
  number of calls that fell back to the host, which has to be zero, and the device bytes at the
  peak of the largest instance.

If `m2_gate.py crossover` gives another threshold than the one side C ran with, the default is
set to it and series 2 is run again in a new directory; the clauses are evaluated on the series
that ran with the default that is shipped (mine: the clause says "with the default switch").

Reported beside the gate and no condition of it: one pass of side D with `--memory-path
managed`, one with `--huge-pages` on sides B and D, one with `--warm 0` on side D (the first
call), per size class. The managed path "is functional only until a node is measured"
(PLAN:135), so its seconds gate nothing.

After the series: `G/analysis/overheads.py` is run on side C and writes the line of the run with
the four new columns into `G/results/stage1/overheads.csv` (the owner's A9, DESIGN:154-157). The
script reads runner summaries (`overheads.py:44-70`), so `m2_time.py` writes, per side and set,
a `summary.json` in the runner's form with each instance at its fastest pass; how the script is
told the directory is the implementer's choice (I did not read its argument handling).

### 6.6 What the gate adds beyond its text

- The unit tests of section 7.3 pass in every build of section 6.1.
- The benchmark table of the kernel variants exists (PLAN:147; section 4.10).
- One commit, pushed to the fork; the register entries of section 5 with their switches; the
  history entry (AM-35, PLAN:423; the project's rule that every session appends to HISTORY).

---

## 7. Build and test on the node

### 7.1 How a commit gets to the node and is built

A version is a commit on the fork. The existing way (`G/tools/stage1c_engine_runs.sh:166-180`;
`tools/m0b_build.sh` on branch `m0b/batch-time`): the clone `$DEPS/src/v4` fetches the commit by
its full hash, a detached git worktree `$DEPS/src/<name>` is made for it, and it is built into
`$DEPS/build/<name>/...`, so that neither the synced tree nor the builds of other versions are
touched. Scripts are started detached inside the dev container from the root of the synced
worktree; the start line in the log is read before anything else is assumed.

The existing scripts do not cover M2: `stage1c_engine_runs.sh` builds the host project only, and
`build_against_engine.sh` builds the device project against the release library of a tag and
runs CTest, without the assertion build, without `--memory` and without the device tools (the
code reader, 4.3 and 4.4). Proposed: one new script, `G/tools/m2_build.sh <name> <commit>`, in
the form of `m0b_build.sh`:

- names `m2_base` and `m2_baseh` (host project, release, target `gprs_presolve`) and `m2` (host
  project in release and assertions with `gprs_tests`; device project three times: release,
  assertions with `-DGPRS_ASSERT=ON` against the assertion host library, and release with
  `-DCCCL_DIR` of the RAPIDS copy);
- the device project is configured against the host library of the same commit
  (`-DGPRS_HOST_LIBRARY=$DEPS/build/m2/release/libgprs_host.a`), as
  `build_against_engine.sh:47-48` does;
- per build it writes the commit, the checksum of every tool, and the compile line of every
  source of the device project from `compile_commands.json` into
  `G/results/gpu_s1_m2/builds/<name>.txt`, and prints one line per build with its seconds;
- builds take no lock ("Builds do not need the lock", `with_node_lock.sh:20`).

`build_against_engine.sh` stays the check after an engine change and gets the two additions of
T12, so that a later engine milestone still builds and tests the device code.

### 7.2 Compile flags of device sources

- Every CUDA source: `--fmad=false -Xcompiler=-ffp-contract=off` (AM-44 (a), PLAN:516; today
  only the library target has them, `G/device/CMakeLists.txt:67`).
- Every C++ source of the device project (tests, bench, tools): `-ffp-contract=off`, and `-mfma`
  on x86-64 as the host project has it (`G/CMakeLists.txt:37-43`), with `-Wall -Wextra -Werror`.
- Release with `-O2`, C++17 and CUDA 17 without extensions, `CMAKE_CUDA_ARCHITECTURES` native,
  as today (`G/device/CMakeLists.txt:19-38`).
- CCCL: the copy of the CUDA toolkit (2.8.2) for the gate, the RAPIDS copy (3.6.0) as a second
  build (open decision 9.19). No RMM (open decision 9.18).
- The list of the device sources is one variable of the CMake file, and `flags_check.py` proves
  from `compile_commands.json` that no source lacks its options (T12).
- Inside cuOpt's build nothing changes in M2 (AM-44 (e), PLAN:520: the device there is M6's).

### 7.3 The tests

- Host: `gprs_tests` in release and assertions, on the Mac and on the node (as
  `stage1c_engine_runs.sh:182-193` runs them), with the new tests of T2 to T6.
- Device, by CTest in the release and the assertion build: `state_build_test` (every model, both
  memory paths, every variant of section 4.9, poisoned outputs, the planted faults),
  `context_test`, `flags_check`, and `state_build_test --memory` (today outside CTest, the code
  reader, 4.3). `state_build_test --big <nonzeros>` (one model above 2^31 nonzeros) is run once
  for the gate and not by CTest.
- The bit test of the device code. In M2 it is the comparison of every device-built array with
  the host's array, bit by bit, at the three levels of section 4. The bit test of the shared
  value functions under nvcc (`value_bits_test` on `origin/m0/bits`, 0 of 3,580,079,890 inputs
  differ with contraction off, PLAN:474) and the self-test belong to M1 (AM-46 (d), PLAN:536).
  If M1's bit test is in the tree at the rebase, it is built and run with the M2 build and its
  result is stored with the gate; M2 does not copy it (mine: one copy of the test, in the
  milestone that owns it).
- The managed path is tested on the x86 node by forcing it (AM-31, PLAN:393).

### 7.4 How the overhead columns are reported

Section 3.7 defines them. They appear in three places: in the report of every run of the tool
(`"seconds_outside_rules"` and `"state_build"`), in the summaries of `run_engine.py` and the run
files of `m2_time.py`, and as columns of `G/results/stage1/overheads.csv` through
`G/analysis/overheads.py`. The tables of `m2_gate.py` print them per size class next to the state
seconds (AM-61, PLAN:691: upload, landing and first touch "are reported beside the bound, per
size class"). The context seconds and the warm-up seconds are printed once per process and stand
apart (PLAN:148). The bench of the device project keeps its own finer intervals for the variant
tables.

---

## 8. What M2 does not do

### 8.1 Work that a later milestone has

| Not in M2 | The plan place that gives it to a later milestone |
|---|---|
| Counts of infinite terms as two uint16 arrays capped at 2; the rank of the single infinite entry; a state without `inf_slot` and `updates` | AM-16 (PLAN:301) and AM-19 (PLAN:317): the form of the position `activities = values`; M3 on the host (PLAN:747), the device from M6 |
| One mark per side of a row; a stored activity that is always a fold | AM-48 (PLAN:556-557): M3 |
| The chunk fold of a row above 8,192 entries; the fold written once in `numerics.hpp` for both executors | AM-49 (PLAN:565): "M3 writes this into the fold of numerics.hpp as one function for both executors"; its switch `long_row_order` and its hash gate are M3's |
| The row account as working arrays: its fill, its value functions, its hash, the switch `row_account` | AM-53 (g) (PLAN:610): "built once, with M3 of this plan"; in the hand-over with M6 (PLAN:750) |
| Work lists as sets; masks as byte arrays or 32-bit words; device work lists | AM-16 (PLAN:301); the list form is M3's (PLAN:747), the device lists and the status record M6's (PLAN:750) |
| Persistent scheduling lists of rows and columns by length class | PLAN:132: made "after a build, a rebuild or a column merge"; rebuild and column merge are M6 (final.json:248) |
| The state that stays on the device; the uploaded input kept for the output; the device start step; the step interface with two executors; the hand-over; the output; the sum hash; record arrays | The content of M6 (final.json:248); "the start step moves before the fold only with activities as values" (final.json:372) |
| The values of the hybrid rule; `device_min_nnz`; the hand-down of a small state | H1 to H7 (PLAN:110-116); AM-59 (PLAN:677); M7 for the hand-down (the plan reader, from AM-54); every value fixed once at M12 (PLAN:119, 634) |
| `plan_memory` of the whole engine; the reserve of the column store; the compaction rule | AM-29 (PLAN:375); AM-57 (PLAN:665): "M5 measures the store on the host and M6 on the device" |
| Pools of device or host memory; the result landed in pooled memory; delivery as device arrays | AM-61 (PLAN:691): "M6 measures delivery and landing before its other work" |
| The device state build timed again in one series with the engine on the measurement node | AM-61 (PLAN:691); AM-67 item 8 (PLAN:750): M6 |
| The bit test and the self-test of the device code inside cuOpt's build | AM-44 (e) (PLAN:520): M6, again at M12 |
| The self-test itself, the NaN rule on every call of `fmax` and `fmin`, the step-hash harness, the split of the functions that take the state, the bit test of the value functions | M1: AM-44 (d) (PLAN:519), AM-45 (PLAN:526), AM-46 (d) and (e) (PLAN:536-537), AM-47 (PLAN:546) |
| A second GPU type; a Grace Hopper node; the context and the pools owned by the caller; the adapter with device arrays | M12 (final.json:278); AM-31 (PLAN:393) |
| The random draw of the time-only switches in the campaigns | PLAN:107; it needs a campaign tool that links the device, which comes with the executor in M6 |
| A host-to-device copy of a reduced state for a later phase | AM-37: "None of this is designed or costed here" (the plan reader, PLAN:433) |
| Any measurement on Grace Hopper | DESIGN:177-178 (the owner): at the end |

### 8.2 The check against the owner's rule

The rule: "I want the whole presolve suite to be built on GPU. It can be hybrid CPU/GPU presolve
where smaller and non-parallel work to CPU. Otherwise, all methods that can be parallelized
should be on GPU." (DESIGN:182-186, A11), and "What stays on the host needs a measured reason"
(DESIGN:197-198).

In a device state build of M2 the host still does the work below. Each item is parallel in
principle, so each needs its reason on record. All of them fall away or change form in the
milestone named.

| Work the host does in a device state build | Bytes | The reason | Ends with |
|---|---|---|---|
| Copies of the input into the state (`csr.start`, `csr.index`, `csr.value`, sides, bounds, cost, types) | 12 per nonzero, 24 per row, 25 per column | The bytes are in host memory (the caller's model) and have to be in host memory (the host engine reads them). The device would carry each byte up and down where the host copies it once. Measured in M0: a copy to pageable host memory runs at 5.7 to 17 GB/s and creating that memory costs 0.39 to 0.45 s per GB on either way (PLAN:692). | M6: "The result stays on the device" (final.json:8); the upload is the copy |
| Constants (`row_alive`, `row_version`, `col_status`, the six implied-bound arrays) | 5 per row, 33 per column | The host has to create and touch these pages in any case, and it writes the constant while it touches them; a device fill adds a download of the same bytes. The creation of host memory is the measured cost on both ways (PLAN:692; the stored runs: 74% to 78% of the device path was the host sizing vectors). | M6 (fills on the device, PLAN:88) |
| Derived sizes (`csr.size`, `csr.used`, `csr.capacity`, `row_free_size`, `csc.used`, `csc.capacity`) | 16 per row, 8 per column | Differences of `row_start` and copies of an array that has landed already; the same reason as the constants. | M6 |
| The work lists and their masks | 26 per row, 18 per column | Today's form (one uint16 mask and index lists in event order, `state.hpp:107-128`) is replaced on the host by M3 and has another form on the device (AM-16, PLAN:301); a device build of a form the plan replaces would be thrown away. The content of M2 does not name the lists (final.json:228). | M3 (the form), M6 (the device) |
| The start step | | "In M2 (today's engine) it stays on the host after the device fold", because the stored hashes hold activities that it changed by two-term updates (final.json:16-18) | M6 (final.json:248) |
| The whole state build of a model below the threshold | | The plan's reason for small models (final.json:9; H1, PLAN:110); the threshold is the measured crossover of this milestone | stays, by the hybrid rule |
| Every rule, storage, output, hash | | Not part of M2 (final.json:227) | M3 to M11 |

Two things keep these items honest (both mine): the tools print the host part of every device
state build (`state_host`, section 3.7), per size class in the tables of the gate, so that the
parallel work left on the host is a number in the report of M2; and the register gets one entry
that lists the items with their reasons and says that no switch exists for them in M2 (AM-35:
"a switch or a stated reason why none can exist"). Whether any of them should move to the device
already in M2 is open decision 9.24.

Kernels of the build that stay on the device for every size when the device is chosen: none is
handed back to the host. Nothing of the fold runs on the host in a device build, also not the
long rows (open decision 9.3).

---

## 9. Open decisions

The orchestrator decides these; the owner is away (DESIGN:264-276, A14). Each has its options, my
recommendation, the reason, and what undoes the recommended choice.

**9.1 The name and the default of the size switch, against `device_min_nnz`.** The plan gives M2
"a threshold of its own (1.3e6 nonzeros until the warm crossover is measured)" (final.json:7) and
no name; `device_min_nnz` stays at 100,000 and is capped at 200,000 (PLAN:677, 170). Options: (a)
an option of its own, `state_build` with `state_build_min_nnz`, that ends when M6 lets the device
own the state; (b) one option `device_min_nnz` with the default 1.3e6 during M2. Recommended:
(a). Reason: (b) contradicts AM-59 and criterion 2 until M6, and the two numbers answer different
questions. Undo: rename the option and delete one of the two at M6; time only.

**9.2 The type of the counts of infinite terms on the device.** The owner's review rule says
separate uint16 arrays; today's state has exact int32 counts, the slot sum and the update count,
and the gate compares them; AM-16 says "exact int32 counts in the position incremental"
(PLAN:301). Options: (a) the kernels give today's arrays (int32, int64, uint32), counted in the
scan with one integer atomic only when nonzero, in arrays apart from the sums; (b) the kernels
give both forms from one scan; (c) uint16 on the device, widened at landing, with an exact path
for rows above 65,535 infinite terms. Recommended: (a). Reason: it is what AM-16 says for
today's position, it is the only form the gate can compare, and (b) and (c) build a form that M3
defines (capped at 2, with a rank) before M3 has defined it. Undo: M3 and M6 add the uint16
arrays as outputs of the same scan; nothing of (a) is lost.

**9.3 Rows above 8,192 entries.** The base engine folds them as one fold of 256 lanes; AM-49
says "The device supports chunks only" and puts the chunk order behind `long_row_order` in M3;
the chunk order changes stored words of 81 of 2,589 long rows of the 240 (PLAN:565-566).
Options: (a) the device folds them in today's order with the block kernel in M2 (9.48 ms for the
longest measured row), and the chunk kernel comes with M3's switch; (b) both orders behind the
switch already in M2, the old one gated; (c) long rows folded on the host in M2. Recommended:
(a). Reason: it passes the array clause, leaves no fold on the host, and does not build M3's
switch early; the cost is milliseconds on a few instances. Undo: M3 adds the chunk kernel; the
block kernel stays for rows up to 8,192 entries.

**9.4 What "the hand-made models" are.** Not defined (final.json:229). Options: (a) the models
of the device unit test; (b) the 133 text models of `G/tools/numeric/models`; (c) the unit models
of the engine tests through M1's harness; (d) (a) and (b), with (c) covered by the host test of
T5 on generated models. Recommended: (d). Reason: both groups exist as data or as code today and
can be run by the same commands as the instance sets; (c) needs a harness that is not in the
tree. Undo: add or drop a group in `m2_handmade.py`.

**9.5 When the gate runs, and which hashes are "stored".** The gate is against the base engine,
which does not exist yet; M1's report names its commit and stores its hashes (PLAN:473, 534).
Options: (a) wait for M1's report; (b) run the gate as soon as the stateless milestones of the
repair are merged, with the base engine built from the commit M2 is rebased onto, its hashes
taken in the same campaign, and compared with M1's stored ones if they exist by then.
Recommended: (b). Reason: the base commit is defined by the repair's merges, not by M1's own
work, which changes no result (PLAN:526: "M1 changes no result"); waiting for M1 adds nothing to
the comparison. Undo: run the hash clause again against M1's store when it exists.

**9.6 The self-test at device context creation.** AM-44 (d) gives the call to M1; the context is
built by M2. Options: (a) the context has the call site and an empty function until M1 fills it;
(b) M2 takes the device half of the self-test from `origin/m0/bits`. Recommended: (a). Reason:
one owner per test; the two meet at the rebase. Undo: replace the empty function.

**9.7 The dirty byte (Q4 of AM-68, PLAN:799).** Whether the mark of the repair's M2 outlives its
batch decides whether it is a state array of the base engine. Options: (a) reserve all three
names now, fill and hash nothing, and take whatever arrays the base engine has at the rebase into
the table and the comparison; (b) wait with the layout until Q4 is settled. Recommended: (a).
Reason: a reservation without fill does not depend on the answer; if the base engine has the byte
it is a constant at the build, filled by the host like the other constants. Undo: nothing to
undo.

**9.8 The work lists, the masks and the scheduling lists.** The part description lists masks and
scheduling lists in the device build (final.json:8); the content of M2 does not (final.json:228).
Options: (a) today's lists on the host; the list of rows by length class as a temporary of the
fold; persistent scheduling lists and device masks with M6; (b) M2 builds the persistent
scheduling lists; (c) M2 builds today's lists on the device. Recommended: (a). Reason: the
content of M2, and section 8.2. Undo: M6 keeps the temporary list.

**9.9 `plan_memory` and the byte budget.** No milestone is named (PLAN:116, 132, 375). Options:
(a) M2 builds the size function of its own arrays and the option `byte_budget` (0: none); (b) M2
keeps only the existing behaviour (a failed allocation returns to the host). Recommended: (a).
Reason: M2 is the first code that allocates device memory in a call, the function is read from
the layout table, and it makes the fallback testable without exhausting a GPU. Undo: M6 replaces
it by the plan of the whole engine.

**9.10 After a failed device allocation (the owner's D7, PLAN:785).** Options: (a) the call runs
on the host with the warning in the report, and `on_device_failure = error` makes it an error
(PLAN:116); (b) a hard error always (AS-288). Recommended: (a) with both positions built.
Reason: the result bits are the same on both sides, so the fallback changes time only; the
switch is the reversal the plan names. It stays listed for the owner. Undo: the default of the
switch.

**9.11 What the time clauses compare.** The gate names neither the instance set, nor whole call
or state build, nor which host (final.json:229). Options: (a) the strictest reading: the 240 and
the 40, whole-call seconds and state seconds, against the base engine and against the host
position of the same build; (b) one of each. Recommended: (a). Reason: it cannot be weaker than
the clause under any reading. Its price is a higher chance that noise fails an instance (section
10). Undo: the orchestrator names the one reading that is meant.

**9.12 Whether the 2% rule of AM-70 (b) binds M2.** It is written for M4 and M5 (PLAN:857). M2
changes the array type that every hot loop reads. Options: (a) apply it: the host position within
1.02 of the base engine in every size class of the 240 before the device position is timed; (b)
rely on the gate's own bound. Recommended: (a). Reason: one lost inline moved the summed host
time by 0.07 in the run m0b (PLAN:848, 857); the task of this spec asks for it. Undo: none
needed; it changes no result.

**9.13 Three runs or a balanced number of passes.** "Smallest of three alternating runs"
(final.json:229) against "each side follows each other side equally often" (PLAN:858), which
three passes cannot give for two or four sides. Options: (a) four passes in a balanced order,
the clause evaluated on passes 1 to 3 and on all four, both required; (b) three passes with the
order turned by one, as the run m0b did; (c) six passes of three sides. Recommended: (a).
Reason: it keeps the clause as written and adds the balance. Undo: read only the first three
passes.

**9.14 What backs the host arrays on the pinned path, and how huge pages are asked.** The plan
says they come from the resource without a zero fill, with huge pages on request (PLAN:135), not
whether they are pageable or page-locked. Stored: pinned staging did not pay; a download into
untouched pageable memory was slower than into sized vectors; huge pages behind malloc halved
the device path. M0: creating page-locked memory costs 0.26 to 0.32 s per GB against 0.39 to
0.45 pageable, and copies into it are 2 to 4 times faster (PLAN:692). Options: (a) both kinds
behind `host_arrays`, the default set by the benchmark of T11 under the rule of AS-307,
`pageable` until then; huge pages by the engine's own `madvise` mappings, off by default; (b)
pageable only; (c) page-locked only; for huge pages the glibc tunable or reserved pages.
Recommended: (a). Reason: the measured facts pull both ways and each backend is small. Undo: the
switches.

**9.15 What "warm" means, and whether a cold call counts.** The gate says "warm crossover"; the
owner's answer on the warm call is open (PLAN:482, 786). Options: (a) the context exists and a
warm-up build of a small fixed model has run; the instance is built once, timed; the first call
and the context seconds are reported apart; (b) the instance is built once untimed and then
timed (the "warm" of the stored bench); (c) the first call is the gate. Recommended: (a).
Reason: it is the plan's convention (final.json:576) and keeps host memory equally new on both
sides; (b) hands the device side memory the allocator has touched before. Undo: `--warm 0` or a
second build in the tool; time only. The owner's point stays open.

**9.16 How the engine reaches the device build.** Options: (a) a hook in the host library
(`state_source_t`) that the device library fills; (b) an entry point in the device library that
builds the arrays and runs the host engine on a finished state. Recommended: (a). Reason: the
size switch and the fallback stay in one driver that also exists without CUDA, `presolve` keeps
its body, and the step interface of M6 needs a host-side interface that the device fills in any
case. Undo: (b) is a wrapper of the same pieces.

**9.17 The container of the state arrays.** Options: (a) the engine's own `array_t` with
`resize` as today and an explicit `resize_for_overwrite`; (b) `std::vector` with an allocator on
the resource that leaves new elements unwritten, which changes what every `resize(n)` leaves;
(c) keep `std::vector` and accept the zero fill. Recommended: (a). Reason: (c) does not meet the
content ("no zero fill"), (b) changes the meaning of existing lines silently. Undo: the type is
one alias away from (b), since the engine uses a small part of the vector interface.

**9.18 RMM.** `DESIGN:834` lists rmm among the dependencies; the device project says "no cuOpt,
no rmm" (`G/device/CMakeLists.txt:6`). Options: (a) the engine's own memory over the CUDA
runtime; (b) RMM classes behind the interface in the standalone build; (c) the own interface
with an RMM backend inside cuOpt only. Recommended: (a) now, (c) at M12. Reason: linking RMM
switches the device code to CCCL 3.6.0 and adds two libraries (the M0 reader, 4.1), and the
caller's pools are M12's (final.json:278). Undo: an RMM implementation of `image_memory_t`.

**9.19 Which CCCL the gate uses.** Options: (a) the toolkit's 2.8.2 for the gate, and a second
build with 3.6.0 that runs the unit test and the hash clause on the 240 once; (b) 3.6.0 for the
gate; (c) both for every clause. Recommended: (a). Reason: 2.8.2 is the default of the device
project and the version of the M0 bit test; 3.6.0 is what cuOpt has and what M6 will meet. Undo:
`-DCCCL_DIR`.

**9.20 The host-and-device macro.** It is on `origin/m0/bits`, the plan gives it to M1, and the
fold kernel needs it. Options: (a) M2 carries the macro as its first commit and drops it at the
rebase if M1 has it; (b) M2 waits for M1; (c) the device fold is a copy of the arithmetic tied
by a bit test. Recommended: (a). Reason: the macro is empty on the host, neither repair branch
touches `numerics.hpp`, and (c) would write the compensated arithmetic twice. Undo: drop the
commit.

**9.21 Whether M2 fills the row account.** AM-53 (f) says both "the state build fills the three
arrays" and "reserves them in the layout" (PLAN:609). Options: (a) reserve only; M3 adds the
host fill behind its switch, M6 the device; (b) M2 writes the fill behind a switch that is off.
Recommended: (a). Reason: the switch and the start value of `row_flags` are M3's to define
(PLAN:610), and a fill that nothing can turn on cannot be tested. Undo: M3 adds the fill.

**9.22 The machine, the lock and the scratch.** No node is reserved for the gate; the lock
helper is not fair (PLAN:756); the node scratch is 93% full (PLAN:782). Options: (a) the node of
slot a at gate time, every side new on it, the helper as it is while no other timed work shares
the node, results as small files only; (b) wait for the repaired helper. Recommended: (a).
Reason: M2 dumps nothing large, and the helper's defect is waiting time between two works, which
does not arise when M2 times alone. Undo: none needed.

**9.23 The host constructor without double writes (T14).** Not named by the plan. Options: (a)
do it, after the first off series; (b) leave the host constructor as it is. Recommended: (a).
Reason: section 5, T14. Undo: revert one commit; time only.

**9.24 Whether the copies, constants and lists move to the device already in M2.** Section 8.2
keeps them on the host with reasons. Options: (a) as section 8.2, with the host part reported;
(b) fills and derived sizes on the device on the managed path only, where no transfer is needed;
(c) all of them on the device. Recommended: (a). Reason: on the pinned path the device cannot
win while the state lands in host memory, and the managed path is functional only. Undo: M6.

**9.25 The order against A9.** Starting M2 before the cheap column rules reverses the owner's A9
(DESIGN:154; D3 at PLAN:766, 783). This is the owner's; the work goes on under A14 as AM-67
decided. Undo: the owner overrules and the rules go first; M2 changes no result, so nothing has
to be reverted.

**9.26 What "both memory paths" covers.** Options: (a) the array clause and the hash clause on
both paths; the time clauses on the default path, with the managed path timed once and reported;
(b) the time clauses on both paths. Recommended: (a). Reason: the gate names both paths in the
hash clause only, and the managed path is "functional only until a node is measured" (PLAN:135).
Undo: add the managed side to series 2.

---

## 10. Risks and what is not known

Risks:

1. The gate waits for others. The base engine needs the repair's M1, M3 and M2 merged; only S0
   is. M2 can be finished long before its gate can run, and the rebase then meets
   `presolve.hpp`, `gprs_presolve.cpp` and whatever the repair's M2 does to `state.hpp`.
2. The landing may eat the gain. In the stored runs three quarters of the device path was the
   host creating the result arrays, and leaving out the zero fill alone made the download slower,
   not faster. If no kind of host array lands cheaply without huge pages, the measured crossover
   is high and the gain of M2 under today's engine is small; clause 5 can still hold, because it
   starts at the threshold, but the threshold may leave few instances above it.
3. Noise against a clause without a noise term. On the instances below the threshold the default
   side and the host side run the same code, and "no instance slower by more than the larger of
   5% and 2 ms" is asked of 240 + 40 instances on a shared node, in whole-call seconds and
   against two hosts. One loaded pass can fail an instance. The remedy is a quiet node and a new
   series, not a looser clause.
4. A CUDA context in the process may cost the host. The default side and the host side of series
   2 both hold a context; the base side does not. If the runtime's threads or mappings slow host
   code, the comparison against the base engine shows it, and it would be a cost of the device
   path on small models that nothing in M2 removes.
5. A home-made array type under every hot loop. Code generation can differ from `std::vector`;
   the off series is the check. New code of the repair branches may use vector members that
   `array_t` lacks; that fails at compile time at the rebase.
6. Memory that nobody wrote. `resize_for_overwrite` is safe only where every element is written
   afterwards. The assertion build's 0xff fill and the poisoned outputs of the comparison tool
   are the guards; a path that only a release build takes is not covered by the first.
7. Stalls in `cudaMalloc` and `cudaFree`. One stored run in twenty stalled for 30 ms to 0.7 s.
   The smallest of the passes hides it; a pool is M6's.
8. The managed path on this hardware. The node reports "Addressing Mode: HMM"; what that changes
   for managed memory forced on x86 is not known. The host engine then works on managed arrays
   for the whole call and grows them through `cudaMallocManaged`; only function and hashes are
   asked.
9. Page-locked host arrays. Locking 7 GB and more per call costs 0.26 to 0.32 s per GB, a later
   growth of a locked array costs it again, and another machine may limit locked memory.
10. Transparent huge pages on request. With the node's `defrag` setting a request may wait for
    compaction, and the share that is granted is not known; this form was never measured here.
11. The lock helper is not repaired, and the node of the gate is not known.
12. The long rows. One block per row costs up to 9.48 ms on the longest measured row; on an
    instance with many rows above 8,192 entries the fold of M2 is slower than the chunk form of
    M3 will be. The 240 have 2,589 such rows.
13. Two copies of the composition of the fold until M3. A change of the host fold between now
    and M3 has to be made in the kernel as well; the bit comparisons catch a miss.

Not known, and measured for the first time by M2:

- The warm crossover by size class; the stored runs have three or four instances below 1e6
  nonzeros and none between 852,384 and 1,283,181, and they compare the derived arrays only.
- The seconds of the fold kernel with today's outputs (exact counts, slot sums) and with long
  rows in today's order; M0 timed another output form.
- The singleton counts on a device: no figure exists.
- The device bytes at the peak of the complete build.
- Landing into arrays without a zero fill from the engine's own resource, with and without huge
  pages by `madvise`, and into page-locked arrays as the state's own storage.
- Any second of the managed path, of the device context on the node of the gate, and of a first
  call.
- The host seconds of the base engine: it does not exist yet.
- Whether every hand-made text model is well-formed and so can be a dump.
- The time the gate takes on the node; I did not estimate it.

Not checked by me, and to be checked by the implementer before the first line: the reader of
text models in `gprs_numeric.cpp`; every use of a state array in the rule sources (my grep for
vector members covers `G/src` and `G/include` by pattern, not by reading); the diffs of the
repair branches; `REPAIR_DESIGN.md` on the dirty byte.
