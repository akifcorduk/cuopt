# Implementation spec of milestone M2 of the GPU plan: the device state build

Final text of 2026-11-29, for an implementer who has not seen the plan. It replaces
`SPEC_draft.md` beside this file. The repository is
`/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve`, branch `feat/gpu-presolve`, head
`d2e49ffc32f122524f31b686784a6cc5fdf2e3b1`. Nothing in the repository was changed, built or run on
a node for this text. The owner is away; the orchestrator decides the points of section 9.

## How to read this file

Short names of paths:

- `G/` is `gpu_presolve/` in the repository.
- `PLAN:n` is line n of `design_summaries/gpu_mip_presolve/stage1_gpu_design/PLAN.md` (a line is a
  whole paragraph). "AM-n" is an amendment in that file.
- `final.json:n` is line n of `.../stage1_gpu_design/final.json`. It holds the plan before the
  amendments AM-40 to AM-71 (PLAN:456), so its text of M2 is read together with them.
- `DESIGN:n`, `ASSUMPTIONS` (entries "AS-n"), `HISTORY` are the files of
  `design_summaries/gpu_mip_presolve/`; `REPAIR:n` is line n of
  `design_summaries/gpu_mip_presolve/numeric_defects/design/REPAIR_DESIGN.md`.
- `DEPS` is `/home/scratch.acoerduek_sw/gpu_presolve_deps` on the node.
- `R/` is `G/results/stage1/device/state_build_m1/`, the stored runs of the existing device build.

Every requirement names the place it comes from. A requirement that is not in the plan is marked
"(mine: reason)"; where it comes from a critic of the draft the reason says so. A sentence that
starts with "Proposed" is a form chosen where the plan gives none; each such choice is listed in
section 9 with its options.

There are two milestones called "M2". This text is about M2 of the GPU plan. "The repair's M2" is
a milestone of the numerical repair on the host (PLAN:744) and is named so where it is meant.

Words used with one meaning in this file:

- The base engine: one commit, called B, defined in section 1.
- A lane: one of the compensated partial sums into which the entries of a row are dealt
  (section 4.6).
- The pinned path and the managed path: the two ways in which the host reaches arrays that the
  device wrote (section 3.3).
- Landing: making the host arrays that hold the device's results and moving them into the state.
- A side of a time series: one tool with one set of options, run on every instance in every pass.

What I read for this final text. The draft and the three critiques completely. Of the scope files:
`scope_code.md` lines 752 to 1026, `scope_m0.md` lines 430 to 560, `scope_plan.md` lines 895 to
965. To check the critics' findings I opened: PLAN lines 67, 78, 88, 107, 110, 116, 119, 124, 132,
135, 139, 145, 147, 148, 170, 174, 178, 186, 301, 370, 375, 393, 423, 427, 456, 458, 464, 473,
474, 482, 507, 516 to 521, 526, 533 to 537, 546, 547, 565, 566, 604 to 610, 665, 677, 691, 692,
740 to 758, 760 to 803, 844 to 867; `final.json` lines 4 to 19, 219 to 231, 247 to 249, 277 to
279, 566 to 589; `DESIGN` lines 150 to 200, 222 to 276, 432 to 450, 528 to 560; the first lines of
AS-288, AS-304, AS-307, AS-308, AS-455, AS-465 and AS-531; `REPAIR` lines 8, 59, 103, 175, 187,
272; `G/include/gprs/state.hpp` lines 1 to 135 and 246 to 345; `G/include/gprs/numerics.hpp`
completely; `G/src/state_build.cpp` lines 18 to 354; `G/src/hash.cpp` lines 44 to 104 and 128 to
185; `G/src/presolve.cpp` lines 140 to 160, 452 to 500, 568 to 593; `G/src/state_ops.cpp` lines
168 to 198; `G/src/state_storage.cpp` lines 296 to 345 and 766 to 795; `G/include/gprs/presolve.hpp`
lines 166 to 173, 436 to 442, 508 to 532; `G/include/gprs/io.hpp` lines 12 to 28;
`G/device/src/state_build.cu` lines 95 to 961; `G/device/include/gprs/device/state_build.hpp`
completely; `G/device/test/state_build_test.cpp` lines 1 to 30, 60 to 80, 160 to 185, 365 to 508;
`G/device/bench/state_build_bench.cpp` lines 8 to 50 and 220 to 252; `G/device/CMakeLists.txt`
completely; `G/CMakeLists.txt` lines 25 to 60; `G/cuopt_runs/build_against_engine.sh` completely;
`G/tools/with_node_lock.sh` lines 1 to 40; `G/tools/run_engine.py` lines 1 to 70;
`G/tools/run_ident.sh` lines 1 to 40; `G/tools/gprs_ident.cpp` lines 1 to 60;
`G/tools/gprs_presolve.cpp` lines 96 to 125 and its usage and exit lines; on
`origin/m0/device-kernels` the file `gpu_presolve/device/bench/m0_kernels.cu` lines 495 to 700 and
`m0_ops.hpp` lines 178 to 280; on `origin/m0/bits` the file `gpu_presolve/device/test/bits_fold.hpp`
lines 1 to 140; the figure "Atomics that compile and run" of `m0/bits.json`; the stored result
files of three instances in `R/` (waipa, kenana, usafa, four suffixes each).

What I ran: read commands (`git show`, `git rev-parse`, `grep`, `sed`, `ls`, `wc`), Python readers
of the plan files and of the three stored result files, and the performance critic's script
`tools_perf/aa_gate.py` on the stored run records of the run m0b (it gave again: 10 of 20
evaluations fail, 18 of 11,200 cells, largest ratio 1.107).

What I did not read: `HISTORY.md`; `M0_REPORT.md`; `ASSUMPTIONS` beyond the seven entries; the
other `m0/*.json` files; the rule sources; the host unit tests; the analysis scripts; the campaign
tools beyond their heads; the cuOpt adapter; the diffs of the repair branches; the CCCL sources;
`spec_parts/` of the draft. A file and line that this text cites and that is not in the list above
is the draft author's or a critic's reading; their own lists of what they read are in their files.
Two statements about CUB rest on memory and not on its source and are marked where they stand.

What changed against the draft is listed finding by finding in the appendix at the end.

---

## 1. Scope

**What M2 delivers.** M2 lets a GPU build the state of a presolve call while every rule still
runs on the host, without changing any result (final.json:227-228; AM-67 item 4, PLAN:746). The
plan's content: "Device context and the memory resource with the pinned and the managed path; the
existing device build plus the singleton counts of rows and the fold kernels in lane order (fold
on the input bounds; the start step stays on the host as today); state_t takes arrays that are
moved in (no zero fill, huge pages on request); a size switch; the overhead columns for upload,
download, device seconds and landing" (final.json:228). The amendments add the memory resource
interface with a host backend and the huge-page option (AM-47, PLAN:546) and the arrays of the
row account reserved in the layout (AM-53 (f), PLAN:609). Item by item:

1. A device context: one object that owns the CUDA stream, the library handles and the memory of
   the device image, exists before a call and can later be handed in by a caller (final.json:228,
   278). Its creation time is reported apart (PLAN:148, 482).
2. A memory resource: in the host library an interface with a host backend that hands out memory
   without writing it, with huge pages on request (AM-47); in the device library the pinned path
   (device memory, results copied to host memory) and the managed path (managed memory that host
   and device both reach, forced on x86 for tests) (PLAN:135; AM-31, PLAN:393).
3. The device state build: the eight arrays the existing device code builds, the singleton
   counts of rows, and both activities of every row in the host's lane order on the bounds of the
   input model (final.json:8, 228); the start step runs on the host afterwards (final.json:16).
   Behind a variant the device also writes the constants, the derived sizes and the copies of the
   input, so that only the work lists stay host work (section 4.8; DESIGN:182-186).
4. A host state that takes those arrays by a move, on memory of the resource, with the way the
   host pages are made measured against today's form (final.json:228; PLAN:135; section 4.7).
5. A size switch: host, device forced, and a default that sends a model to the device from a
   number of input nonzeros up (final.json:7, 229).
6. The overhead columns in every run: upload, device seconds, download, landing, and beside them
   device allocation and freeing, the host part, a failed attempt and the release of the state
   (final.json:228; DESIGN:154-157; PLAN:148; AM-61, PLAN:691).
7. With the gate: the warm crossover by size class, measured on one machine (final.json:229).

**Against which engine.** Every gate clause is against the base engine: "the head of the project
branch after the stateless milestones of the numerical repair", with the repair's switches at
their new defaults and every switch of the GPU plan in its old position; "The report of M1 names
its commit and stores its hashes and its seconds" (AM-40, PLAN:473). For M2 the old positions
mean: activities updated incrementally, lists in the order of the first event, the chain hash, a
row above 8,192 entries folded as one fold of 256 lanes, no row account (PLAN:186, 565, 610). The
base engine is one commit, B: the first head of the project branch on which S0, M1, M3 and M2 of
the repair are merged (PLAN:533, 744). M1 of the GPU plan starts from B (PLAN:533), so M1's own
work is not in B, and neither are the host parts of M11 (PLAN:748). "M2 is built on the head of
its start and is rebased on the base engine before its gate" (PLAN:746): the work starts on
`d2e49ffc3`, where only S0 of the repair is merged (`cc45f54fc`), and task T16 rebases the M2
branch onto B itself, also when the project branch has moved on. The build called `base` in
section 6 is B, and the report of M2 names B by its full hash. If the report of M1 later names
another commit, the hash clause is run again against it. A gate on a later head would change
AM-67 item 4 and is a decision under A14 (open decision 9.4). The repair branches touch no state,
hash, build or device file (`scope_code.md`, 5.1), so the rebase is expected to conflict only
where section 5 says.

**On which machine it is measured.** No machine is fixed. Both sides of a time gate are measured
on one machine in alternating passes, and no stored second of an earlier node is the base of a
later gate (AM-40, PLAN:473; PLAN:756). Every stored figure of the device build is of a machine
that is gone or has no name in the files and was made with CCCL 3.6.0 (`"cub": 300600` in `R/`),
and the reservation of node ipp2-0041 ended on 2026-11-29 (`scope_m0.md`). So every second of the
gate is taken new, on the node of slot a at the time of the gate, and every result file names the
host, the GPU and the CPU set (PLAN:458). The reference for the build is what was read on
ipp2-0041: nvcc 12.9.86, g++ 14.4.0, cmake 4.4.4, one H200 with 143,771 MiB, 48 logical CPUs,
263,772,088 kB of host memory, transparent huge pages on request only, no limit on locked memory,
CCCL 2.8.2 with the toolkit and 3.6.0 with RAPIDS (`scope_m0.md`, 4.1).

**What to expect.** The device work is not what M2's seconds are made of: on neos-4535459-waipa
the stored build takes 0.048 s on the device, 0.31 s for the upload and 3.10 s for the download,
of which 2.70 s is the host sizing the result vectors (`R/neos-4535459-waipa.review.json`).
Creating host pages (0.39 to 0.45 s per GB, PLAN:692) is paid on the host side and on the device
side alike, so without huge pages and without a pool the device path can be at most about 1.8
times faster than the host constructor on the largest instances (the performance critic's
arithmetic). A measured factor of 1.5 to 2 is no defect of the kernels; with less, look at the
landing first.

**What M2 leaves alone.** Every rule, the driver's phases, the start step, storage, output, hash
and postsolve, except for the lines section 5 names (final.json:227). The form of the state:
activities as values, marks, capped counts, the chunk fold, the row account as working arrays and
list sets are M3; the state that stays on the device, the device start step, the hand-over and
the hybrid rule are M6 (section 8). `device_min_nnz`, which stays at 100,000 (AM-59, PLAN:677).
cuOpt's build: nothing of `G/device` is compiled there before M6 (AM-44 (e), PLAN:520); M2 only
keeps the host sources compiling in cuOpt, which takes `G/src/*.cpp` by pattern. Grace Hopper: no
node is in any gate; the managed path is tested by forcing it on x86 (AM-31, PLAN:393;
DESIGN:177-178).

---

## 2. The data

### 2.1 Every array of today's state, and who fills it when the device builds the state

`state_t` is declared at `G/include/gprs/state.hpp:251`. The gate compares every array of it
between a state the host constructor built and a state built through the device, before the start
step (final.json:229; PLAN:78: "'device equals host' is tested array by array"). Lengths: R =
rows, C = columns, N = nonzeros of the input model. Right after a build a line owns exactly its
entries, so both stores have N slots (`G/src/state_build.cpp:269-270, 285-286`).

The column "group" is the group of section 3.2 in which the array is handed to the state. Groups
1 to 4 are always built by the device in a device state build. Groups 5 and 6 are built by the
device in the position `host_part = device` and by the host in the position `host_part = host`
(section 4.8). The lists, their masks and the scalars are always written by the host; the reason
is in section 8.2.

| Array | Element | Length | Host today (`state_build.cpp`) | Group |
|---|---|---|---|---|
| `csr.start` | int64 | R | `row_start` without its last element (264) | 6, copy of the input |
| `csr.size`, `csr.used`, `csr.capacity` | int32 | R each | differences of `row_start`, two copies (265-270) | 5, derived |
| `csr.index` | int32 | N | copy of `col_index` (271) | 6, copy of the input |
| `csr.value` | double | N | copy of `value` (272) | 6, copy of the input |
| `csr.twin` | int64 | N | slot of the entry in its column (304) | 1 (exists on the device) |
| `csc.start` | int64 | C | running sum of the counts (279-284) | 1 (exists) |
| `csc.size` | int32 | C | entries per column (275-278) | 1 (exists) |
| `csc.used`, `csc.capacity` | int32 | C each | copies of `csc.size` (285-286) | 5, derived |
| `csc.index` | int32 | N | row of the entry, columns in increasing row order (302) | 1 (exists) |
| `csc.value` | double | N | coefficient (303) | 1 (exists) |
| `csc.twin` | int64 | N | slot of the entry in its row (304) | 1 (exists) |
| `row_lower`, `row_upper` | double | R each | copies (250-251) | 6, copy of the input |
| `row_alive` | uint8 | R | all 1 (312) | 5, constant |
| `row_free_size` | int32 | R | copy of `csr.size` (313) | 5, derived |
| `row_version` | uint32 | R | all 0 (314) | 5, constant |
| `row_singletons` | int32 | R | columns with one entry, counted at the row of that entry (315-318) | 3 (new) |
| `min_act.hi`, `max_act.hi` | double | R each | lane fold of the finite terms, high part (332-337) | 4 (new) |
| `min_act.lo`, `max_act.lo` | double | R each | the same, low part | 4 (new) |
| `min_act.inf_count`, `max_act.inf_count` | int32 | R each | number of infinite terms, exact | 4 (new) |
| `min_act.inf_slot`, `max_act.inf_slot` | int64 | R each | sum of the row-store slots of the infinite terms | 4 (new) |
| `min_act.max_term`, `max_act.max_term` | double | R each | largest \|coefficient * bound\| of the finite terms | 4 (new) |
| `min_act.updates`, `max_act.updates` | uint32 | R each | number of finite terms | 4 (new) |
| `col_lower`, `col_upper`, `cost` | double | C each | copies (252-254) | 6, copy of the input |
| `col_type` | uint8 enum | C | cast of the input (320-323) | 6, copy of the input |
| `col_status` | uint8 enum | C | all live (324) | 5, constant |
| `down_locks`, `up_locks` | int32 | C each | counted in the transpose loop (305-308) | 2 (exists) |
| `implied_lower`, `implied_upper` | double | C each | -inf, +inf (325-326) | 5, constant |
| `implied_lower_row`, `implied_upper_row` | int32 | C each | -1 (327-328) | 5, constant |
| `implied_lower_version`, `implied_upper_version` | uint32 | C each | 0 (329-330) | 5, constant |
| `row_frontier`: `pending` and 11 lists | uint16 per row; int32 per listed row | R; R for each of the six construction lists | every row on the construction lists, ascending (339) | host always |
| `col_frontier`: `pending` and 5 lists | uint16 per column; int32 per listed column | C; C for each of the four lock lists | every column on the lock lists, ascending (340) | host always |
| `objective_offset` | pair of doubles | 1 | (model offset, 0) (255) | host always |
| `nrows`, `ncols`, `tol`, `live_rows`, `live_cols`, `live_nnz`, `fixed_nnz`, the three change counters | scalars | 1 | from the model (247-259) | host always |
| `lane_scratch` | pair of doubles | 512 | sized at line 334 | host always; its length is compared, its content not |
| `slot_visits` | a test counter | 1 | | host; not compared (`hash.cpp:137-139`) |
| `row_left`, `row_err` | double | R each | do not exist at this head | reserved only (AM-53 (f), PLAN:609) |
| `row_flags` | uint8 | R | does not exist at this head | reserved in the device layout only; no member before Q4 is settled (open decision 9.5) |

The state has 45 arrays beside the lists. Counted from the types above: groups 1 to 4 are 21
arrays, 28 bytes per nonzero, 20 bytes per column and 84 bytes per row. Group 5 is 15 arrays, 21
bytes per row and 41 per column. Group 6 is 9 arrays, 12 bytes per nonzero, 24 per row and 25 per
column. Together 40 bytes per slot, 129 per row and 86 per column. The lists and their masks are
26 bytes per row and 18 per column on top.

What "the bits of the host" means for the device-built arrays, from the host code:

- The entries of a column are in increasing row order, which is increasing position in the row
  store (`state_build.cpp:294-304`).
- Locks: an entry a > 0 in a row with a finite upper side locks up, with a finite lower side
  locks down; a < 0 the other way round (`state_build.cpp:295-296, 305-308`).
- `row_singletons[r]` counts the columns with exactly one entry whose entry lies in row r. The
  column status is not looked at: a column with lower == upper counts until the start step fixes
  it (`state_build.cpp:315-318`).
- The activities: section 4.6.

The contract of the input (mine: the identity critic's finding 11). The device build has the
contract of the host constructor: the model is `well_formed` (`state_build.cpp:15-45`). `presolve`
asserts `well_formed(model)` before it calls the device, so that in an assertion build no kernel
runs on a model the check has not seen. On input outside the contract (explicit zeros, duplicate
entries, rows that are not sorted, NaN bounds, a column index out of range) nothing is promised;
the kernels still call the functions of `numerics.hpp` unchanged, so that host and device stay
equal on the cases the unit test holds (section 4, level 1).

At the rebase the table is checked against the base engine by the compiler, not by hand: section
5, T4 gives the comparison a guard that does not compile when `state_t` has a member the
comparison does not know (mine: the fidelity critic's finding 5; the repair's M2 may add the dirty
byte, Q4 at PLAN:799).

### 2.2 The device image of M2

The device image is the set of arrays that exist on the device during one state build. In M2 it
lives from the first allocation of a build to the end of the download; nothing stays on the device
between calls (M6 keeps the result there, final.json:8, 248). Element types are those of the host
arrays, so that a landing is a copy of bytes (PLAN:78).

Inputs. The kernels read them through an input view (section 3.3); on both paths of M2 the view is
a device block that holds a copy made from the model's pageable vectors (PLAN:88: "Upload from
pageable memory").

| Device array | Element | Length | From |
|---|---|---|---|
| `row_start` | int64 | R + 1 | `model.row_start` |
| `col` | int32 | N | `model.col_index` |
| `value` | double | N | `model.value` |
| `row_lower`, `row_upper` | double | R each | the sides (for the locks) |
| `col_lower`, `col_upper` | double | C each | the bounds (new in M2, for the fold) |
| `cost`, `col_type` | double, uint8 | C each | only with `host_part = device` |

The tolerances go to the fold kernel as the struct `tolerances_t` by value (section 4.6). Uploaded
in the default position: 12 bytes per nonzero, 24 per row (with the starts), 16 per column.

Two arrays that exist on the device only and are one element longer than the state's arrays (the
blocking finding of the identity and the performance critic):

| Device array | Element | Length | Why |
|---|---|---|---|
| `csc_start_d` | int64 | C + 1 | element C is N; every walk over columns reads `start[col + 1]` (`state_build.cu:202-209, 339`), the scan writes C + 1 elements (`:458-461`) |
| `csc_size_d` | int32 | C + 1 | the count array is cleared and scanned over C + 1 elements (`:456-461`) |

They are device-only blocks on both paths. The state's `csc.start` and `csc.size` have C elements
exactly, because the hash adds the length of every array (`G/src/hash.cpp:50-56`). Their first C
elements are copied out of the two blocks: on the pinned path device to host, on the managed path
device to device into the managed arrays, before the stream is synchronised. No kernel writes an
element of a state array behind its host length.

Outputs, each with the element type, the length and the content of the state array of the same
name: `csc_index`, `csc_value`, `csc_twin`, `csr_twin` (N each); `down_locks`, `up_locks` (C
each); `row_singletons` (R); per side `hi`, `lo`, `max_term` (double), `inf_count` (int32),
`inf_slot` (int64), `updates` (uint32) (R each); with `host_part = device` also the 15 arrays of
group 5. The 9 arrays of group 6 are, with `host_part = device`, copied out of the input blocks
and need no output block of their own.

Temporaries of the build, never seen by the host: the row of every entry (int32, N), the entry
positions and their sort buffers (4 or 8 bytes per nonzero each), the library's temporary storage
(for the radix sort 8 bytes per nonzero plus about 40 MB on waipa with CUB 3.6.0,
`library_buffer_bytes` in `R/neos-4535459-waipa.review.json` as the performance critic read it;
not known for CUB 2.8.2), two bits per row for the finite sides, and for the fold a length class
per row with the list of the rows by class and its sort buffer. The stored peak of the existing
build is 64 bytes per nonzero with CUB 3.6.0 (16.53 GB on waipa); M2 adds about 16 bytes per
column and about 95 per row. The peak of the complete build is a figure M2 measures and reports
with both CCCL versions (section 3.8).

Reserved, with a name and a place in the layout table and no memory in M2: `row_left` (double, R),
`row_err` (double, R), `row_flags` (uint8, R); 17 bytes per row once they exist (PLAN:604).

One layout table in the device library (`G/device/include/gprs/device/layout.hpp`) names every
array of the image with its element size, its length as a function of (R, C, N), its kind (input,
device-only, output, reserved), its group and the phase of the build in which it lives. The
allocation, the upload loop, the landing loop, the size function of section 3.8 and the layout
check of the unit test all read this one table, so that M3 and M6 add an array in one place (mine:
today `for_each_input` and `for_each_output` in `state_build.cu:516-539` and the size formulas in
`reserve_staging`, `:731-733`, each hold their own list). The table holds all 45 arrays of the
state from task T7 on, with the attribute "delivered by the device in M2: always, with
`host_part = device`, never".

On the pinned path every output is device memory that is copied into the host array. On the
managed path the host array itself is the block the kernels write, with the length of the host
array (section 3.3). The inputs and the temporaries are device memory on both paths: the plan asks
only that "cudaMalloc memory is used for nothing the host must read" (PLAN:135), and the host
never reads them.

---

## 3. The interfaces

The declarations below are the proposed form. Names can change in review; what each has to do is
the requirement. The host library stays plain C++17 without CUDA and is the whole engine in a
build without CUDA (PLAN:78; criterion 12, PLAN:178); the device code stays in `G/device`, which
links the host library and not the other way round (`G/device/CMakeLists.txt:65-68`).

One rule holds for every allocation interface of this section (mine: the identity critic's finding
13): an array of length 0 allocates nothing and is no failure on either path. Four models of the
device unit test have no row, no column or no entry (`state_build_test.cpp:454-457`), and today's
code hides the case by allocating one element (`state_build.cu:106`). The interfaces therefore
report success apart from the pointer.

### 3.1 The memory resource of the host library (AM-47; PLAN:135)

New header `G/include/gprs/memory.hpp`, new source `G/src/memory.cpp`.

```cpp
namespace gprs {

struct memory_counters_t {
  size_t bytes_now        = 0;  // bytes handed out and not given back
  size_t bytes_peak       = 0;
  int64_t allocations     = 0;  // calls that reached the system or the CUDA runtime
  size_t huge_bytes_asked = 0;  // bytes of mappings for which huge pages were asked
};

// Where the arrays of a state come from. A block is never written by the resource: there is no
// zero fill.
class memory_resource_t {
 public:
  virtual ~memory_resource_t() = default;
  // `bytes` > 0 bytes aligned to 64 bytes, or nullptr when the memory cannot be had. Never
  // called with 0: an empty array holds no block.
  virtual void* allocate(size_t bytes) = 0;
  virtual void deallocate(void* block, size_t bytes) noexcept = 0;
  // A hint before the arrays of one state are made: the next allocations, up to `bytes` in
  // total, may be parts of one block (one mapping, one page-locked or one managed allocation).
  // The block goes back when its last part is given back. An allocation that does not fit what
  // is left of the block is a block of its own. A resource may ignore the hint. False only when
  // the resource asked for the block and the memory cannot be had.
  virtual bool reserve(size_t bytes);
  virtual memory_counters_t counters() const = 0;
  virtual const char* name() const = 0;  // "plain", "huge", "locked", "managed"
};

// Ordinary host memory (aligned operator new). Lives as long as the process.
memory_resource_t& plain_host_memory();

// Host memory with huge pages on request: a block of at least 2 MiB, and the block of a
// reserve(), is an anonymous private mapping aligned to 2 MiB with madvise(MADV_HUGEPAGE); a
// smaller block comes from plain_host_memory(). Where the system has no such call the blocks
// are plain and huge_bytes_asked stays 0. Lives as long as the process.
memory_resource_t& huge_page_host_memory();

// Writes one byte in every page of the block, so that the system creates the pages now. On
// Linux it may use madvise(MADV_POPULATE_WRITE) where the kernel has it. The content is
// undefined afterwards.
void create_pages(void* block, size_t bytes);

// Bytes of the arrays of a state right after its build: what build_call_state() passes to
// reserve(). A function of the three sizes.
size_t state_array_bytes(int32_t nrows, int32_t ncols, int64_t nnz);

}  // namespace gprs
```

Requirements:

- No block is written by the resource (final.json:228 "no zero fill"; PLAN:135).
- Huge pages are a request, off unless asked (`huge_pages = off | on`, final.json:572). Proposed
  form of the request: the engine's own mapping with `madvise`, because the node gives
  transparent huge pages on request only and has no reserved ones (`scope_m0.md`, 4.1), and
  because a tunable for the whole process is not a property of the engine's resource. The only
  measured form so far is the glibc tunable (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`; the stored
  download with sizing goes from 3.10 s to 1.35 s on waipa, `R/*.review.hugetlb.json`); the
  `madvise` form is measured for the first time in M2 (open decision 9.15).
- Whether the pages were granted cannot be promised. The tools report the bytes asked, and on
  Linux the `AnonHugePages` figure of `/proc/self/smaps_rollup` after the build (mine: without it
  a huge-page figure cannot be read).
- `reserve` exists for three reasons, all from the critics of the draft: the plan's managed path
  is "one managed slab" (PLAN:135; open decision 9.26); a page-locked state made of about forty
  single allocations pays a fixed cost and stalls per call (the performance critic's finding 6);
  and with huge pages one mapping gives the small arrays of a state huge pages too. The helper
  that hands out parts of one block is written once and used by the three resources that honour
  the hint. `plain_host_memory()` ignores it.
- The two process-wide resources may be used by several presolve calls at a time: their counters
  are atomic integers (mine: `presolve` has no global state today and must stay callable from
  several threads; a counter is a statistic, not a result, so the owner's rule on atomics does
  not touch it).
- A new host source is compiled into cuOpt by pattern, so `memory.cpp` compiles with cuOpt's
  flags (C++20, warnings as errors) and guards the Linux calls with `#if defined(__linux__)`
  (mine: the Mac build `G/build_host_local.sh` takes every `src/*.cpp` too).

### 3.2 The array type of the state, and how `state_t` takes arrays that are moved in

Today every state array is a `std::vector` with the default allocator, and sizing a vector writes
it (`state.hpp:62-70, 86-93, 266-300`). An array "from the presolve's memory resource ... moved in
without a zero fill" (PLAN:135) cannot be that type. Proposed: one array type of the engine's own,
in a new header `G/include/gprs/array.hpp` (open decision 9.18 has the alternative, a
`std::vector` with an allocator).

```cpp
namespace gprs {

// The array type of the state: the part of std::vector that the engine uses, on memory of a
// memory_resource_t. T is trivially copyable. It holds three pointers (first element, end of
// the elements, end of the block) and the resource.
template <typename T>
class array_t {
 public:
  array_t() noexcept;                                 // memory of plain_host_memory()
  explicit array_t(memory_resource_t& memory) noexcept;
  array_t(const array_t& other);                      // a copy on the memory of `other`
  array_t(array_t&& other) noexcept;                  // takes the block; no element is touched
  array_t& operator=(const array_t& other);           // keeps its own memory resource
  array_t& operator=(array_t&& other) noexcept;       // takes block and resource of `other`
  array_t& operator=(const std::vector<T>& other);    // a copy of the elements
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
- The three-pointer form is kept on purpose (mine: the performance critic's finding 11): a
  `std::vector` holds three pointers, and a store of an integer cannot change a pointer under the
  aliasing rules; a size kept as an integer would give the compiler less in loops that call
  `size()` and store 64-bit integers. The critic could not prove a loss; the form costs nothing.
- Growth is geometric as in `std::vector`: when n exceeds the capacity the new capacity is at
  least twice the old one. `move_column_to_end` grows the three slot arrays of the column store
  once per moved column and relies on it (`G/src/state_ops.cpp:179-181`, read for this text).
- An allocation that the resource refuses throws `std::bad_alloc`, as a vector does.
- Every array of a state is on the state's resource, also after `rebuild` has replaced the
  column store: the temporary store of `rebuild` is made on that resource and moved in
  (`G/src/state_storage.cpp:308-309, 341`, read for this text).
- In a build with assertions `resize_for_overwrite` fills the new elements with the byte 0xff, so
  that an element nobody wrote is a NaN or -1 and not a plausible zero. This guard does not exist
  in a release build; the gate's comparison tool and the device unit test therefore run on a test
  resource that fills every block it hands out with 0xff in every build (section 4, level 1 and
  2; the identity critic's finding 3).
- The comparison with a `std::vector` exists so that the test lines that compare a state array
  with a vector literal compile unchanged (about 49 lines, `scope_code.md`, 1.7).

What changes type: the members of `line_store_t`, of `activity_t` and the row and column arrays
of `state_t` (`state.hpp:62-70, 86-93, 266-300`). What does not: `model_t` (the caller's input
and the reduced model), the work lists and their masks, `lane_scratch`, the postsolve stack. By
the draft author's grep over `G/src` and `G/include` the uses of vector members on state arrays
are in three files only: `state_build.cpp`, `state_storage.cpp` (`resize_lines`, `truncate`, the
temporary column store of `rebuild`) and `state_ops.cpp:179-181`; the hasher takes an array as its
length and its elements (`hash.cpp:49-56`) and gets the same overload for `array_t`, which gives
the same hash. A use that the grep missed fails at compile time.

`state_t` keeps a pointer to its resource and stays movable and copyable, because tests return a
state by value (`G/tests/test_alias_forest.cpp:346`). It gets two more constructors:

```cpp
namespace built_group {
enum : uint32_t {
  column_store = 1,   // csc.start, csc.size, csc.index, csc.value, csc.twin, csr.twin
  locks        = 2,   // down_locks, up_locks
  singletons   = 4,   // row_singletons
  activities   = 8,   // the twelve arrays of min_act and max_act, on the bounds of the model
  derived      = 16,  // the 15 arrays of group 5 of section 2.1
  input_copies = 32,  // the 9 arrays of group 6 of section 2.1
  all          = 63
};
}

// Arrays of a state that something else than the host constructor filled: the device build.
// `groups` says which groups are filled; a group is filled completely or not at all. Whether a
// group is filled is never read from the length of an array: a model without rows has arrays of
// length 0 in a filled group.
struct built_arrays_t {
  explicit built_arrays_t(memory_resource_t& memory);
  uint32_t groups = 0;
  line_store_t csr;           // start, size, used, capacity, index, value, twin
  line_store_t csc;
  array_t<double> row_lower, row_upper;
  array_t<uint8_t> row_alive;
  array_t<int32_t> row_free_size;
  array_t<uint32_t> row_version;
  array_t<int32_t> row_singletons;
  activity_t min_act, max_act;
  array_t<double> col_lower, col_upper, cost;
  array_t<col_type_t> col_type;
  array_t<col_status_t> col_status;
  array_t<int32_t> down_locks, up_locks;
  array_t<double> implied_lower, implied_upper;
  array_t<int32_t> implied_lower_row, implied_upper_row;
  array_t<uint32_t> implied_lower_version, implied_upper_version;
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
  (final.json:229, first clause). The third asserts the length of every array it takes.
- The three constructors are one body: the first two call the third with no group filled. What
  the device does not deliver is derived in this one place. So an array that a later milestone
  adds to the state (the row account, with M3) gets its fill once, for the host build and for the
  device build, and cannot be forgotten in one of them (the fidelity critic's finding 5).
- `lane_scratch` is sized by this body in every case, also when the device delivers the
  activities; today it is sized inside the activity block (`state_build.cpp:332-337`), and a
  forgotten sizing would be a write through a null pointer at the first fold on the host (the
  identity critic's finding 12).
- The host fold functions of `state_build.cpp` (`fold_light_row`, `fold_heavy_row`,
  `store_row_activity`) are not touched and keep one caller each as today. They carry
  `always_inline` under GCC except `fold_heavy_row`, which is an ordinary function with two
  callers already (`state_build.cpp:62, 132, 176, 228`). AM-70 (b) (PLAN:857) is written for M4
  and M5; the same care is taken here, and the off series of section 6.5 is its check.
- The groups exist so that a task can land with the device building a part and the host the
  rest, and each part can be attacked on its own (mine).

### 3.3 The memory of the device image: the pinned path and the managed path

New header `G/device/include/gprs/device/memory.hpp`. It follows the pair `host_access(range,
mode)` and `release` of the design (DESIGN:437; PLAN:135).

```cpp
namespace gprs {
namespace device {

// A state array that the device fills. `bytes` is the length of the host array, and no kernel
// writes behind it. An array that is longer on the device than in the state (csc_start_d,
// csc_size_d) is not a shared array: it is a device-only block, copied out with copy_out().
struct shared_array_t {
  void* host   = nullptr;  // the state's array, on host_arrays()
  void* device = nullptr;  // what kernels write: a device block of `bytes` bytes on the pinned
                           // path, `host` itself on the managed path
  size_t bytes = 0;
};

// An array of the caller that kernels only read.
struct input_view_t {
  const void* host   = nullptr;
  const void* device = nullptr;  // pinned and managed path: a device block that holds a copy;
                                 // a unified path later: `host` itself, without a copy
  size_t bytes = 0;
};

enum class access_t : uint8_t { read = 1, write = 2, read_write = 3 };
enum class device_blocks_t : uint8_t { per_array = 0, one_block = 1 };

// The memory of the device image on one memory path. Owned by the context. Every function
// that can fail for lack of memory returns false then; a length of 0 gives a null pointer and
// true.
class image_memory_t {
 public:
  virtual ~image_memory_t() = default;
  virtual memory_path_t path() const = 0;  // pinned or managed, never automatic

  // Starts the device memory of one build. one_block: one allocation of `bytes` from the CUDA
  // runtime, from which every later call of this build is served in the order of the calls;
  // nothing else is asked from the runtime until end_build(). per_array: nothing is allocated
  // here, and every later call asks the runtime.
  virtual bool begin_build(size_t bytes, device_blocks_t blocks) = 0;
  // Gives back everything the build holds on the device.
  virtual void end_build() noexcept = 0;

  // Device memory that the host never reads: sort buffers, flags, the list of rows by class,
  // the library's temporary storage, csc_start_d and csc_size_d.
  virtual bool allocate_device(size_t bytes, void*& block) = 0;
  // The device-only blocks are a stack: release_to(m) gives back those allocated since
  // mark() returned m, so that the temporaries of one phase make room for the next.
  virtual size_t mark() const = 0;
  virtual void release_to(size_t mark) noexcept = 0;

  // The resource of the host arrays of a state on this path.
  //   pinned:  plain_host_memory(), huge_page_host_memory(), or page-locked host memory
  //            (cudaHostAlloc), as `options` says;
  //   managed: managed memory (cudaMallocManaged) with the hints of the plan.
  virtual memory_resource_t& host_arrays(const state_options_t& options) = 0;

  // Gives view.device for view.host and, where the path needs a copy, issues it on the stream.
  virtual bool view_input(void* stream, input_view_t& view) = 0;
  // Gives a.device for a.host.
  virtual bool attach(shared_array_t& a) = 0;
  // Copies `bytes` bytes of a device block into a host array of the state.
  //   pinned:  device to host; managed: device to device, into the managed array.
  virtual void copy_out(void* stream, const void* device_block, void* host_array, size_t bytes) = 0;
  // The host is about to touch a.host; valid after the stream is synchronised.
  //   pinned:  read copies device to host; write copies nothing;
  //   managed: no copy (the block is one); the wait is the caller's stream synchronisation.
  virtual void host_access(void* stream, const shared_array_t& a, access_t mode) = 0;
  // The host is done; the device may touch a.device again.
  //   pinned:  write and read_write copy host to device; managed: nothing.
  virtual void release(void* stream, const shared_array_t& a, access_t mode) = 0;
  // Gives a.device back. pinned: the device block. managed: nothing.
  virtual void detach(shared_array_t& a) noexcept = 0;

  // Device bytes of the build: device-only blocks, input copies, output blocks, and on the
  // managed path the attached managed arrays, which live in device memory while kernels
  // write them.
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
  array is filled by one copy from the device; the device block goes back after the copy. Which
  host memory backs the host arrays on this path, and how its pages are created, is a switch with
  four positions that M2 measures (section 4.7; open decision 9.14). A failed page-locked
  allocation must not abort as `cudaHostAlloc` failures do today (`state_build.cu:739, 745`): it
  makes the build return false (section 3.8).
- The managed path: "the same arrays in one managed slab with preferred location GPU and
  accessed-by host; host_access waits for the stream and returns the array itself; cudaMalloc
  memory is used for nothing the host must read" (PLAN:135). The host arrays of the state are
  managed memory, the kernels write them in place, nothing is downloaded. It "is functional only
  until a node is measured and is tested on x86 by forcing managed memory" (PLAN:135; AM-31).
  The slab is the block of `reserve()` of the managed resource, sized by `state_array_bytes`; an
  array that grows later leaves it as a single managed allocation (open decision 9.26 has the
  alternative, one managed allocation per array). The two hints are set once on the slab.
- The two arrays that are one element longer on the device are never attached. `copy_out` lands
  their first C elements (section 2.2). A unit test builds its models on both paths with a guard
  word behind every host array and behind every device block and finds the guards unchanged; its
  models include column counts of 511, 512, 513, 1,023, 1,024 and 1,025, because a managed block
  is rounded to whole pages and an overrun is silent unless 8 C or 4 C is a multiple of the page
  size (both critics, the blocking finding).
- One device block per build. Today's build makes 20 `cudaMalloc` calls, 7 of them inside the
  device interval (`state_build.cu:468-508, 786-798`; `cub_call` at `:393-401`); M2 would make
  about forty. In the stored first builds allocation and freeing of 13 blocks are 4% to 21% of
  the device path at the size of the crossover, and about one build in seventeen stalls by more
  than 20 ms, up to 0.59 s (the performance critic's count over `R/`). `begin_build` with
  `one_block` removes the calls from the kernel intervals: the size is known from
  `state_build_bytes` before the upload, the arrays whose lives do not overlap share bytes
  through `mark` and `release_to`, and the library's temporary storage comes from the block. The
  per-array form is the current one and stays the default until the benchmark of T13 has
  compared the two (PLAN:147). This is not the pool of M6: the block lives for one build.
- Room for a unified-memory path later without a change of the kernels and of the build code
  (the owner: "consider Grace Hopper low-latency unified memory workloads", HISTORY:97-98 as
  `scope_m0.md` quotes it). It is kept by five rules: (1) a kernel takes pointers and lengths,
  its scratch included, and never an owner of memory; (2) every array is asked from
  `image_memory_t` as an input view, as device-only or as shared, and only the views and the
  shared kind differ between paths; (3) the host touches a shared array only between
  `host_access` and `release`; (4) hints, alignment, prefetch and copies live inside the
  implementation of `image_memory_t`, and no kernel and no rule names them; (5) the upload is
  `view_input`, so that on a machine where the device reads host memory the 12 bytes per nonzero
  of the input are not copied (the performance critic's finding 13). A third path is then one
  more implementation of this class and one more value of `memory_path_t`.
- `automatic` resolves by one device attribute, direct managed-memory access from the host
  (`cudaDevAttrDirectManagedMemAccessFromHost`; DESIGN:447-448). It can change time only, because
  both paths give the same bits (PLAN:124; final.json:571).
- In M2 the build uses `view_input`, `attach`, the kernels, `copy_out`, `host_access(read)` and
  `detach`. `release` and the write modes are implemented and covered by one round-trip test, so
  that M6 does not change the interface (mine: DESIGN:437 names the pair; the unused half is a
  few lines).
- No RMM class is used in M2; the memory comes from the CUDA runtime (open decision 9.19).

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
  // One state build of the fixed warm-up model with these options and variants, on the memory
  // path of the call only, so that the next build is a warm build. Its host arrays come from
  // mappings that are given back to the system. Returns its seconds.
  double warm_up(const state_options_t& options, const build_variants_t& variants);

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
  figure is 0.68 s on waipa's run (`"cuda_context_seconds"` in `R/`), of a machine without a
  name.
- The self-test of the arithmetic "runs at the first host call and at device context creation and
  fails hard"; M1 puts the call into both libraries (AM-44 (d), PLAN:519). The constructor of the
  context has the call site; until M1's self-test is in the tree it calls an empty function in
  `G/device/src/self_test.cu`, and `self_test_ran` is false. B does not hold M1, so this is the
  state at the gate of M2; whichever of M1 and M2 is merged second fills the function.
- The warm-up (the performance critic's finding 7). The cost of a kernel's first use is measured:
  the device interval of a first build is 2.4 to 2.9 ms where the second build of the same
  process takes 1.0 to 1.4 ms (`R/*.review.quiet.cold.jsonl`, the critic's reading), which is as
  much as the allowance of the time clause at the crossover. So the warm-up model is fixed in the
  source and is chosen so that every launch of the build runs and every library call takes the
  code path it takes on a model at the crossover: about 1e6 nonzeros, rows in each of the seven
  length classes of section 4.6 and one row above 8,192 entries, 32-bit positions. (That a
  library call chooses its kernels by the size of its input is the critic's statement from
  memory of CUB's dispatch; the test below decides, not the statement.) Test, registered in the
  device project: for one generated model of about 1e6 nonzeros, the device seconds of the first
  build after `warm_up()` are within 0.2 ms of the smallest of five later builds in the same
  process. The tool prints both figures with `--warm-check`, and the gate tables print their
  difference per size class.
- The warm-up must not hand the timed call host memory that the allocator has touched before
  (mine: the base side of every time series is a fresh process, and the stored runs show that a
  repeated build pays up to 63% less for sizing its arrays than a first build, the performance
  critic's finding 4). So the host arrays of the warm-up come from mappings that are unmapped
  before `warm_up` returns, on every position of `host_arrays`. The check: the minor page faults
  of the timed state build (section 3.7) are printed per side by the gate tables; for a host
  build they must be the same with and without the warm-up within 1% on the same instance.
- The cuSPARSE handle is made at the first use of the cuSPARSE transpose, which is a benchmarked
  variant and not the default (AM-36, PLAN:427), so a context costs no cuSPARSE time by itself
  (mine: today the builder makes it in its constructor, `state_build.cu:677-680`).
- Every CUDA error other than a failed allocation still ends the process with a message, as
  today (`state_build.cu:32-58`). M2 does not change that; a failed allocation is section 3.8.

### 3.5 The size switch and the other options of the state build

Proposed: one small struct of options, declared above `options_t` in
`G/include/gprs/presolve.hpp`, and one member of that type directly after `tolerances_t tol;`
(line 171). The place is chosen because both repair branches change the end of `options_t` and
`choices_in_range` (`scope_code.md`, 5.2), and M2 is rebased over them.

```cpp
namespace gprs {

// Who builds the state at the start of a call.
enum class state_build_t : uint8_t { automatic = 0, host = 1, device = 2 };
// The memory of the device image and of the host arrays of the state.
enum class memory_path_t : uint8_t { automatic = 0, pinned = 1, managed = 2 };
// How the host arrays that take the device's results are made on the pinned path.
//   zero_filled: sized with resize(), which writes every byte: today's form, the baseline;
//   prefault:    sized without a fill, then create_pages(): one write per page by the host;
//   untouched:   sized without a fill; the copy from the device creates the pages;
//   locked:      page-locked memory (cudaHostAlloc), sized without a fill.
enum class host_arrays_t : uint8_t { zero_filled = 0, prefault = 1, untouched = 2, locked = 3 };
// What a call does when the device cannot build the state.
enum class device_failure_t : uint8_t { host = 0, error = 1 };

// Time only: every value gives the same result bits. Nothing here is read from the machine
// except by memory_path = automatic, which reads one device attribute.
struct state_options_t {
  state_build_t state_build          = state_build_t::automatic;
  int64_t state_build_min_nnz        = 1300000;
  memory_path_t memory_path          = memory_path_t::automatic;
  host_arrays_t host_arrays          = host_arrays_t::zero_filled;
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
  once (section 6.4). The value is a count of input nonzeros and a setting: "Nothing is read from
  the machine" (PLAN:107).
- The switch is not `device_min_nnz`. That value belongs to the finished hybrid rule, stays at
  100,000 and may not exceed 200,000 without the owner's consent (AM-59, PLAN:677; criterion 2,
  PLAN:170). The switch of M2 decides only who builds the state while the engine runs on the
  host, and ends when M6 lets the device own the state. The plan decides this (final.json:7);
  only the name is open (open decision 9.1).
- `host_arrays` is read by the device build on the pinned path. Its default in the code is
  `zero_filled`, today's form, until the benchmark of T13 has measured the four positions; the
  shipped default is what that benchmark gives (section 4.7). The plan's content item "no zero
  fill" is delivered by the three positions that do not fill. On the managed path and in a host
  build the option has no effect.
- `huge_pages` also works without a device: it selects `huge_page_host_memory()` for a host
  build (PLAN:135: "The host arrays of every path come from the presolve's memory resource").
  With `host_arrays = locked` and on the managed path it has no effect in M2, because those
  blocks come from the CUDA runtime; the tools refuse `--huge-pages` together with
  `--host-arrays locked` with a usage error, so that no table is misread (open decision 9.14 has
  the alternative, a huge-page mapping registered with `cudaHostRegister`).
- The switches change time only (PLAN:186 lists the executor, the memory path, huge pages, the
  byte budget and the behaviour after a failed allocation as time-only switches). That claim is
  tested: section 6.3 runs the hash clause once with huge pages and once with page-locked arrays
  (the fidelity critic's finding 10). They are not added to the random option draw of the
  campaign tools in M2; that draw and a campaign with the device forced are owed (section 8.1).

Tool flags, parsed in a new header `G/tools/state_flags.hpp` and not in `option_flags.hpp`, which
both repair branches extend: `--state-build auto|host|device`, `--state-build-min-nnz <n>`,
`--memory-path auto|pinned|managed`, `--host-arrays zero_filled|prefault|untouched|locked`,
`--huge-pages`, `--on-device-failure host|error`, `--byte-budget <bytes>`, `--phase-hashes`
(section 6.3); in a tool built with the device also `--warm <n>` (untimed warm-up calls before
the timed call, default 1), `--warm-check`, `--variant <name>=<value>` for every field of
`build_variants_t`, and `--fault <name>` (section 6.2).

### 3.6 How the engine reaches the device build

The driver constructs the state itself (`G/src/presolve.cpp:582`), and the host library cannot
call the device library. Proposed: a hook in the host library that the device library fills
(open decision 9.17 has the alternative, an entry point in the device library).

New header `G/include/gprs/state_source.hpp`:

```cpp
namespace gprs {

// Something that can build arrays of a state for presolve(): the device.
class state_source_t {
 public:
  virtual ~state_source_t() = default;
  // The resource of the host arrays of this call's state, for these options.
  virtual memory_resource_t& host_arrays(const state_options_t& options) = 0;
  // Fills `out` (on host_arrays(options)) from the model on its bounds as given and sets
  // out.groups. False: nothing was built, `out` is empty and report.fallback says why.
  virtual bool build(const model_t& model,
                     const options_t& options,
                     built_arrays_t& out,
                     state_build_report_t& report) = 0;
};

// The state of a call, built as presolve() builds it: by `source` where the size switch says
// so, by the host otherwise. presolve() and the comparison tool of the gate both call it, so
// that the tool compares what a call runs on. False only when the device could not build the
// state and options.state.on_device_failure is error; `state` is then empty.
bool build_call_state(const model_t& model,
                      const options_t& options,
                      state_source_t* source,
                      std::optional<state_t>& state,
                      state_build_report_t& report);

// As presolve(model, options), with the state built by build_call_state(). source == nullptr
// is presolve(model, options).
result_t presolve(const model_t& model, const options_t& options, state_source_t* source);

}  // namespace gprs
```

In the device library (`G/device/include/gprs/device/state_build.hpp`):

```cpp
namespace gprs {
namespace device {

// Kernel variants and test aids. The engine uses the defaults (section 4.9).
struct build_variants_t {
  transpose_t transpose         = transpose_t::radix_sort;
  lock_adds_t lock_adds         = lock_adds_t::always;                 // or when_nonzero
  singletons_t singletons       = singletons_t::column_map;            // or in_fold
  light_rows_t light_rows       = light_rows_t::lane_groups;           // or one_thread
  fold_counts_t fold_counts     = fold_counts_t::atomic_when_nonzero;  // or tree
  device_blocks_t device_blocks = device_blocks_t::per_array;          // or one_block
  host_part_t host_part         = host_part_t::automatic;              // host, device
  bool managed_prefetch         = false;  // managed path: prefetch to the host after the build
  bool wide_positions           = false;
  uint32_t groups               = built_group::all;  // test aid: what the device delivers
  bool poison                   = false;
  fault_t fault                 = fault_t::none;
};

// The device state build. From the model on its bounds as given it fills the groups of
// section 3.2 that `variants` asks for, with the bits of state_t(model, tol). `out` is on
// context.memory(path).host_arrays(options). False when the byte budget is exceeded or the
// device or the host resource has not the memory: nothing stays allocated on the device, `out`
// is empty, report.fallback says why.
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

What `build_call_state` does, in this order:

1. It asserts `well_formed(model)` (section 2.1).
2. It picks the side: the device when `source` is not null and (`state_build` is `device`, or it
   is `automatic` and `model.nnz() >= state_build_min_nnz`); otherwise the host.
3. Host side: `memory` is `huge_page_host_memory()` when `huge_pages` is set, otherwise
   `plain_host_memory()`; `memory.reserve(state_array_bytes(...))`; `state_t(model, tol, memory)`.
4. Device side: `memory = source->host_arrays(options.state)`; the reserve;
   `built_arrays_t built(memory)`; `source->build(...)`. On true:
   `state_t(model, tol, memory, std::move(built))`. On false: section 3.8.

`presolve(model, options, source)` calls it at the place of today's line 582, takes
`result.seconds_state` as today, after the state exists (`presolve.cpp:583`), and runs the engine
on the state as today. The start step is not touched (final.json:16). After `result.seconds` is
read, the driver destroys the state inside a timed interval and stores `result.seconds_release`
(section 3.7).

The existing class `state_builder_t` of the device header and its `build_options_t` are replaced
by `context_t`, `build_state` and `build_variants_t`; the bench and the test move to them. What
happens to the other parts of the existing header (the fidelity critic's finding 6): the option
`untouched_destination` becomes the position `host_arrays = untouched`; the staging transfers
`transfer_t::pinned` and `pinned_chunked` with `reserve_staging` are dropped with one sentence in
the register, because they did not pay in the stored runs (waipa 4.08 s against 3.51 s pageable,
`scope_code.md`, 2.10) and their place is taken by `host_arrays = locked`, which is the same idea
without the second copy (open decision 9.30); `spmv_ones` stays as a bench function on the
context (`G/device/bench/spmv_ones.hpp`), since cuSPARSE's product cannot give the lane fold
(AM-36, PLAN:427) and is only timed.

Every kernel launch function of the device library has this form (rule 1 of section 3.3): it
takes the stream, device pointers with their lengths, and its scratch as a pointer with a length;
it allocates nothing; a function beside it gives the bytes of scratch it needs as a function of
the sizes. So a kernel can be built and tested on plain device pointers before the memory
interface exists (section 11).

### 3.7 The overhead columns

`result_t` gets three members next to `seconds_state` (`presolve.hpp:524`): the report below,
`double seconds_release`, and `uint64_t build_hash`.

```cpp
enum class built_by_t : uint8_t { host = 0, device = 1, host_after_device = 2 };
enum class fallback_t : uint8_t {
  none = 0, byte_budget = 1, device_memory = 2, host_memory = 3, size_plan = 4
};

struct state_build_report_t {
  built_by_t built_by = built_by_t::host;
  fallback_t fallback = fallback_t::none;
  // Parts of result_t::seconds_state; all 0 when the host built the state without an attempt.
  double seconds_upload         = 0.;  // the inputs to the device
  double seconds_device_alloc   = 0.;  // calls of the CUDA runtime that allocate device memory
  double seconds_device         = 0.;  // kernels and library calls, without the two beside it
  double seconds_device_free    = 0.;  // calls of the CUDA runtime that free device memory
  double seconds_download       = 0.;  // device arrays to host memory
  double seconds_landing        = 0.;  // making the host arrays and moving them into the state
  double seconds_failed_attempt = 0.;  // a device attempt that fell back, from its start
  int64_t bytes_uploaded       = 0;
  int64_t bytes_downloaded     = 0;
  int64_t device_bytes_peak    = 0;
  int64_t device_bytes_planned = 0;   // state_build_bytes(...).peak
  int64_t library_bytes        = 0;   // largest temporary storage a library call asked for
  int64_t host_bytes           = 0;   // bytes of the host arrays the device path created
  int64_t huge_bytes_asked     = 0;
  int64_t minor_faults         = 0;   // page faults without I/O of the process during the
                                      // state build (getrusage); 0 where there is no counter
  memory_path_t memory_path = memory_path_t::automatic;  // the resolved path of a device build
};
```

Definitions (final.json:228 names four columns; PLAN:148 and AM-61 at PLAN:691 name upload,
landing and first touch as figures of their own; the owner's A9, DESIGN:154-157, asks for the
overheads with every run; the further columns come from the performance critic's finding 9):

- Upload: from the first copy of an input to the stream being idle after the last.
- Device allocation and device freeing: the host seconds around the calls of the CUDA runtime
  that allocate and free device memory, wherever they are made. They are not inside the device
  seconds, so that a stall of the runtime cannot be read as the cost of a kernel.
- Device seconds: every kernel and library call of the build, to the stream being idle, less the
  allocation and freeing seconds that fell into the same interval.
- Download: from the first copy of an output to the stream being idle after the last. On the
  managed path it is the wait for the stream and, if the variant is on, the prefetch to the host.
- Landing: the host seconds of making the host arrays of the device-built groups and of moving
  them into the state. The first touch of host memory is in this column wherever the host makes
  the pages: the zero fill with `zero_filled`, `create_pages` with `prefault`, the page-locking
  allocation with `locked`, the managed allocation with its hints on the managed path. With
  `untouched` the copy makes the pages, the landing column is then close to zero by its
  definition, and the first touch is inside the download; the tables show it once per size class
  as the download seconds with `untouched` less the download seconds with `prefault` from the
  same series, and the text of the report says that the landing column of `untouched` does not
  hold it (the fidelity critic's finding 11). The minor page faults are reported in every
  position.
- Host part (`state_host`): what is left of `seconds_state` after the seven parts above: the
  record stack, and whatever of groups 5 and 6 and of the lists the host writes. It is a column,
  because it is the parallel work that M2 leaves on the host (section 8.2).
- Failed attempt: when a device attempt fell back, its seconds from its start to the return of
  false. They are part of `seconds_state` and are not read as host seconds.
- Release: the seconds of destroying the state. Today the state is destroyed after `presolve`
  has read `result.seconds` (`presolve.cpp:582-590`), so freeing its memory is in no figure. For
  pageable arrays that cancels between two sides; for page-locked arrays (`cudaFreeHost`),
  managed arrays and huge-page mappings it does not, and no stored run times them (the
  performance critic's finding 3). The driver holds the state so that it can be destroyed inside
  a timed interval, after the engine object is gone, on every side, host builds included.
  `seconds_release` is a column of its own and is not part of `seconds`, so that `seconds` stays
  comparable with the base engine.
- The seconds of the context and of the warm-up are not in `seconds` at all (PLAN:148 "context
  creation apart").
- `build_hash` is `state_hash` of the state right after it exists and before the start step. It
  is computed only when `options.phase_hashes` is set and is 0 otherwise; it is not an element
  of `result.phase_hash`, so that the sequences stay comparable with the base engine (section
  6.3; the identity critic's finding 6).

Where they are reported:

- The JSON report of the tool: inside `"seconds_outside_rules"` the keys `"state_upload"`,
  `"state_device_alloc"`, `"state_device"`, `"state_device_free"`, `"state_download"`,
  `"state_landing"`, `"state_host"`, `"state_failed_attempt"`, `"state_release"`; and one new
  object `"state_build"` with `built_by`, `fallback`, the byte counts, the minor faults, the
  resolved memory path, the host array kind, `huge_pages`, the values of the size switch, the
  variants, and in a tool built with the device `context_seconds`, `warm_up_seconds`, the GPU
  name and the library versions. Keys inside `"seconds_outside_rules"` reach the runner's summary
  without an edit of `run_engine.py` (`run_engine.py:214-215`), which avoids the key list that a
  repair branch also extends.
- `G/analysis/overheads.py` and `G/analysis/stage1c_time.py`: a second tuple of the names,
  printed and written as columns of `G/results/stage1/overheads.csv` with the suffix `_seconds`,
  and apart from every sum the columns `context_seconds` and `warm_up_seconds`. The parts of
  `state_seconds` are not added to the overhead sum a second time (`overheads.py:40` sums the
  tuple `PARTS`); `state_release_seconds` is outside `total_seconds` and is printed beside it.
- Every gate table of the device sides prints, beside the smallest seconds over the passes, the
  median and the largest, and the number of runs whose state seconds are more than 1.5 times the
  smallest, so that the stalls of the runtime are seen (the performance critic's findings 6 and
  9).

### 3.8 When the device cannot build the state

The plan: "when plan_memory(rows, columns, nonzeros, options) exceeds the byte budget, the whole
call runs on the host. After a failed device allocation the call runs on the host with a logged
warning (a switch makes it an error)" (H7, PLAN:116; switches `byte_budget` and
`on_device_failure = host | error`, final.json:581-583). The register says the opposite for the
engine as a whole, "a failed allocation is a hard error" (AS-288), and the owner's answer is open
(D7, PLAN:785). Proposed for M2 (open decisions 9.8 and 9.9; 9.9 is the owner's point and what is
set here is provisional):

```cpp
namespace gprs {
namespace device {

struct state_build_bytes_t {
  size_t inputs      = 0;  // input copies on the device
  size_t outputs     = 0;  // output blocks (pinned) or attached managed arrays (managed)
  size_t device_only = 0;  // csc_start_d, csc_size_d
  size_t scratch     = 0;  // sort buffers and the other temporaries of the largest phase
  size_t library     = 0;  // the bound of the libraries' temporary storage in that phase
  size_t peak        = 0;  // largest sum during the build
  size_t host        = 0;  // host arrays of the device-built groups
};

// A function of the sizes, the options and the library version the code was compiled with:
// nothing is read from the machine.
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
- The size plan cannot be read from a table of the engine's arrays alone, because the libraries
  ask for temporary storage at run time (`cub_call`, `state_build.cu:393-401`; the performance
  critic's finding 12). So the layout table holds, for each library call, a stated bound as a
  function of the sizes (for the radix sort of N pairs: the measured 8 bytes per nonzero plus a
  constant, to be fixed for both CCCL versions in T7). Before a library call runs, its storage is
  asked from the library with a null pointer, which launches nothing (my statement from memory of
  CUB's two-phase interface; T7 confirms it for both versions). The answer is compared with the
  bound: in an assertion build a larger answer is an assertion; in a release build the build
  returns false with `fallback_t::size_plan`. The sort and the scan are called with buffers of
  the layout table where CUB offers it (double buffers).
- On the managed path the outputs live in device memory while the kernels write them (preferred
  location GPU), 7.2 GB on waipa. They are counted as device bytes in the plan and in the
  measured peak, so that the budget means the same on both paths (the same finding).
- When a device allocation fails, the build gives back what it holds and returns false with
  `fallback_t::device_memory`, as the existing builder does (`state_build.cu:844-850`). With
  `one_block` the failure is known at `begin_build`, before the upload. When the host resource of
  the path refuses a block (a page-locked or a managed allocation), it returns false with
  `fallback_t::host_memory`.
- After a false: with `on_device_failure = host` (default) `build_call_state` builds the state on
  the host on `plain_host_memory()` or `huge_page_host_memory()`, sets `built_by =
  host_after_device`, keeps the seconds of the attempt in `seconds_failed_attempt`, and goes on.
  The host library has no logger (the draft author's grep: its only output is the assertion
  message), so the "logged warning" is the field of the report, and the tools print one warning
  line to standard error for it. With `on_device_failure = error` `presolve` returns at once with
  `status_t::failed` and the report filled; the tool ends with exit code 3. (`failed` is today
  "an assertion in this project and is never returned", `presolve.hpp:440`; its comment gets the
  new case.)
- The result bits do not depend on which side built the state, so the fallback changes time only
  (PLAN:186).
- The tests: `state_build_bytes(...).peak` is at least the measured `device_bytes_peak` of every
  build of the unit test and of the gate, with both CCCL versions (mine: a size function that
  undercounts makes the budget worthless); the number of fallbacks in every gate series is zero.

---

## 4. The kernels

Rules that hold for every kernel of the build:

- No floating-point atomic anywhere (PLAN:67; DESIGN:554-558; the owner: "Use reductions instead
  of atomics if needed"). Integer atomics are allowed where the sum does not depend on order
  (DESIGN:557-558). No library reduction of a floating-point sum (PLAN:124).
- Contraction is off on every source that includes an engine header: `--fmad=false` for nvcc and
  `-ffp-contract=off` for the host compiler, for a CUDA source written as
  `-Xcompiler=-ffp-contract=off` (AM-44 (a), PLAN:516). The only fused multiply-add of the fold is
  the explicit one of `two_prod` (`numerics.hpp:57-62`). No array comparison of M2 can see a
  missing `--fmad=false`: the fold has no product that a compiler fuses except through `two_prod`,
  whose product is used twice, and M0 measured the fold equal even with nvcc's default
  contraction (PLAN:518). The flags check of T12 is the only guard for contraction in M2 and must
  stay (the identity critic).
- No stored double is a NaN, and a comparison of arrays fails on a NaN (AM-45, PLAN:526). A
  well-formed model has no NaN (`state_build.cpp:34-44`), so a NaN in a built array is a defect.
  No maximum of two zeros of unknown sign through `fmax` (AM-45): the fold uses the written
  comparison of the host, and its operands are never -0 (section 4.6).
- A kernel takes pointers and lengths, its scratch included (section 3.6).
- Every kernel forms thread indices, entry positions and slots in 64 bits, as the existing
  kernels do (`state_build.cu:218, 231, 249`). No test of the gate can reach a 32-bit thread
  index or a 32-bit position: positions switch to 64 bits only above 4.29e9 nonzeros
  (`state_build.cu:782`), and the thread index of the lane-group kernel, which is at most the
  number of nonzeros plus the number of empty rows, passes 2^31 only for a model of more than
  2^31 nonzeros or about as many rows; neither fits the device. So the rule is kept by the source: the review of
  T9, T10 and T11 checks it line by line (the performance critic's finding 10). The M0 prototype
  forms its warp index in 32 bits (`m0_kernels.cu:508` on `origin/m0/device-kernels`); that line
  is not taken over.
- Every kernel variant is benchmarked before it replaces the current one, and the tests use MIP
  variable types (the review rules of cuOpt PR 2372, PLAN:147; DESIGN:530-550). Sections 4.9 and
  4.10 say how.

How every array is tested against the host, bit by bit. Three levels, the same for all kernels:

1. The unit tests of the device project build each of their small models on the device and
   compare every device-built array with the array of `state_t(model, tol)`: the lengths first,
   then the bytes by `memcmp` (today `reference.hpp:101-144` does this for eight arrays; it grows
   to all arrays of the delivered groups). They run on both memory paths, with both forms of the
   device memory, with each variant at each of its values while the others are at their defaults,
   and with 20 fixed random combinations of the variants; with poisoned device outputs; and on a
   host resource of the test that fills every block it hands out with 0xff in every build, so
   that an element the landing did not copy is not the zero that new memory from the system holds
   (the identity critic's finding 3: zero is the right value of most elements of `inf_count`,
   `inf_slot`, `row_singletons` and often `lo`). A planted fault per group must be reported in
   the arrays it touches and in no other (today `fault_t::reverse_column` and `drop_lock`,
   `state_build.hpp:49-57`).
2. The comparison tool of section 6.2 does the same for whole states on the 240, the 40 and the
   hand-made models, three times per path: all arrays of the state, also the ones the host fills,
   and the two mask arrays, which the hash leaves out.
3. The hashes of a whole presolve with the device forced equal those of the base engine (section
   6.3). This level does not replace level 2 for any instance. The state hash leaves out the two
   mask arrays `pending`, `lane_scratch`, `slot_visits`, the value and twin of a dead slot and
   every slot behind `used` of its line (`hash.cpp:64-100, 137-139`, read for this text). And no
   stored hash is taken at the build: the first phase hash is taken after the start step, which
   rewrites activities, and a call that is infeasible in the start step has no phase hash at all
   (`presolve.cpp:467-468, 483`). What ties the built state to the base engine is the build hash
   of section 6.3.

The models of the unit test that are not well-formed on purpose (rows in random order, rows in
decreasing column order, duplicate entries twice; `state_build_test.cpp:490-500`): for them the
eight old arrays are compared with the host loop of `reference.hpp:25-64` as today, in both
builds. The 13 new arrays are compared with `state_t` in the release build only (its constructor
does not rely on the order inside a row, and it stops at `gprs_assert(well_formed(model))` in the
assertion build, `state_build.cpp:261`), and are not compared in the assertion build. The test
prints which arrays it compared for each model (the identity critic's finding 5).

Tolerances (the identity critic's finding 8). Every model of the unit test is built with
`tol.infinite_term` = 50, 1e20 (the default) and 1e300 on the device and compared in all arrays.
The option is set by the campaign tool (`G/tools/gprs_numeric.cpp:217`) and by a host test, while
the gate runs default options only; a kernel that used 1e20 would pass every clause of the gate
and build another state for any other value. The identity is stated for a finite limit that no
sum of a row can overflow; above it a lane can become a NaN, whose bits are outside the identity
(AM-45, PLAN:526), and the comparison reports it.

### 4.1 Upload (exists; two more arrays)

`view_input` for each input (section 3.3); on both paths of M2 it is a `cudaMemcpyAsync` from the
model's vector into a device block, on the context's stream (today the function `upload` of
`state_build.cu:543`). New: `col_lower` and `col_upper`; with `host_part = device` also `cost` and
`col_type`. No arithmetic.

### 4.2 Column counts and column starts (exist)

- `column_counts_kernel` (`state_build.cu:247-251`): one integer `atomicAdd` per entry on the
  count of its column. Independent of thread timing because integer addition is associative and
  commutative. A column has at most R entries, so the count fits int32.
- `cub::DeviceScan::ExclusiveScan` over the counts with a 64-bit accumulator gives the starts
  (`state_build.cu:458-461`): a library scan of integers.
- Outputs: the device-only blocks `csc_size_d` and `csc_start_d` of C + 1 elements; their first C
  elements land as `csc.size` and `csc.start` (section 2.2). Inputs: `col`, N, C.

### 4.3 Transpose with both twin arrays (exists)

- The entry positions 0, 1, 2, ... are sorted by column with `cub::DeviceRadixSort::SortPairs`,
  which is documented as stable (`state_build.cu:474-477`; `state_build.hpp:30`; that it is
  stable in both CCCL versions is from the header's comment, not from the CCCL sources). A stable
  sort of ascending positions by column is the sort on the unique key (column, position), so the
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
  builds (`scope_code.md`, 2.10), all with CUB 3.6.0.

### 4.4 Locks (exist; one variant added)

- `finite_sides_kernel` gives two bits per row (`:312-319`); `locks_kernel` lets a thread own 32
  slots of the column store, sum its locks locally and add them to the column with an integer
  `atomicAdd` when it leaves the column and at its end (`:323-355`). Integer sums: independent
  of order. It reads `csc_start_d[col + 1]`, which is why that block has C + 1 elements.
- The kernel adds also when its local sum is zero (`:340-341, 353-354`). The review rule "one
  integer atomic only if its local count is nonzero" is worded for the counts of infinite terms
  (DESIGN:540-541), and the pattern is the same. Variant `lock_adds_t::when_nonzero`,
  benchmarked against the current kernel; it replaces it only if it is not slower (mine: the same
  rule applied to the same pattern; it changes no bit).

### 4.5 Singleton counts of rows (new)

`row_singletons[r]` is the number of columns of size 1 whose entry lies in row r (section 2.1).
Inputs after the transpose: `csc_size_d`, `csc_start_d`, `csc_index`. Two forms give the same
integers:

- `singletons_t::column_map`, the form of the plan ("singleton counts of rows by a map over
  columns", final.json:8): the output is zeroed; a thread per column tests `csc_size_d[j] == 1`
  and then adds 1 to `row_singletons[csc_index[csc_start_d[j]]]` with an integer `atomicAdd`.
  Only columns of size 1 make an atomic. Independent of order: an integer sum.
- `singletons_t::in_fold`: the fold of section 4.6 already visits every entry of a row; each
  thread also counts its entries whose column has `csc_size_d == 1`, and the count goes with the
  other integer counts of the fold. No write to shared memory outside the row's own group.

Both are built and benchmarked; the default is `column_map` unless `in_fold` is faster (PLAN:147).
Test: the three levels above; the unit models need rows with zero, one and many singleton columns,
a fixed singleton column (lower == upper, which still counts) and an empty column (size 0, which
does not); a planted fault `fault_t::singleton_plus_one` is reported in `row_singletons` only.

### 4.6 The fold of both activities in lane order (new)

What the host does, and what the device has to reproduce in every bit
(`G/include/gprs/numerics.hpp:154-170`; `G/src/state_build.cpp:75-242`, both read for this text):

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
thread per lane and a tree of fixed shape.

What M0 measured, in its own reach (the identity critic's finding 10). The lane fold on a device
differed from the engine's activities on 0 of 38,731,171 rows per pass and variant (PLAN:474);
that comparison was of `hi`, `lo`, the largest term, the count capped at 2 and the rank of one
infinite entry, on 50 instances. The exact int32 count was compared on 3,040 generated rows only.
`inf_slot` as a sum and `updates` have never been compared on a device. M2 is the first
comparison of 6 of the 12 activity arrays on real instances.

Why the device form gives the host's bits although its text differs, as the identity critic
followed it against the host code: (1) the first term: `dd_add_product` on a lane that starts at
(+0, +0) gives the pair of the host's first-term form in every bit for a product of +0, -0 or a
finite value, and every finite term has a finite product while `tol.infinite_term` is finite; (2)
empty lanes: `dd_add(x, (+0, +0))` returns x in every bit when no part of x is -0, and no part of
a lane is ever -0 (`state_build.cpp:68-72`); (3) an infinite term enters as `a * 0.`, which is -0
for a negative coefficient, changes no bit of a lane, and `fabs` makes it +0 for the maximum; (4)
the sum and its exact error are the same for both orders of the arguments of `dd_add` when no
operand is -0.

Where compensated sums are needed for the host's bits: in `hi` and `lo` of both sides and nowhere
else in the build. Every lane is a compensated accumulator and every merge is `dd_add`. The other
eight activity arrays are integer sums and one maximum.

The device form (PLAN:88, PLAN:132, final.json:8; the shape of the M0 prototype,
`m0_kernels.cu:499-622` on `origin/m0/device-kernels`, with the changes named below):

- Rows up to 64 entries ("light rows", six classes by lane count 1, 2, 4, 8, 16, 32, that is
  rows of 0 to 2, 3 to 4, 5 to 8, 9 to 16, 17 to 32 and 33 to 64 entries): a row is folded by a
  group of `lanes` neighbouring threads of one warp. Thread l of the group adds entry l and, if
  it exists, entry l + lanes; the tree runs over warp shuffles, thread l adding what thread
  l + off holds; thread 0 writes the row's outputs. One launch covers the six classes. Variant
  `light_rows_t::one_thread`: one thread per row with its lanes in registers (measured in M0 as
  slower in every length class, `scope_m0.md`, 1.5; it is the variant the default is benchmarked
  against).
- Rows above 64 entries ("heavy rows"): one block of 256 threads per row, thread l is lane l and
  adds the entries l, l + 256, l + 512, ...; the lanes go to shared memory and the tree is walked
  by the block, one level between two barriers. All 256 lanes are merged, also the empty ones of
  a row below 256 entries.
- Rows above 8,192 entries are folded by the same block kernel in M2: this is today's order
  (`long_row_order` in its old position, PLAN:473, 565). It costs 1.3 to 2.5 ns per entry, 9.48
  ms for the row of 3,732,481 entries of neos-4332810-sesia (PLAN:566). The chunk form is M3's
  and changes stored words. The plan decides this (section 9, "Decided by the plan").
- The scheduling: the kernels need the rows by length class. A map gives the class of every row
  (0 to 5 for the light classes, 6 for heavy rows) from `row_start`; a stable sort of the row
  indices by class gives the list; the seven class counts are read back to the host (56 bytes),
  because the launches need them. It is the one read-back of the build before the landing. The
  list is a temporary of the build. Its order cannot change a result, because every row writes
  only its own outputs. The persistent scheduling lists of the device state are M6's (PLAN:132:
  made "after a build, a rebuild or a column merge").
- The value functions come from `numerics.hpp` (`two_prod`, `dd_add_product`, `dd_add`,
  `is_infinite_term`, `min_activity_bound`, `max_activity_bound`, `activity_lanes`, the two lane
  constants), called unchanged. They need the host-and-device macro, which is on
  `origin/m0/bits` and not at the head (T1). The kernel gets `tolerances_t` by value and calls
  `is_infinite_term`; it does not rewrite the comparison.
- One term of one side is a small function of values in a device header, taken from `fold_term`
  of `device/test/bits_fold.hpp` on `origin/m0/bits` (read for this text), with the slot in the
  place of the rank. Until M3 writes the fold once, two things therefore exist twice: the term
  function (host `add_term`, `state_build.cpp:75-97`; device `fold_term`) and the composition
  (which entry to which lane, the tree). The three levels of bit comparison are the tie, and the
  register entry of T10 names both (the fidelity critic's finding 13). M2 does not rewrite the
  host fold: M3 writes the fold "into the fold of numerics.hpp as one function for both
  executors, before the host fold is fixed" (AM-49, PLAN:565), and a change of the host's hot
  fold functions would risk the host's seconds (AM-70 (b), PLAN:857).

The integer outputs and the maximum:

- `inf_count` (int32, exact) per side. Default `fold_counts_t::atomic_when_nonzero`, the form
  the review of PR 2372 asks for (PLAN:147: "counted in the scan with one integer atomic only
  when nonzero"): in the block kernel every thread counts during its one scan and makes one
  integer `atomicAdd` per side on a counter of the block only when its own count is not zero. In
  a lane group of a warp the counts go through the same shuffle tree as the sums ("the thread
  group that owns the row reduces", AM-16, PLAN:301). Variant `fold_counts_t::tree`: the block
  kernel also takes the counts through its tree. Both forms are integer sums: independent of
  order. In M0 the atomic form was the faster of the two for rows of 65 to 8,192 entries; the
  fitted lines of M0 can order two variants, they are not what the fold will cost: the audit
  found that they understate the measured seconds of the fold by 2.6 times in the sum, and M0
  timed another output form (the performance critic's finding 16).
- `inf_slot` (int64) per side: the sum of the slots of the infinite terms; the slot of entry k
  of row r is `row_start[r] + k` at the build. The sum is kept in 64 bits in every accumulator:
  in the term function, in what a lane group shuffles, and in the counter of the block (the
  identity critic's finding 2). The block counter is `unsigned long long` and is added to with
  `atomicAdd(unsigned long long*, ...)`: nvcc 12.9.86 has no `atomicAdd` for a signed 64-bit
  integer (`m0/bits.json`, "long long: Min, Max, And, Or, Xor; unsigned long long: all but Sub",
  read for this text). The sum is written to the int64 array unchanged: the same bits as the
  host's signed sum, which stays far below 2^63 for every model that fits a machine. The
  accumulator of the M0 prototype (`fold_acc_t`, a 32-bit rank "modulo 2^32", `m0_ops.hpp:186-194`;
  `__shared__ unsigned rank[2]` in `fold_block_atomic_kernel`, `m0_kernels.cu:628`) is not taken
  over.
- In the block kernel thread 0 reads the shared counters only after a barrier that every thread
  passes after its atomic adds (the identity critic's finding 7 names the race of the other
  order).
- The type of the counts is int32 in M2, not uint16: the gate compares today's `inf_count`, and
  "the count type follows the activities switch: exact int32 counts in the position incremental"
  (AM-16, PLAN:301). The counts stay in arrays of their own, separate from `hi` and `lo`, as the
  review rule asks. The two uint16 arrays capped at 2 and the rank of the single infinite entry
  belong to the state without history (M3 on the host, M6 on the device). The plan decides this;
  that M2 so departs from the letter of the owner's review rule goes on the list for the owner
  (open decision 9.2).
- `updates` = n minus the count of infinite terms of the side, written by the thread that writes
  the row. It equals the host's count of finite terms (`state_build.cpp:96`).
- `max_term`: a maximum over the lanes with the host's written comparison, taken through the
  tree. It does not depend on order: every operand is `fabs` of a finite product or of `a * 0`,
  so it is finite, not a NaN and never -0, and the maximum of such values is one value whatever
  the order.

Tests of the fold, beside the three levels above (PLAN:147 "tests with MIP variable types";
AM-16 "New step-equality cases: 65,535, 65,536 and 65,537 infinite terms", PLAN:301):

- Column types and the bounds for which the type matters. The type of a column is no input of
  any device kernel, so integer and binary columns with the bounds [0, 1] change no device-built
  array. The fault to exclude is a fold on the bounds that the start step rounds
  (`presolve.cpp:152-155`) instead of the bounds as given. So the models have integer columns
  with fractional bounds ([0.5, 2.5]; [1.2, 1.9999999]), bounds of -0.0, binary and continuous
  columns, and one whole presolve through the device-built state on these models with the phase
  hashes compared with the host's (the identity critic's finding 9). Today every model of the
  device test has continuous columns with bounds [0, 1] only (`state_build_test.cpp:68-75`).
- Bounds: finite, minus and plus infinity on either side, lower == upper, lower > upper (the
  model contract allows it, `state.hpp:22`), zero bounds with coefficients of both signs, bounds
  that make |a * bound| just below, exactly at and just above `tol.infinite_term`.
- Row lengths at every border of the lane count and of the kernels: 0, 1, 2, 3, 4, 5, 8, 9, 16,
  17, 32, 33, 64, 65, 255, 256, 257, 8,192, 8,193, 20,000, and one row above 65,536 entries.
- Counts of infinite terms of 0, 1, 2, 65,535, 65,536 and 65,537 in one row, on each side. These
  keep the sum of ranks below 2^32 (the ranks 0 to 65,536 sum to 2,147,516,416), so two more
  cases force a slot sum above 2^32: one row with 100,000 infinite terms on each side, and one
  row with 65,537 infinite terms that starts at a slot above 2^17 (the identity critic's finding
  2: a kernel that sums ranks in 32 bits passes the first six cases).
- Coefficients of extreme magnitude and rows whose terms cancel, so that `lo` carries the value.
- A model with many heavy rows that hold infinite terms, built 100 times; every build must be
  equal (a race in the block kernel gives a wrong count now and then; the identity critic's
  finding 7).
- A planted fault `fault_t::fold_merge_order` (the lanes merged one after the other instead of
  by the tree, the wrong fold of the M0 bit test, `bits_fold.hpp`) must be reported in the four
  arrays `hi` and `lo` of both sides and in no other.
- Every model through both memory paths and every variant of section 4.9.

The test above 2^31 nonzeros (`state_build_test --big`; the identity critic's finding 4 and the
performance critic's finding 10). It is the only test with slots above 2^31, because the largest
instance of the sets has 256,963,402 nonzeros. Today it compares the eight old arrays against the
host loop on a model with bounds [0, 1] and no infinite term (`state_build_test.cpp:370-441`), so
every `inf_slot` is 0 and a kernel that forms the slot of an entry in 32 bits would pass. In M2:

- The model has rows of 33 entries (the largest light class) and some heavy rows, and columns
  with an infinite bound, so that rows whose slots lie above 2^31 have one, two and many
  infinite terms on each side: the slots then need more than 31 bits and their sums more than
  32.
- Its nonzero count is the largest that `state_build_bytes` gives for the free memory of the
  device less 2 GB, and at least 2^31 + 2^20. With M2's outputs a model of 2^31 nonzeros needs
  about 143 to 145 GB of a GPU with 150.8 GB (the performance critic's estimate; the fold's
  temporaries are allocated after those of the transpose are given back, which the phases of the
  layout table do). If the complete build does not fit above 2^31, the test runs in two builds
  through the field `groups` of the variants: the column store with the locks and the singleton
  counts, and the activities alone, which need the inputs and 84 bytes per row.
- It builds all 21 arrays of groups 1 to 4. The reference is `state_t` of the same model. To fit
  the host memory (model and one state are about 56 bytes per nonzero at 33 entries per row, and
  two whole states with the model would need about 200 GB of the node's 251 GiB), the test keeps
  of the host state one 64-bit hash per piece of 2^20 elements of each array, frees the state,
  and compares the device-built arrays piece by piece (mine: a comparison by hash is weaker than
  `memcmp` in principle; this test is not a gate clause of the plan, and its purpose is the
  width of an index).
- It runs under the node lock with nothing else on the GPU, once per memory path that fits. The
  report states the device and host bytes it needed. The run counts only if every build returned
  true and every array was equal: "the device has not the memory" (exit code 1 today,
  `state_build_test.cpp:414-417`) is a failed gate item, not a pass.

### 4.7 Landing

On the pinned path the host arrays of the device-built groups are made as `host_arrays` says, and
`host_access(read)` issues one `cudaMemcpyAsync` per output into them; `csc.start` and `csc.size`
land the first C elements of their device-only blocks through `copy_out`. On the managed path
nothing is copied to the host; the two arrays are copied device to device. Then the arrays are
moved into the state by the constructor of section 3.2. No arithmetic; the bits are the device's.

The four positions of `host_arrays` (section 3.5) and why all four are measured (both the
fidelity and the performance critic; `R/*.review*.json`, read for this text):

| Instance | zero fill, then copy (s) | copy into untouched memory (s) | with huge pages: zero fill, then copy | untouched |
|---|---|---|---|---|
| neos-5116085-kenana | 0.0283 | 0.0490 | 0.0177 | 0.0219 |
| usafa | 0.1953 | 0.2351 | 0.0908 | 0.1158 |
| neos-4535459-waipa | 3.1026 | 3.7735 | 1.3503 | 1.7344 |

(Download seconds with the sizing inside, CUB 3.6.0, a machine without a name. The critic has the
same for a2864-99blp and sesia: slower in ten of ten cases, by 20% to 73%.) So a copy into memory
that nobody touched, which is what "no zero fill" gives when nothing else is done, was the slowest
form, and pages made by the host before the copy the fastest without huge pages. Today's builder
sizes the result vectors, which writes them, and then copies (`state_build.cu:612-618`); that is
the current form, `zero_filled`, and it stays in the benchmark as the baseline (PLAN:147). The
position `prefault` is the fastest measured form with the redundant write of every byte taken
out. Each position is measured with and without `huge_pages` (not `locked`, section 3.5), and on
the managed path with and without `managed_prefetch` (`cudaMemPrefetchAsync` to the host before
the host's first read).

What "no zero fill" removes, so that the content line of the plan invites no wrong expectation: a
page of new host memory is zeroed by the system when it is first touched, in every position. "No
zero fill" removes the second, user-space write only; the 0.39 to 0.45 s per GB of page creation
(PLAN:692) stays in every position except with huge pages (2.70 s to 0.95 s for the sizing on
waipa) and with a pool (M6). Whether a managed page is zeroed at its first population was not
checked.

The default is chosen on the seconds of a whole call, not on the state build alone (the
performance critic's findings 3 and 4): a position can win the state build and lose the call, for
example page-locked arrays when the column store grows (`move_column_to_end` doubles the three
slot arrays, `state_ops.cpp:179-181`; a page-locked block of the doubled size is created and
locked in full, 10.3 GB on waipa at the first column move) or when the state is released.
Section 4.10 has the rule.

### 4.8 Constants, derived sizes and copies of the input on the device (new; the owner's rule)

The owner: "all methods that can be parallelized should be on GPU", and "What stays on the host
needs a measured reason" (DESIGN:182-186, 197-198). The plan's device state build has "list masks
by a fill" (final.json:8). The draft kept groups 5 and 6 on the host because "a device fill adds a
download of the same bytes". That reason does not hold on the managed path, where nothing is
downloaded, and it was no measurement on either path (the fidelity critic's finding 4). So M2
builds the other form and measures it:

- `host_part_t::device`: the device delivers groups 5 and 6 as well. Group 5: fills of a
  constant (`row_alive` 1, `row_version` 0, `col_status` live, `implied_lower` -inf,
  `implied_upper` +inf, the two row arrays -1, the two version arrays 0) and maps
  (`csr.size[i] = row_start[i + 1] - row_start[i]`, copied to `csr.used`, `csr.capacity` and
  `row_free_size`; `csc.used` and `csc.capacity` copied from the first C elements of
  `csc_size_d`). Group 6: the nine copies of the input, taken from the input blocks. Every one is
  a map in which a thread writes its own elements; no atomic, no sum.
- `host_part_t::host`: the host writes groups 5 and 6 while it creates their pages, as today.
- `host_part_t::automatic`, the default: `device` on the managed path, `host` on the pinned path,
  until the benchmark of T13 has measured both positions on both paths. On the managed path the
  device writes in place; on the pinned path the position `device` downloads the bytes it
  computed, which is expected to lose, and the register entry of section 8.2 then holds the
  measured figure per size class instead of an argument.
- The work lists and their masks stay host work in both positions; the reason is one of
  planning, is named as such in section 8.2, and is on the list for the owner (open decision
  9.6).

Tests: the three levels; the comparison of level 1 covers all 45 arrays in the position
`device`; a planted fault `fault_t::fill_wrong_constant` (one implied bound array gets 0) is
reported in that array only. If the orchestrator leaves this task out (open decision 9.7), the
work of groups 5 and 6 is device work put off to M6: it is recorded under A14 without a measured
figure and is listed for the owner.

### 4.9 Variants and their defaults

| Choice | Default in the code before T13 | Other values | Why this default before M2 measures |
|---|---|---|---|
| transpose | `radix_sort` | `cusparse`, `scatter_sort` (bench and test only) | stable by documentation; the current engine path (AM-36) |
| lock adds | `always` (the current kernel) | `when_nonzero` | the current one stays until the variant is measured (PLAN:147) |
| singletons | `column_map` | `in_fold` | the plan's wording (final.json:8) |
| light rows | `lane_groups` | `one_thread` | faster in every length class in M0 |
| counts in the block kernel | `atomic_when_nonzero` | `tree` | the review rule of PR 2372 |
| device memory of a build | `per_array` (the current form) | `one_block` | the current one stays until measured |
| host arrays, pinned path | `zero_filled` (the current form) | `prefault`, `untouched`, `locked`; each but `locked` with `huge_pages` | the current one stays until measured |
| host part | `automatic` (pinned: host; managed: device) | `host`, `device` | section 4.8 |
| managed path | no prefetch | `managed_prefetch` | functional only (PLAN:135) |

Every value gives the same bits; the unit tests run all of them (level 1).

### 4.10 The benchmark of the variants (PLAN:147)

A new runner `G/device/bench/run_state_build_m2.sh` runs, under the node lock, one process at a
time, every value of every choice against the default on a fixed list: the 15 instances of the
stored runs (71,477 to 256,963,402 nonzeros) and the six instances of the 240 between 878,812 and
1,233,372 nonzeros, where the stored runs have none (the draft author's count from
`G/testbed/benchmark240.json`).

Two regimes, because they answer different questions (the performance critic's findings 3, 4 and
6):

- The seconds of a single kernel (transpose, lock adds, singletons, light rows, counts) are taken
  by `G/device/bench/state_build_bench.cpp` as repetitions in one process, each the smallest of
  five, with the device memory in the form `one_block`, so that no allocation call sits inside a
  kernel's interval.
- Every choice that involves host memory or the memory of the build (`host_arrays`, `huge_pages`,
  `host_part`, `managed_prefetch`, `device_blocks`, the memory path) is taken as the gate takes a
  call: one process per run, the context and the warm-up before the one timed call of
  `gprs_presolve_device --state-build device`, five processes per value and instance,
  alternating with the default. The existing bench times builds "in a process that has built
  before" and says itself that this is not what a presolve call gets
  (`state_build_bench.cpp:28-32`); for the sizing of the host arrays the first build of a process
  costs up to 63% more than a repeated one in the size range of the crossover (kenana 0.0372 s
  against 0.0228 s, `R/*.review.quiet*`, the critic's reading), and the host resources differ in
  exactly this. The figure that decides is the whole-call seconds plus `seconds_release`; the
  state seconds and the columns of section 3.7 are printed beside it.

`G/device/bench/state_build_m2_table.py` prints one table per choice, with the smallest, the
median and the largest of the five, and that every run was bit-equal to the host. A value replaces
a default only when it is faster in the sum and on no instance slower by more than the larger of
5% and 2 ms (the rule of AS-307, PLAN:119). The tables go into the report of the milestone, the
chosen defaults into the register, and the time clauses of the gate run with the chosen defaults.

### 4.11 The launch functions of the new kernels

So that the new kernels can be written and tested before the memory interface exists, and by
other people than the one who builds it, their entry points are fixed first (T12 creates the files
with empty bodies; section 11). They are internal to the device library, declared in
`G/device/src/kernels.hpp`, and have the form of section 3.6: the stream, device pointers with
their lengths, the scratch as a pointer with a length, the variants; beside each a function that
gives the bytes of scratch from the sizes.

```cpp
namespace gprs {
namespace device {

// One side of the activities on the device: six arrays of R elements.
struct activity_out_t {
  double* hi; double* lo; int32_t* inf_count; int64_t* inf_slot; double* max_term;
  uint32_t* updates;
};

// Section 4.5, column_map. Zeroes row_singletons and counts.
void launch_singletons(void* stream, int32_t nrows, int32_t ncols,
                       const int32_t* csc_size_d, const int64_t* csc_start_d,
                       const int32_t* csc_index, int32_t* row_singletons);

// Section 4.6. row_singletons is null unless the variant in_fold counts them here; csc_size_d
// is read only then. Reads the seven class counts back once.
size_t fold_scratch_bytes(int32_t nrows, const build_variants_t& variants);
void launch_fold(void* stream, int32_t nrows, int64_t nnz,
                 const int64_t* row_start, const int32_t* col, const double* value,
                 const double* col_lower, const double* col_upper, tolerances_t tol,
                 const int32_t* csc_size_d, activity_out_t min_out, activity_out_t max_out,
                 int32_t* row_singletons, void* scratch, size_t scratch_bytes,
                 const build_variants_t& variants);

// Section 4.8, group 5: the constants and the derived sizes. The copies of group 6 are
// copy_out() calls of the build and need no kernel.
struct derived_out_t;  // the 15 device pointers of group 5, named as in section 2.1
void launch_fills(void* stream, int32_t nrows, int32_t ncols,
                  const int64_t* row_start, const int32_t* csc_size_d, const derived_out_t& out);

}  // namespace device
}  // namespace gprs
```

A test of a kernel uploads a model into device blocks it allocates itself, calls the launch
function, downloads the outputs and compares them with the arrays of `state_t(model, tol)`
(`G/device/test/device_arrays.hpp`, a small helper of the tests that T12 adds).

---

## 5. Tasks

The work is done on a branch of the fork that starts at `d2e49ffc3` (proposed name `gpu-s1-m2`),
one commit per task, so that each task can be reviewed and attacked alone. Every task ends with
the host unit tests passing in the release and the assertion build on the Mac
(`G/build_host_local.sh`) and, where it touches device code, with the device tests passing on the
node. The register entries are written when the task is done (DESIGN:171-176: every assumption
with its switch; AM-35, PLAN:423: an assumption gets "a switch or a stated reason why none can
exist"). The highest entry at this head is AS-533; new entries take the next free numbers at the
time of writing, because the repair's milestones add entries too. No task writes a register entry
for a decision of section 9 by itself: T16 holds the table of those (section 9, first paragraph).

Sixteen tasks. T1 to T6 and T15 are host work, T7 to T13 device work, T14 the scripts of the gate,
T16 the rebase and the gate. Section 11 says which can be built at the same time.

### T1. The host-and-device macro on `numerics.hpp`

- Changes: `G/include/gprs/numerics.hpp`: the macro `GPRS_HD` (empty in a host build,
  `__host__ __device__` under nvcc) and its use on the functions of that header, taken from
  `origin/m0/bits` (`4f51bfbec`).
- Depends on: nothing.
- Why here: the fold kernel calls these functions on the device; the plan gives the macro to M1
  (AM-46 (e), PLAN:537), M2 runs beside M1 (PLAN:746), and B does not hold M1's work (section
  1.2). Open decision 9.21.
- Tests: the host unit tests (the macro is empty there). The header compiles under nvcc with both
  contraction options (seen in T10 at the latest).
- Switch: none (no behaviour). Register: none; the history entry says that this commit and M1's
  meet when the two milestones are merged, and that the later one drops its copy.
- Done when: the host tests pass and no host object file changes its code (the macro expands to
  nothing; compared with `nm --size-sort` of the objects before and after).

### T2. The memory resource of the host library

- Adds: `G/include/gprs/memory.hpp`, `G/src/memory.cpp`, `G/tests/test_memory.cpp`.
- Depends on: nothing.
- Content: section 3.1, with `reserve`, `create_pages` and `state_array_bytes`.
- Tests: blocks are aligned to 64 bytes; the counters follow allocate and deallocate, also from
  two threads; after a `reserve` the following allocations are parts of one block, an allocation
  that does not fit is a block of its own, and the block goes back when its last part does; a
  block of the huge-page resource of 64 MiB is usable and, on Linux, the test prints the
  `AnonHugePages` figure after touching it (printed, not asserted: the system may refuse); a block
  below 2 MiB without a reserve comes from plain memory; on the Mac the huge-page resource hands
  out plain blocks; `create_pages` leaves every page resident (Linux: `mincore`).
- Switch: `huge_pages` (the option itself arrives with T5; the resource is selected by it).
- Register: AS-308 is extended (the interface exists; the switch `huge_pages` exists); a new
  entry for the form of the request (own mappings with `madvise`, off by default; alternative:
  the glibc tunable for the whole process, or reserved huge pages; open decision 9.15).
- Done when: the tests pass on the Mac and on the node, and `memory.cpp` compiles in cuOpt's
  build (step `adapter_build` of `G/cuopt_runs/build_against_engine.sh`).

### T3. The array type, and the state on it

- Adds: `G/include/gprs/array.hpp`, `G/tests/test_array.cpp`.
- Changes: `G/include/gprs/state.hpp` (the member types of `line_store_t`, `activity_t` and
  `state_t`; a pointer to the resource; the constructor with a resource),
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
- Its effect on the host's seconds is measured in this task and not for the first time at the
  gate (the performance critic's finding 11): an off series of its own on the node, the commit
  before against the commit, the 240, four passes in the order ABBA, one process at a time under
  the lock, whole-call seconds within 1.02 in every one of the six size classes; and a comparison
  of the symbol sizes of the rule and state objects between the two builds (`nm --size-sort`),
  which is how the audit of the run m0b found a lost inline (PLAN:848). A miss is repaired in
  this task.
- Switch: none: a change of the source. Register: a new entry (the state arrays are the engine's
  own array type on a memory resource; `resize` keeps value initialisation; no switch can exist,
  the alternative is a `std::vector` with an allocator, open decision 9.18).
- Conflicts: none expected; neither repair branch touches these files (`scope_code.md`, 5.1).
- Done when: all host tests pass in both builds on the Mac and on the node, the hashes above are
  equal, the off series holds, the cuOpt adapter still compiles, and the device project still
  builds and passes its test.

### T4. The comparison of two states, array by array

- Adds: `G/include/gprs/state_compare.hpp`, `G/src/state_compare.cpp`,
  `G/tests/test_state_compare.cpp`. No existing file is changed.
- Declarations:
  `template <typename F> void for_each_state_array(state_t& st, F&& visit);` calls
  `visit(name, array)` for each of the 45 arrays of section 2.1 and for each list and mask; it is
  the one list of the members.
  `bool compare_states(const state_t& a, const state_t& b, std::string& report);` walks that
  list: for each array it compares the lengths first and then the bytes (`memcmp`), the lists in
  their order, the two masks, the scalars and the length of `lane_scratch`, and reports per array
  the number of differing elements and the first one. A NaN in a floating-point array of either
  state is reported as a failure of its own (AM-45, PLAN:526). The content of `lane_scratch` and
  `slot_visits` are not compared.
- A guard at compile time: `state_compare.cpp` holds `static_assert(sizeof(state_t) == ...)` with
  the comment that a new member needs a line in `for_each_state_array` or in the list of
  scalars. So a member that the base engine or a later milestone adds to `state_t` does not
  compile before someone has decided how it is compared (the fidelity critic's finding 5; the
  identity critic's finding 12). If the size differs between the Mac and the node, the assert
  holds one value per platform.
- Depends on: T3.
- Tests: two builds of one model are equal; for every array of the list, one changed element is
  found and named, and so is a changed length; a planted NaN is reported; for every array that
  the hash covers, one changed element changes `state_hash` and is reported by `compare_states`;
  for the two masks it is reported by `compare_states` alone. (The draft's test "equal states
  have equal hashes" holds for any two builds of one model and is dropped.)
- Switch and register: none (a test aid).
- Done when: the tests pass.

### T5. The options, the hook, the constructor that takes arrays, the report

- Adds: `G/include/gprs/state_source.hpp`, `G/tools/state_flags.hpp`,
  `G/tests/test_state_source.cpp`.
- Changes: `G/include/gprs/presolve.hpp` (the struct `state_options_t` above `options_t` and one
  member after `tol`; `state_build_report_t`, `seconds_release` and `build_hash` in `result_t`
  next to `seconds_state`; the second `presolve`; one sentence on `status_t::failed`),
  `G/src/presolve.cpp` (the function `presolve`, lines 574 to 591: `build_call_state`, the timed
  release, the build hash), `G/include/gprs/state.hpp` (`built_group`, `built_arrays_t`, the
  third constructor), `G/src/state_build.cpp` (the three constructors become one body),
  `G/tools/gprs_presolve.cpp` (one include, one call in the flag loop, the keys of section 3.7).
- Depends on: T3, T4.
- Content: sections 3.2 (third constructor, all six groups), 3.5, 3.6 (host half), 3.7, 3.8
  (host half).
- Tests, all without CUDA, with a test source that builds the arrays on the host (it constructs a
  second `state_t` and moves arrays out of it): a state from all six groups equals the host state
  by `compare_states`; the same with every one of the 64 subsets of the groups; a model without
  rows, without columns and without entries through every subset; `presolve` with the source
  gives the result, the build hash and the phase hashes of `presolve` without it on models of the
  test generator (`G/tests/oracle.cpp`) with integer and continuous columns; a source that
  returns false gives the host result with `built_by = host_after_device` and the seconds of the
  attempt in `seconds_failed_attempt`, and `status_t::failed` with `on_device_failure = error`;
  the positions of the switch (below and at the threshold, `host`, `device`); the device seconds
  are 0 for a host build; `seconds_release` is filled on every path.
- The off series of T3 is run again for this task (the commit before against the commit), because
  the constructor's body and the driver change.
- Switches: `state_build`, `state_build_min_nnz`, `huge_pages`, `on_device_failure`,
  `byte_budget`, `memory_path`, `host_arrays` (the last three are read by the device source).
- Register: a new entry for the size switch (default 1.3e6 input nonzeros until the warm
  crossover is measured, final.json:7; it replaces "no switch yet: needs one" of AS-304, is named
  in AS-455 as one of the two things that will set `device_min_nnz`, and names the end test of
  AS-304 that is still owed, section 8.1); a new entry for the behaviour after a failure (default
  host, switch to error; it names the contradiction with AS-288 and the owner's open D7).
- Conflicts: `presolve.hpp` (the repair branches append at the end of `options_t` and edit
  `choices_in_range`; this task adds above the struct and after its first member, and next to
  the seconds of `result_t`); `gprs_presolve.cpp` (a repair branch edits its header comment and
  adds two lines after line 184); `presolve.cpp` (other places than lines 574 to 591).
- Done when: the tests pass in both builds, the off series holds, and the report of
  `gprs_presolve` on a host build differs from today's only by the new keys.

### T6. The row account reserved

- Changes: `G/include/gprs/state.hpp` (the members `row_left` and `row_err` of type
  `array_t<double>`, empty; a comment that names AM-53 and says "not final before Q4"),
  `G/src/state_storage.cpp` (`consistency_error`: each of the two has 0 elements; M3 replaces the
  line by `nrows` in the position on of `row_account` and 0 in the position off),
  `G/include/gprs/state_compare.hpp` (the two enter the list; two empty arrays are equal).
- `row_flags` is not added to `state_t` before Q4 is settled (PLAN:799; AS-531; open decision
  9.5): the repair design puts `row_flags` into `state_t` (REPAIR:59), and if the answer to Q4 is
  "state from the base engine on", the repair's M2 brings its own member, filled and hashed. The
  byte is reserved in the layout table of the device only (T7).
- Depends on: T5.
- Not done: no fill, no switch `row_account`, no entry in a hash. "The account is built once,
  with M3 of this plan, behind the switch row_account" (AM-53 (g), PLAN:610); the arrays enter
  the hashes "in the new position of the switch only" (AM-53 (e), PLAN:608).
- Tests: the existing ones (no hash changes); the size check accepts 0 and refuses another
  length.
- Register: AS-465 gets one sentence (reserved by the device state build: names and size count,
  no fill; the fill at the state build is an item of M3's task list, section 8.1).
- Done when: every stored hash on the Mac is unchanged and the members exist.

### T7. The device context, the image memory with both paths, and the existing build on them

- Adds: `G/device/include/gprs/device/context.hpp`, `.../memory.hpp`, `.../layout.hpp`,
  `G/device/src/context.cu`, `G/device/src/memory.cu`, `G/device/src/self_test.cu` (the empty
  function the context calls), `G/device/test/context_test.cpp`,
  `G/device/test/test_memory.hpp` (the host resource of the tests that fills every block with
  0xff and puts a guard word behind it), `G/device/bench/spmv_ones.hpp`.
- Changes: `G/device/src/state_build.cu` (the session moves into the context; the eight existing
  outputs land in a `built_arrays_t` through `view_input`, `attach`, `copy_out`, `host_access`
  and `detach`; `csc_start_d` and `csc_size_d` become device-only blocks; the four positions of
  `host_arrays`; both forms of the device memory; the timing fills `state_build_report_t`;
  `state_build_bytes`, the library bounds and the budget; the staging transfers go), the device
  header, the bench, the test. `build_state` calls the three launch functions of section 4.11,
  whose files and declarations exist since T12; a group whose launch function still has an empty
  body is not delivered and the host derives it. So T9, T10 and T11 edit no file of this task.
- Depends on: T2, T3, T5 (for `built_arrays_t`, the options and the report), T12 (the list of
  sources).
- Content: sections 2.2 (layout table with all 45 arrays), 3.3, 3.4 without the warm-up, 3.7
  (device half), 3.8 (device half). No new kernel.
- Tests: the context is created and destroyed twice in one process; both paths and both forms of
  the device memory allocate, attach, give access, detach and free without a leak
  (`device_bytes_now` is 0 after each build); the round trip of `release` with a write; the
  managed path forced on the x86 node; the existing 24 models of the unit test and models with
  511, 512, 513, 1,023, 1,024 and 1,025 columns give the eight arrays bit-equal on both paths,
  with each position of `host_arrays`, with and without huge pages, on the test resource, and
  every guard word is unchanged; the four models without rows, columns or entries are built by
  the device and do not fall back; `state_build_test --memory` (the build returns false exactly
  when the device has not the memory, and nothing stays allocated); a byte budget below the plan
  returns false without an allocation; `state_build_bytes().peak` is at least the measured peak
  with both CCCL versions; a library bound that is set too small on purpose gives
  `fallback_t::size_plan` in a release build.
- Switches: `memory_path`, `host_arrays`, `byte_budget` take effect here;
  `build_variants_t::device_blocks`.
- Register: AS-308 is extended (both paths exist; the managed path is forced on x86 in the
  tests; the form of the managed memory as open decision 9.26 sets it); a new entry for the four
  positions of `host_arrays` (provisional `zero_filled`, to be set by the benchmark of T13); a
  new entry for the form of the device memory of a build; one sentence in AS-304 that the staging
  transfers were dropped and why.
- Done when: the tests pass on the node on both paths, and the bench reports the context seconds
  and the columns of section 3.7 for the eight-array build.

### T8. The device source, the device tools and the comparison tool

- Adds: `G/device/src/state_source.cu` (`device::state_source_t`, `device::presolve`, the
  warm-up of section 3.4); `G/tools/presolve_call.hpp` and `G/device/tools/tool_presolve.cpp`;
  the tool `G/device/tools/gprs_state_compare.cpp` (section 6.2); the targets
  `gprs_presolve_device` and `gprs_ident_device`.
- How a tool of the host project gets a device variant without an edit of its source (mine: the
  hash clause needs the tools that produced the stored hashes of the seed list and of the unit
  models with the device forced, section 6.3, and both repair branches change
  `tools/gprs_ident.cpp`): the device project compiles the tool's source with the definition
  `GPRS_WITH_DEVICE` and the compiler option `-include` of `G/tools/presolve_call.hpp`. That
  header includes `<gprs/presolve.hpp>`, declares `gprs::tool_presolve(model, options)` and
  renames the calls of `presolve` in the tool to it. `tool_presolve.cpp` (compiled without the
  renaming) creates one context at the first call, runs the warm-up calls, and calls
  `gprs::presolve(model, options, &source)`. It takes the options of the state build from
  `options.state` and, where an environment variable is set, from `GPRS_STATE_BUILD`,
  `GPRS_MEMORY_PATH`, `GPRS_HOST_ARRAYS`, `GPRS_HUGE_PAGES`, `GPRS_VARIANTS`, `GPRS_FAULT` and
  `GPRS_WARM`, so that a tool that knows no flag of M2 can be forced. At the end of the process
  it writes one line to the file named by `GPRS_DEVICE_SUMMARY`: calls, states built by the
  device, fallbacks by reason, the context and warm-up seconds. `gprs_presolve.cpp` takes the
  flags of section 3.5 and prints the report itself.
- Depends on: T5, T7.
- Tests: `gprs_presolve_device --state-build device` on the unit models and on the 17 local
  dumps copied to the node gives the hash of the host tool (at this point the device delivers
  groups 1 and 2 and the host derives the rest); `--state-build host` gives a report with
  `built_by` host and zero device seconds; `--state-build device` without a device (the host
  tool) ends with exit code 2; `gprs_ident_device random 1 1000` with `GPRS_STATE_BUILD=device`
  prints the lines of `gprs_ident random 1 1000` and its summary says that every state was built
  by the device; the warm-up test of section 3.4; `--fault reverse_column` makes
  `gprs_state_compare` end with exit code 3.
- Register: a new entry for the warm call of the M2 measurements (section 6.4; open decision
  9.16, the owner's point).
- Done when: the tools build on the node and the tests pass.

### T9. The singleton counts of rows on the device

- Changes: `G/device/src/singletons.cu` (the kernel of `column_map` and the body of
  `launch_singletons`; `in_fold` is a flag of the fold of T10). Adds:
  `G/device/test/singletons_test.cpp`.
- Depends on: T12 (the file, the declaration, the test helper). The kernel and its test need
  plain device pointers only (section 4.11), so the task can be built before T7; the delivery
  through `build_state` needs T7.
- Content: section 4.5.
- Tests: section 4.5.
- Switch: `build_variants_t::singletons`. Register: with T13.
- Done when: group 3 is delivered by the device and equal to the host on the unit models, both
  paths.

### T10. The fold kernels

- Changes: `G/device/src/fold.cu`. Adds: `G/device/src/fold.cuh` (one term of one side as a
  function of values; the kernels for light and heavy rows; the class map and the list by
  class), `G/device/test/fold_test.cpp`.
- Depends on: T1, T12. As T9: kernel and test on device pointers first, delivery after T7. T9
  for the `in_fold` variant of the singleton counts.
- Content: section 4.6, with both variants of the light rows and of the counts, the upload of the
  column bounds, the twelve outputs.
- Tests: section 4.6, the `--big` test included.
- Switches: `build_variants_t::light_rows`, `::fold_counts`.
- Register: a new entry (the counts of infinite terms are exact int32 arrays on the device in
  M2; the uint16 form follows the activities switch, AM-16; open decision 9.2); a new entry (a
  row above 8,192 entries is folded by one block in today's order in M2; the chunk order is M3's
  switch `long_row_order`); a new entry (the term function and the composition of the fold exist
  twice until M3 writes the fold once; the tie is the three levels of bit comparison).
- Done when: group 4 is delivered by the device; every model of the unit test is equal on both
  paths in every variant; the planted fault is found; the review has checked every index of the
  kernels for 64 bits (section 4, rules); the test time stays within a few minutes.

### T11. Constants, derived sizes and copies of the input on the device

- Changes: `G/device/src/fills.cu`. Adds: `G/device/test/fills_test.cpp`.
- Depends on: T12; delivery after T7.
- Content: section 4.8.
- Tests: section 4.8.
- Switch: `build_variants_t::host_part`.
- Register: the entry of section 8.2 (what the host still writes in a device state build, with
  the measured figure per size class from T13).
- Done when: with `host_part = device` the device delivers all 45 arrays, equal to the host on
  the unit models on both paths. The orchestrator may leave the task out (open decision 9.7).

### T12. The build rules of the device project

- Changes: `G/device/CMakeLists.txt`: a list variable of the device sources (AM-44 (a): "The
  build files hold the list of the device sources", PLAN:516) and one of the tests; one function
  that gives a target the options (for CUDA sources `--fmad=false -Xcompiler=-ffp-contract=off`
  and, on x86-64, `-Xcompiler=-mfma`; for C++ sources `-ffp-contract=off` and `-mfma` on x86-64),
  called for every target of the project; `CMAKE_EXPORT_COMPILE_COMMANDS`. `-Xcompiler=-mfma`
  gives the host side of a CUDA source the code the engine has for the inline functions of
  `numerics.hpp`: the bits are the same without it (`G/CMakeLists.txt:38-39`), but an
  out-of-line copy from that object can replace the engine's at link time, which is the effect M0
  measured for contraction (PLAN:521; the identity critic's finding 14).
- Adds: `G/device/test/flags_check.py`, registered with CTest: it reads `compile_commands.json`
  and fails when a source of the project lacks its options, and when a source has an option that
  changes arithmetic: `--use_fast_math`, `-ffast-math`, `-Ofast`,
  `-funsafe-math-optimizations` (the host self-test of M0 fails with `-ffast-math`,
  `m0/bits.json` as the identity critic read it). The options are written by hand per target
  today (`G/device/CMakeLists.txt:67, 72, 79`), and a missing one changes bits by link order
  (PLAN:521). Also adds `G/tools/m2_build.sh` (section 7.1).
- Changes: `G/cuopt_runs/build_against_engine.sh`: the device step also builds and tests the
  assertion build, and runs `state_build_test --memory`.
- Adds, so that the device tasks start from the same files (section 11):
  `G/device/src/kernels.hpp` with the declarations of section 4.11, the three sources
  `singletons.cu`, `fold.cu` and `fills.cu` with empty bodies, and the test helper
  `G/device/test/device_arrays.hpp`. It also lists every other source and test file that this
  section names for the device project and creates each one that does not exist yet as an empty
  file, so that no later task edits the CMake file.
- Depends on: nothing (the device project exists).
- Done when: a build from a clean directory on the node gives all targets, CTest passes, and the
  check fails when an option is taken off one target on purpose and when `-ffast-math` is added
  to one.

### T13. The benchmark of the variants and the defaults

- Adds: `G/device/bench/run_state_build_m2.sh`, `G/device/bench/state_build_m2_table.py`.
- Changes: `G/device/bench/state_build_bench.cpp`.
- Depends on: T8, T9, T10, T11.
- Content: sections 4.9 and 4.10, on the node of the gate, under the node lock.
- Result files: `G/results/gpu_s1_m2/variants/`.
- Register: one entry with the defaults of the kernel variants, of the device memory, of the host
  arrays and of the host part, each with its switch and its measured table; the entries of T7 and
  T11 get their measured values.
- Done when: the tables exist, every run was bit-equal, and the defaults in the code are the
  ones the tables give.

### T14. The scripts of the gate

- Adds: `G/tools/m2_handmade.py`, `G/testbed/handmade_m2.json`, `G/tools/m2_arrays.py`,
  `G/tools/m2_hashes.py`, `G/tools/m2_seeds.py`, `G/tools/m2_time.py` (from `tools/m0b_time.py`
  of branch `m0b/batch-time`), `G/tools/m2_gate.py`, `G/tools/m2_base_flags.patch` (the patch of
  `tools/` that gives the base build the flag `--phase-hashes` with the build hash, section 6.3).
- Changes: `G/analysis/overheads.py` and `G/analysis/stage1c_time.py` (the columns of section
  3.7).
- Depends on: the names of the report keys (section 3.7) for the scripts; T8 for the dry run.
- Content: section 6.
- Tests: `m2_gate.py` on made-up series in which each clause fails once, and it must end with
  exit code 1 each time; each script on three small instances on the node; and the gate tools on
  a wrong kernel ("A check counts only after it failed on its wrong engine", PLAN:139; the
  fidelity critic's finding 15): on three instances each planted fault of section 4 (through
  `--fault` of `gprs_state_compare` and of `gprs_presolve_device`) makes `m2_arrays.py` and
  `m2_hashes.py` end with exit code 1; the result is stored with the gate.
- Register: a new entry for the hand-made models of the gate (open decision 9.3); a new entry
  for the timing protocol (four passes in a balanced order, the confirmation rule as open
  decision 9.11 sets it).
- Done when: a dry run of every gate command works on three instances.

### T15. The host constructor without double writes (mine)

- Changes: `G/src/state_build.cpp`: in the constructor's body, the arrays that the following
  loops overwrite in full are sized with `resize_for_overwrite` (`csr.twin`, `csc.start`,
  `csc.index`, `csc.value`, `csc.twin`, the twelve activity arrays: 28 bytes per nonzero and 80
  bytes per row that are written twice today, `scope_code.md`, 1.5).
- Depends on: T3 and T5. It is the last commit of code before the rebase, so that its effect is
  measured alone: the off series of the gate has the commit before it as a side of its own
  (section 6.5).
- Reason: the array type makes the saving free, and without it the host side of the crossover
  carries a cost that M2 itself removed on the device side, which would set the threshold too
  low. It is not named by the plan.
- Tests: every unit test in the assertion build (the 0xff fill shows an element nobody wrote);
  the hashes.
- Switch: none (time only, one source change). Register: one entry with the measured effect.
- Done when: the hashes are equal. The orchestrator may leave it out (open decision 9.23).

### T16. Rebase, gate, report

- Depends on: all, and on B existing: S0, M1, M3 and M2 of the repair merged (section 1; open
  decision 9.4).
- Steps, in this order: rebase the branch onto B (PLAN:746); the compile-time guard of T4 tells
  whether B's `state_t` has a member the comparison does not know, and such a member gets its
  line, its filler and, if the device is to build it, its entry in the layout table; run section
  7 (builds and tests); run the benchmark of T13 again on the rebased code if the rebase changed
  a state file; run section 6 on one node in the order of section 6.6; write the report with the
  tables of every clause, the kernel variants, the crossover and the overheads; write the
  register entries and the history entry; one commit, pushed (AM-35, PLAN:423).
- The table of decisions. T16 holds one line per decision of section 9: the choice, the HISTORY
  entry "decided under A14" with its reason and its measured facts, the register entry with the
  switch that reverses it or the sentence that no setting reverses it, and whether it is on the
  list for the owner (DESIGN:268-272; PLAN:464).
- Done when: every clause of section 6 holds, or a clause that does not hold, or a set whose
  store does not exist yet, is reported with its figures and the milestone is not called done.

---

## 6. The gate, clause by clause

The gate in the plan's words (final.json:229): "Every state array bit-equal on the 240, the 40 and
the hand-made models. Every stored hash equal with the device build forced, three runs, both
memory paths. The warm crossover is measured by size class. With the default switch no instance
is slower than the host by more than the larger of 5% and 2 ms (smallest of three alternating
runs), and the state build is faster in the sum from its threshold up." Every gate also adds: one
commit, pushed; the register entries with their switches; the history entry (AM-35, PLAN:423).

No clause is weakened below. Where a clause does not say enough to be evaluated, the form used
here is the strictest reading, and the point is listed in section 9. Two things can keep a clause
from being met for a reason that is not M2's: a store of hashes that M1 has not written yet
(section 6.3), and noise in the per-instance time clause (section 6.5). Neither is counted as met
by this text; each is reported, and what follows is the orchestrator's decision.

### 6.1 Builds, sets and places

All commands run on one node, inside the dev container, from the root of the synced worktree, as
the existing node scripts do (`G/tools/stage1c_engine_runs.sh:14-16`).

Builds (made by `G/tools/m2_build.sh`, section 7.1):

| Name | What | Where |
|---|---|---|
| base | the base engine B (section 1), host project, release and assertions, with `gprs_presolve` and `gprs_ident` | `$DEPS/build/m2_base/release`, `/assert` |
| base with the flag | B plus `G/tools/m2_base_flags.patch` and nothing else: a patch of `tools/gprs_presolve.cpp` only, which adds `--phase-hashes` (it sets `options_t::phase_hashes`, writes the sequence as `"phase_hashes"`, and writes `"build_hash"` as `state_hash(state_t(model, options.tol))`, computed by the tool outside the timed call through the public declarations of `presolve.hpp:667` and `state.hpp`) | `$DEPS/build/m2_baseh/release/gprs_presolve` |
| M2 before T15 | the commit before T15, host project, release (only if T15 is in) | `$DEPS/build/m2_pre15/release/gprs_presolve` |
| M2 host | the M2 commit, host project, release and assertions | `$DEPS/build/m2/release`, `$DEPS/build/m2/assert` |
| M2 device | the M2 commit, device project, release and assertions, CCCL of the toolkit | `$DEPS/build/m2/device`, `$DEPS/build/m2/device_assert` |
| M2 device, second CCCL | the same with `-DCCCL_DIR` of the RAPIDS copy (3.6.0) | `$DEPS/build/m2/device_cccl3` |

Instance sets (the paths are those of `stage1c_engine_runs.sh:72-75` and `run_engine.py:51-65`):

| Set | Instances | Where on the node | List |
|---|---|---|---|
| the 240 | 240 (233 main and 7 status entries) | `$DEPS/csr_dumps_bench` | `G/testbed/benchmark240.json`, `--set all` |
| the 31 | 31 | `$DEPS/csr_dumps_dev` | `G/testbed/testbed.json`, `--set dev` |
| the nine | 9 | `$DEPS/csr_dumps` | `G/testbed/testbed.json`, `--set large` |
| the four status instances | 4 | `$DEPS/csr_dumps_dev` | `G/testbed/testbed.json`, `--set status` |
| the hand-made models | see below | `$DEPS/csr_dumps_m2_handmade` (new) | `G/testbed/handmade_m2.json` (new) |
| the fixed seed list | the seeds of the gate of M1 (final.json:224) | generated by `gprs_ident random` | named by the report of M1; no file at this head |
| the unit models | the models of the engine's unit tests | inside M1's harness (AM-47, PLAN:546) | does not exist at this head |

"The 40" are the 31 and the nine (PLAN:458). 29 instances of the 40 are also instances of the 240
(the performance critic's count from the two lists); where a sum is taken over both sets, such an
instance counts once.

The hand-made models. The gate does not define them (open decision 9.3). Proposed: both groups
that exist as data or code. (a) The 133 text models under `G/tools/numeric/models` (84 in
`catalogue`, 47 in `critics`, 2 in `tests`; counted for this text). (b) The models that the device
unit tests make, written out by a new option `state_build_test --dump-models <directory>`.
`G/tools/m2_handmade.py --out $DEPS/csr_dumps_m2_handmade` converts group (a) to dumps in the
format of `G/include/gprs/io.hpp:16-21`, calls the test for group (b), writes the list
`G/testbed/handmade_m2.json`, and prints the number of models written and the names of the
models it left out because they are not well-formed (a dump holds well-formed models only,
`io.hpp:23-25`). The list holds them as status entries, because the runner counts a status
without a reduced model as a failure on the main set (`run_engine.py:14-16`) and a model of this
kind may end infeasible; the commands below then take `--set status` for this list. The reader of
the text models is in `G/tools/gprs_numeric.cpp`, which nobody of this workflow read; the
implementer of T14 reads it first.

Result files: below `G/results/gpu_s1_m2/` in the synced tree, as the run m0b wrote below
`G/results/gpu_s1_m0b/` (PLAN:847). Subdirectories `builds/`, `tests/`, `arrays/`, `hashes/`,
`time_off/`, `time_on_a/`, `time_on_b/`, `confirm/`, `variants/`, `logs/`. No state and no step is
dumped: the node scratch is 93% full and the large scratch is not mounted in the containers
(PLAN:756, 782). The gate writes small JSON and CSV files only; the hand-made dumps are a few
megabytes.

Every result file names the host, the GPU, the CPUs allowed and the commit and checksum of the
tool (PLAN:458; `run_engine.py` already records the identity of a run, lines 11-18).

The lock. Timed runs take the node lock through `G/tools/with_node_lock.sh`, one process at a
time. The untimed campaigns of sections 6.2 and 6.3 run several processes at a time; they run
only while no other work holds the lock and take it in chunks like the timed ones, because the
lock is one for every node that shares the scratch and exists so that timed runs of other works
are not disturbed (`with_node_lock.sh:6-9`; the performance critic's finding 14). The drivers
record the load average and the processes on the GPU before every run; a timed run with a foreign
process on the GPU is void and is repeated.

### 6.2 Clause 1: "Every state array bit-equal on the 240, the 40 and the hand-made models"

The tool `gprs_state_compare <model.csr> --memory-path pinned|managed [--host-arrays ...]
[--huge-pages] [--variant name=value] [--fault name] [--json <file>]` (device project, T8) reads a
dump and builds two states, both before the start step and both on the test resource that fills
every block with 0xff and guards its end (section 4, level 1):

- state A with `state_t(model, tol, memory)` on the host;
- state B with `build_call_state` and the device forced, that is exactly as a presolve with the
  device forced builds it, with poisoned device outputs.

It calls `compare_states` (T4) and prints one JSON line: instance, sizes, path, number of arrays
compared, the names of the arrays that differ with the first difference of each, the number of
NaN, whether a guard word changed, `built_by`, and `equal`. Exit code 0 when equal and built by
the device, 3 when not.

Commands (one per set; each instance is run three times per path, because the identity rule
names "any run and any co-running load", PLAN:124, and one run can miss a race; `--jobs`
processes at a time, the seconds are not used):

```
python3 gpu_presolve/tools/m2_arrays.py --tool $DEPS/build/m2/device/gprs_state_compare \
  --dumps $DEPS/csr_dumps_bench --testbed gpu_presolve/testbed/benchmark240.json --set all \
  --paths pinned,managed --runs 3 --jobs 4 --out gpu_presolve/results/gpu_s1_m2/arrays/bench240
python3 gpu_presolve/tools/m2_arrays.py --tool $DEPS/build/m2/device/gprs_state_compare \
  --dumps $DEPS/csr_dumps_dev --set dev --paths pinned,managed --runs 3 --jobs 4 \
  --out gpu_presolve/results/gpu_s1_m2/arrays/dev31
python3 gpu_presolve/tools/m2_arrays.py --tool $DEPS/build/m2/device/gprs_state_compare \
  --dumps $DEPS/csr_dumps --set large --paths pinned,managed --runs 3 --jobs 1 \
  --out gpu_presolve/results/gpu_s1_m2/arrays/large9
python3 gpu_presolve/tools/m2_arrays.py --tool $DEPS/build/m2/device/gprs_state_compare \
  --dumps $DEPS/csr_dumps_m2_handmade --testbed gpu_presolve/testbed/handmade_m2.json \
  --set status --paths pinned,managed --runs 3 --jobs 4 \
  --out gpu_presolve/results/gpu_s1_m2/arrays/handmade
```

`m2_arrays.py` prints per set and path one line "instances, runs, arrays compared, arrays that
differ, NaN, guard words changed, states not built by the device, instances not run" and ends
with exit code 1 unless every instance of the set was run three times, every state B was built by
the device and every array is equal. The clause holds when all eight lines show zeros. The
comparison covers the arrays of the row account "once they exist" (AM-53 (f), PLAN:609): in M2
they are empty on both sides.

The tool compares the device state with the host constructor of M2 itself, which M2 changes in
T3, T5 and T15. What ties both to the base engine at the build is the build hash of section 6.3:
the base build, the M2 host build and the device build must give the same one. The two mask
arrays are not hashed; M2 does not change the code that fills them
(`frontier_set_t::init`, `state.hpp:117-129`), and `compare_states` covers them between the M2
host build and the device build.

The gate asks for both memory paths in its second clause only; the array clause is run on both
as well, because it costs minutes (mine).

### 6.3 Clause 2: "Every stored hash equal with the device build forced, three runs, both memory paths"

Which hashes. Three kinds are compared: the hash of the reduced model, which every runner summary
holds (`run_engine.py:207-208`); the sequence of phase hashes (the state hash with the hash of
the record stack after every phase); and the build hash of section 3.7. The first phase hash is
taken after the start step and only when the start step is feasible (`presolve.cpp:467-468`), so
for an instance that is infeasible there the build hash is the only hash of the state.

For which sets. The clause covers every set for which a hash of the base engine is stored when
the gate runs (the fidelity critic's finding 1). With the amendments these are: "the stored runs
on the 240, the 40 and the fixed seed list, in both builds" (the gate of M1, final.json:224),
which M1 takes again at the base engine (AM-46 (b), PLAN:534), and the phase-hash sequences "for
the base engine on the unit models, the 240 and the 40" (AM-47, PLAN:546). So: the 240, the 31,
the nine, the four status instances, the hand-made models of section 6.1, the fixed seed list,
and the unit models.

The reference. The base build is run in this campaign on the same node, and its hashes are the
reference. Where the report of M1 exists at the time of the gate, its stored hashes of B must
equal them (AM-40, PLAN:473: "The report of M1 names its commit and stores its hashes"). If a
store does not exist at the gate (M1 has not written it: the seed list, the unit models), the
report of M2 names the set, the clause is recorded as not yet met for it, and the run is owed
when the store exists; it is not counted as met. For the seed list M2 runs meanwhile a list of
its own with the same tools (first seed 1, 1,000 seeds for each of the four profiles of
`G/tools/run_ident.sh`), so that random models have been through the device before M1's list
exists.

Commands. The reference, once per set of dumps (shown for the 240; the same for `--set dev`,
`status`, `large` of the testbed and for the hand-made list):

```
python3 gpu_presolve/tools/run_engine.py --tool $DEPS/build/m2_baseh/release/gprs_presolve \
  --dumps $DEPS/csr_dumps_bench --testbed gpu_presolve/testbed/benchmark240.json --set all \
  --reps 1 --jobs 8 --tool-arg=--phase-hashes \
  --out gpu_presolve/results/gpu_s1_m2/hashes/base/bench240
```

The M2 host build, once per set, with the same flags and `--tool
$DEPS/build/m2/release/gprs_presolve`, into `hashes/host/<set>`.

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

The same commands with the assertion build (`$DEPS/build/m2/device_assert/gprs_presolve_device`,
into `hashes/assert_pinned/<set>` and `hashes/assert_managed/<set>`), because the stored runs are
"in both builds" (final.json:224). The number of assertion runs is the strictest reading, three
on both paths; open decision 9.29 has the shorter form.

The seed list, with the identity tool and its device variant (T8):

```
python3 gpu_presolve/tools/m2_seeds.py --base $DEPS/build/m2_base/release/gprs_ident \
  --device $DEPS/build/m2/device/gprs_ident_device --seeds <the list> \
  --paths pinned,managed --runs 3 --out gpu_presolve/results/gpu_s1_m2/hashes/seeds
```

`m2_seeds.py` runs both tools with the same arguments, the device variant with
`GPRS_STATE_BUILD=device` and the memory path in the environment, compares their output line by
line, reads the summary line of the device variant, and ends with exit code 1 when a line differs
or a state was not built by the device. The unit models are run in the same way with the device
variant of M1's harness tool once that tool exists; the device project builds it as T8 builds
`gprs_ident_device`.

The comparison, once per set and path:

```
python3 gpu_presolve/tools/m2_hashes.py gpu_presolve/results/gpu_s1_m2/hashes/base/bench240 \
  gpu_presolve/results/gpu_s1_m2/hashes/host/bench240 \
  gpu_presolve/results/gpu_s1_m2/hashes/pinned/bench240
python3 gpu_presolve/tools/compare_runs.py gpu_presolve/results/gpu_s1_m2/hashes/base/bench240 \
  gpu_presolve/results/gpu_s1_m2/hashes/pinned/bench240
```

`m2_hashes.py` reads the reports of every repetition and prints per set: instances, repetitions,
reports whose `"hash"` differs from the reference, reports whose `"phase_hashes"` differ, reports
whose `"build_hash"` differs, and device reports whose `"state_build"."built_by"` is not
`device`. It ends with exit code 1 on any of the four. The last test is needed because a forced
run that fell back to the host would pass the hash comparison without testing anything (mine).
`compare_runs.py` exists and compares status, sizes, hash, offset, rounds, rebuilds and the
counters of every family (`G/tools/compare_runs.py:1-20`).

The clause holds when, for every set above whose store exists, on both paths, in all three runs
and in both builds, no hash of the three kinds differs and every state was built by the device.
The runs use several processes at a time on the 240 and the 31, so the three runs also run beside
a GPU load of their own kind; the plan's determinism test names a co-running load (PLAN:145).

Runs that show that the switches of M2 change time only (final.json:571-573; the fidelity
critic's finding 10), each compared with `m2_hashes.py` in the same way, each once:

- the 240 and the 40 with the device forced and `--huge-pages`;
- the 240 and the 40 with the device forced and `--host-arrays locked`;
- the 240 with the host forced and `--huge-pages`;
- the 240 with the device forced, built with the second CCCL (`$DEPS/build/m2/device_cccl3`)
  (open decision 9.20).

### 6.4 Clause 3: "The warm crossover is measured by size class"

Warm. "Gates are measured on a warm call (context and pools exist); the cold start is reported
apart" (final.json:576-578). Meaning for M2, where one process serves one instance
(`run_engine.py` starts the tool once per run): the device tool creates the context, runs the
warm-up of section 3.4 once on the path of the call, and then makes the one timed call on the
instance. The instance itself is not built before the timed call, and the warm-up gives its host
memory back to the system, so the host memory of the timed call is as new as it is for the base
side, which also runs in a fresh process. The context seconds and the warm-up seconds are printed
and are not in the timed seconds (PLAN:148, 482). The first-call figure (`--warm 0`: the context
exists, nothing has run) is taken in one extra pass and reported apart. This is the owner's open
point on the warm call (PLAN:786); what is set here is provisional (open decision 9.16).

Crossover. "Device forced against host, per part and size class" (H1, PLAN:110): the sides are
the M2 device tool with `--state-build device` (side D) and with `--state-build host` (side B),
in the first series of section 6.5. The size classes are the six of the plan: below 5e4, 5e4 to
1e5, 1e5 to 2e5, 2e5 to 1e6, 1e6 to 1e7, from 1e7 input nonzeros (PLAN:458).

`m2_gate.py crossover` prints, for the 240, the 31 and the nine, per size class: the number of
instances; the summed state seconds of side B and of side D (each instance at its smallest over
the passes); the ratio of the sums with its range per pass (AM-70 (c), PLAN:858); the number of
instances on which the device is faster; the columns of section 3.7; and the same for the whole
call with the release. Below the table it prints:

- The crossover by the plan's rule for every threshold (AS-307, PLAN:119: "smallest summed time,
  ties to the host, no instance slower than the host path by more than the larger of 5% and
  2 ms"). The candidates are the instance sizes. The summed time is the state seconds; an
  instance that is in two sets counts once. A candidate is allowed when no instance at or above
  it is slower on the device than on the host by more than the larger of 5% and 2 ms. Among the
  allowed candidates the one with the smallest summed time is the crossover; of two equal sums
  the larger threshold is taken.
- The smallest size from which the device is faster in the sum without the condition per
  instance (the break-even), and every instance that keeps the threshold above that size, with
  its figures (the fidelity critic's finding 16).
- The same crossover computed from upload plus device seconds alone, without download and
  landing. This is the figure that carries over to M6: the cost of the host creating the result
  arrays "does not arise when the state stays on the device" (final.json:9), and only this figure
  is an input of `device_min_nnz` (AS-455). The stored value of the crossover of M2 is labelled
  "with the state landed in host memory". A crossover above 1.3e6 is reported to the owner with
  this split; it is no reason to keep the state build on the host in M6.
- Every instance between half and twice the threshold with its rows and columns per nonzero, and
  the seconds of the device side by group (transpose with locks, singleton counts, fold) against
  the host's seconds for the same group. The switch is one count of nonzeros for a cost that also
  grows with rows and columns (in the stored runs neos-4306827-ravan loses on the device by
  5.6 ms of a 39 ms state build while bab6, twice as large, wins by 22 ms; the performance
  critic's finding 15). The plan fixes a count of nonzeros (final.json:7), so this is for M6 and
  M12 to judge, not a change in M2.

The clause holds when the table exists for all six classes from one series on one machine.

How the default of `state_build_min_nnz` is set from it (the performance critic's finding 8): once.
The first series of section 6.5 (series 2a) runs with the default 1.3e6 and gives the crossover.
The default is then set by the rule that open decision 9.28 names: either the crossover of
AS-307 as computed above, or, recommended, the smallest instance size S at or above that
crossover at which the device is at least 10% faster in the sum of the state seconds of the
instances from S to 2 S, so that the per-instance clause is not evaluated at the break-even. The
series is then run once more with that default (series 2b), also when the value did not change,
and the two time clauses are evaluated on that second series, so that the clause is not judged on
the data that chose the threshold. The threshold is not moved again in M2. The value stays
provisional; the plan fixes every threshold once, at M12 (PLAN:119).

### 6.5 Clauses 4 and 5: the time clauses

"With the default switch no instance is slower than the host by more than the larger of 5% and
2 ms (smallest of three alternating runs), and the state build is faster in the sum from its
threshold up."

The protocol (AM-40, PLAN:473; AM-70 (b) and (c), PLAN:857-858; PLAN:756):

- One machine. Every side of a comparison is run on it in the same series. No stored second is
  one side (PLAN:473). `m2_gate.py` refuses a series whose runs name more than one host or more
  than one GPU.
- One process at a time, under the lock helper: `m2_time.py drive` calls its own `chunk` mode
  through `G/tools/with_node_lock.sh m2-time ...` until nothing is left, as the driver of the run
  m0b did (`tools/m0b_time.py` on branch `m0b/batch-time`). The helper "is not fair; it is
  repaired before two works share a node again" (PLAN:756); M2's series run only while no other
  timed work is on the node (open decision 9.22).
- Alternating passes: in a pass every instance is run by every side of the series before the
  next instance. The order of the sides inside a pass changes from pass to pass so that "over the
  passes each side follows each other side equally often" (AM-70 (c)). With four sides 1, 2, 3, 4
  the orders of the four passes are 1 2 4 3, 2 3 1 4, 3 4 2 1 and 4 1 3 2, in which each side
  follows each other side exactly once (the performance critic enumerated the twelve pairs). No
  HiGHS side is in these series.
- Four passes, not three. Three passes cannot give that balance. The clause "smallest of three
  alternating runs" is therefore evaluated on passes 1 to 3 as written and on all four passes
  (open decision 9.13).
- The ratio that is reported is the ratio of the sums, with the range per pass beside it
  (AM-70 (c)). Every table prints the median and the largest beside the smallest.
- The driver is restartable at every run and keeps everything a run reports, one JSON line per
  run in `<out>/<set>.runs.jsonl` (AM-35: "Device campaigns run under restartable drivers").
- Every side of a series must give the hashes of the base side; the driver checks it in every
  run.

Series 1, the off position against the base engine, before the on position is timed
(AM-70 (b), PLAN:857, applied to M2: open decision 9.12). Four sides, whole-call seconds:

- A: the base build.
- P: the M2 host build at the commit before T15, `--state-build host`. If T15 is left out, P is
  the base build a second time, which gives the noise floor of the series as a comparison of one
  engine with itself.
- H: the M2 host build, `--state-build host`.
- G: the M2 device tool, `--state-build host`: the context and the warm-up before the timed call,
  then the host build. The shipped hybrid always holds a context below the threshold, so this is
  the off position a caller with a GPU gets (the performance critic's finding 11).

```
python3 gpu_presolve/tools/m2_time.py drive --series off --set bench240 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_off
python3 gpu_presolve/tools/m2_time.py drive --series off --set dev31 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_off
python3 gpu_presolve/tools/m2_time.py drive --series off --set large9 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_off
python3 gpu_presolve/tools/m2_gate.py off gpu_presolve/results/gpu_s1_m2/time_off
```

`m2_gate.py off` prints per set and size class the summed seconds of the four sides, the ratios
over A with their ranges per pass, the same for the state seconds, the effect of T15 (H over P),
and the instances of at least 10 ms above 1.03. It ends with exit code 1 unless, on the 240, H
and G are each at most 1.02 times A in every one of the six size classes ("the time of the base
engine within 2% in every size class on the 240, in alternating passes; a miss is repaired before
the batch position is timed", PLAN:857). The condition is on whole-call seconds: in the
performance critic's comparison of one engine with itself on the stored run m0b the whole-call
sum of every size class stays within 0.989 to 1.011, while state seconds alone stray to 0.984 and
1.026 in the classes below 2e5 nonzeros. The 31 and the nine are printed and are no condition. A
miss of H is repaired and series 1 is run again before series 2 starts. A miss of G alone, where
H holds, is the cost of a device context in the process; nothing in M2's code repairs it, so it
is reported with its figures and goes to the orchestrator before series 2 starts (open decision
9.12). Side A starts its timed call as the first work of its process and side G after about half
a second of device set-up; the report names this difference between the sides.

Series 2, the on position, run twice (2a and 2b, section 6.4). Sides: A = the base build; B = the
M2 device tool with `--state-build host`; C = the same tool with the default switch; D = the same
tool with `--state-build device`. All with the default memory path and the defaults that T13
chose; B, C and D each create the context and run the warm-up before the timed call, so that the
three differ only in who builds the state.

```
python3 gpu_presolve/tools/m2_time.py drive --series on --set bench240 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_on_a
    (the same for dev31 and large9)
python3 gpu_presolve/tools/m2_gate.py crossover gpu_presolve/results/gpu_s1_m2/time_on_a
    (the default of state_build_min_nnz is set once, section 6.4)
python3 gpu_presolve/tools/m2_time.py drive --series on --set bench240 --passes 4 \
  --out gpu_presolve/results/gpu_s1_m2/time_on_b
    (the same for dev31 and large9)
python3 gpu_presolve/tools/m2_gate.py default gpu_presolve/results/gpu_s1_m2/time_on_b
python3 gpu_presolve/tools/m2_time.py confirm gpu_presolve/results/gpu_s1_m2/time_on_b \
  --out gpu_presolve/results/gpu_s1_m2/confirm
python3 gpu_presolve/tools/m2_gate.py default gpu_presolve/results/gpu_s1_m2/time_on_b \
  --confirm gpu_presolve/results/gpu_s1_m2/confirm
```

`m2_gate.py default` evaluates clauses 4 and 5 on series 2b:

- Clause 4, per instance of the 240, the 31 and the nine: with t(side) the smallest seconds of
  the instance over the passes, t(C) is at most the larger of 1.05 t(host) and t(host) + 2 ms.
  The clause names neither the seconds nor the host exactly, so the strictest reading is the
  condition unless the orchestrator names another (open decision 9.10): it must hold for the
  whole-call seconds and for the state seconds, against both hosts, the base engine (side A;
  AM-40, PLAN:473; AM-67 item 4, PLAN:746) and the host path of the same engine (side B;
  criterion 6, PLAN:174; AS-307), on passes 1 to 3 and on passes 1 to 4. The script prints every
  cell (instance, seconds, host, pass set) that fails, with its figures, and the verdict of each
  reading apart.
- Clause 5, on the 240 and on the 40, each alone: over the instances with at least
  `state_build_min_nnz` input nonzeros, the sum of the state seconds of side C (all of
  `seconds_state`) is smaller than the sum of the state seconds of side B and smaller than that
  of side A. With the default 1.3e6 these are 25 instances of the 240 and 18 of the 40 (9 are in
  both; both critics agree with the count). Beside the condition the script prints the same sums
  for the whole call plus the release. A default whose sum of whole call plus release is not
  smaller from the threshold up is not shipped (mine: the performance critic's finding 3; a gain
  in the state build that the release of the state or a later phase takes back is no gain).
- It prints the overheads of side C per size class (the columns of section 3.7), the difference
  of the first build after the warm-up to a later build (section 3.4), the minor page faults per
  side, the number of calls that fell back to the host, which has to be zero, and the planned and
  the measured device bytes of the largest instance.

Noise, and what the gate does about it (the performance critic's finding 5). The per-instance
clause has no noise term, and on a node of the kind that is available it fails on noise alone: in
the critic's comparison of one engine side with itself on disjoint passes of the stored run m0b
(node ipp2-0041, one process at a time, smallest of two runs per side), 10 of 20 evaluations fail
on at least one instance, 18 of 11,200 cells, with ratios of 1.056 to 1.107 on instances of 26 to
65 ms, 14 of the 18 in state seconds, mostly between 6e5 and 1.3e6 nonzeros, which is where the
crossover lies. I ran the critic's script again for this text and got the same counts. The
smallest of three will fail somewhat less often than the smallest of two; that rate is not
measured. So:

- The script prints the noise floor of the series it judges: the cells in which side C fails
  against side B below the threshold, where both run the same code; the cells in which a side
  fails against itself on the pass pairs (1, 3) against (2, 4) and (1, 2) against (3, 4); and,
  when side P of series 1 is the base a second time, the cells in which P fails against A.
- These cells are not taken out of the clause. The clause counts every instance, and a cell
  below the threshold that fails is a failing cell like any other. (The critic proposed to call
  them "not failures of the gate"; that would change the clause, and this text does not do it.)
- A confirmation that is fixed before the series starts: for every failing cell
  `m2_time.py confirm` runs the instance eight more times on each of the two sides of the cell,
  in the order side, host, host, side, repeated, one process at a time under the lock, and the
  clause is evaluated once for the cell on the smallest of all runs of each side. No series is
  repeated as a whole because a cell failed, and no cell is confirmed twice.
- Whether a cell that the confirmation clears counts as met is not for this text to settle,
  because the confirmation is not the letter of "smallest of three alternating runs" (open
  decision 9.11). `m2_gate.py default` prints both verdicts, "as written" and "with the
  confirmation", and ends with exit code 1 unless the verdict that the orchestrator chose holds;
  without a choice the verdict as written is the condition.

Reported beside the gate and no condition of it: one pass of side D with `--memory-path managed`,
one with `--huge-pages` on sides B and D, one with `--warm 0` on side D (the first call), per
size class. The managed path "is functional only until a node is measured" (PLAN:135), so its
seconds gate nothing (open decision 9.25).

After the series: `G/analysis/overheads.py` is run on side C of series 2b and writes the line of
the run with the new columns into `G/results/stage1/overheads.csv` (the owner's A9,
DESIGN:154-157). The script reads runner summaries (`overheads.py:44-70`), so `m2_time.py`
writes, per side and set, a `summary.json` in the runner's form with each instance at its
fastest pass; how the script is told the directory is the implementer's choice (its argument
handling was not read).

### 6.6 The order of the gate, and its node time

1. The builds of section 6.1 and the tests of section 7.3 in every build.
2. Clause 1 (section 6.2) and clause 2 (section 6.3). The first pass of the assertion build tells
   how long its runs take; open decision 9.29 is taken with that figure.
3. Series 1. Its condition holds, or its miss is repaired or decided, before step 4.
4. Series 2a, the crossover table, the default set once, series 2b, the confirmations.
5. The extra passes of section 6.5, the test above 2^31 nonzeros (section 4.6; alone on the GPU,
   under the lock), `overheads.py`.

Node time, as estimates from the run m0b, where one side over the 240, the 31 and the nine took
about 130 s of wall time (the performance critic's sum of its `wall` column): a series of four
sides and four passes is about 35 minutes of engine time, and each device side adds its context
(a stored median of 0.64 s per process) and its warm-up per run, so series 1 is about three
quarters of an hour and each of the two series 2 about an hour and a half. The release runs of
clause 2 are six passes of the sets with a context each, well under an hour with four processes
at a time; the assertion runs are not estimated. Clause 1 is 280 instances and the hand-made
models, three times on two paths, a state build each: under an hour. Only the test above 2^31
nonzeros needs the GPU and most of the host memory alone. The gate is a matter of hours on one
node, not of days; none of these figures was measured for M2.

### 6.7 What the gate adds beyond its text

- The unit tests of section 7.3 pass in every build of section 6.1.
- The benchmark tables of the variants exist (PLAN:147; section 4.10).
- One commit, pushed to the fork; the register entries of section 5 with their switches; the
  table of the decisions of section 9; the history entry (AM-35, PLAN:423; DESIGN:268-272).
- The gate per instance against the HiGHS Stage 1 reference, which holds "at every milestone
  from now on" (AM-43, PLAN:507): M2 changes no result. Equal hashes in clause 2 mean that the
  reduced models are the base engine's, so that gate holds for M2 exactly where it holds for the
  base engine; the report of M2 says so with the base engine's figures. The time gate from 1e6
  nonzeros "holds for the hybrid path" too (AM-41 (c), PLAN:482): for M2 it follows from clause 4
  and the base engine's seconds against HiGHS. M2 runs no HiGHS, and the report says so (the
  fidelity critic's finding 8).

---

## 7. Build and test on the node

### 7.1 How a commit gets to the node and is built

A version is a commit on the fork. The existing way (`G/tools/stage1c_engine_runs.sh:166-180`,
read for this text; `tools/m0b_build.sh` on branch `m0b/batch-time`): the clone `$DEPS/src/v4`
fetches the commit by its full hash, a detached git worktree `$DEPS/src/<name>` is made for it,
and it is built into `$DEPS/build/<name>/...`, so that neither the synced tree nor the builds of
other versions are touched. Scripts are started detached inside the dev container from the root
of the synced worktree; the start line in the log is read before anything else is assumed.

The existing scripts do not cover M2: `stage1c_engine_runs.sh` builds the host project only, and
`build_against_engine.sh` builds the device project against the release library of a tag and
runs CTest, without the assertion build, without `--memory` and without the device tools
(`build_against_engine.sh:47-50`, read for this text). So one new script,
`G/tools/m2_build.sh <name> <commit>`, in the form of `m0b_build.sh`:

- names `m2_base` (B: host project in release and assertions, targets `gprs_presolve`,
  `gprs_ident`, `gprs_tests`), `m2_baseh` (B with `m2_base_flags.patch` applied in its source
  tree, release, target `gprs_presolve`), `m2_pre15` (the commit before T15, release, target
  `gprs_presolve`) and `m2` (host project in release and assertions with `gprs_tests`; device
  project three times: release, assertions with `-DGPRS_ASSERT=ON` against the assertion host
  library, and release with `-DCCCL_DIR` of the RAPIDS copy);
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

- Every CUDA source: `--fmad=false -Xcompiler=-ffp-contract=off`, and on x86-64
  `-Xcompiler=-mfma` (AM-44 (a), PLAN:516; T12; today only the library target has the first two,
  `G/device/CMakeLists.txt:67`).
- Every C++ source of the device project (tests, bench, tools): `-ffp-contract=off`, and `-mfma`
  on x86-64 as the host project has it (`G/CMakeLists.txt:37-43`), with `-Wall -Wextra -Werror`.
- No option that changes arithmetic: `--use_fast_math`, `-ffast-math`, `-Ofast`,
  `-funsafe-math-optimizations` (T12).
- Release with `-O2`, C++17 and CUDA 17 without extensions, `CMAKE_CUDA_ARCHITECTURES` native,
  as today (`G/device/CMakeLists.txt:19-38`).
- CCCL: the copy of the CUDA toolkit (2.8.2) for the gate, the RAPIDS copy (3.6.0) as a second
  build (open decision 9.20). No RMM (open decision 9.19).
- The list of the device sources is one variable of the CMake file, and `flags_check.py` proves
  from `compile_commands.json` that no source lacks its options or holds a forbidden one (T12).
  It is the only guard for contraction in M2 (section 4).
- The device variants of host tools are compiled with `-include` of `G/tools/presolve_call.hpp`
  and the definition `GPRS_WITH_DEVICE` (T8).
- Inside cuOpt's build nothing changes in M2 (AM-44 (e), PLAN:520: the device there is M6's).

### 7.3 The tests

- Host: `gprs_tests` in release and assertions, on the Mac and on the node (as
  `stage1c_engine_runs.sh:182-193` runs them), with the new tests of T2 to T6.
- Device, by CTest in the release and the assertion build and with both CCCL versions:
  `state_build_test` (every model, both memory paths, both forms of the device memory, the
  variants as level 1 of section 4 says, the four positions of `host_arrays`, the three values
  of the infinite-term limit, poisoned outputs, the test resource with its guard words, the
  planted faults), `singletons_test`, `fold_test`, `fills_test`, `context_test`, the warm-up
  test, `flags_check`, and `state_build_test --memory` (today outside CTest, `scope_code.md`,
  4.3).
- `state_build_test --big` (section 4.6) is run once per memory path for the gate and not by
  CTest. It needs the GPU alone and most of the host memory; "the device has not the memory" is a
  failed item.
- The bit test of the device code. In M2 it is the comparison of every device-built array with
  the host's array, bit by bit, at the three levels of section 4. The bit test of the shared
  value functions under nvcc (`value_bits_test` on `origin/m0/bits`, 0 of 3,580,079,890 inputs
  differ with contraction off, PLAN:474) and the self-test belong to M1 (AM-46 (d), PLAN:536). B
  does not hold them. When M1 and M2 are merged, M1's bit test is built and run with the device
  code of M2; M2 does not copy it (mine: one copy of the test, in the milestone that owns it).
- The managed path is tested on the x86 node by forcing it (AM-31, PLAN:393).

### 7.4 How the overhead columns are reported

Section 3.7 defines them. They appear in three places: in the report of every run of the tool
(`"seconds_outside_rules"` and `"state_build"`), in the summaries of `run_engine.py` and the run
files of `m2_time.py`, and as columns of `G/results/stage1/overheads.csv` through
`G/analysis/overheads.py`. The tables of `m2_gate.py` print them per size class next to the state
seconds (AM-61, PLAN:691: upload, landing and first touch "are reported beside the bound, per
size class"), with the smallest, the median and the largest. The context seconds and the warm-up
seconds are printed once per process, are columns of the overhead file, and stand apart from
every sum (PLAN:148). The release of the state stands beside the total. The bench of the device
project keeps its own finer intervals for the variant tables.

---

## 8. What M2 does not do

### 8.1 Work that a later milestone has

| Not in M2 | The plan place that gives it to a later milestone |
|---|---|
| Counts of infinite terms as two uint16 arrays capped at 2; the rank of the single infinite entry; a state without `inf_slot` and `updates` | AM-16 (PLAN:301) and AM-19 (PLAN:317): the form of the position `activities = values`; M3 on the host (PLAN:747), the device from M6 |
| One mark per side of a row; a stored activity that is always a fold | AM-48 (PLAN:556-557): M3 |
| The chunk fold of a row above 8,192 entries; the fold written once in `numerics.hpp` for both executors | AM-49 (PLAN:565): "M3 writes this into the fold of numerics.hpp as one function for both executors"; its switch `long_row_order` and its hash gate are M3's |
| The row account as working arrays: its value functions, its hash, the switch `row_account` | AM-53 (g) (PLAN:610): "built once, with M3 of this plan"; in the hand-over with M6 (PLAN:750) |
| The fill of the row account at the state build | Not M6's and not put off by the plan: "M2: the state build fills the three arrays with the start values or with the input arrays, and its gate 'Every state array bit-equal' covers them once they exist" (AM-53 (f), PLAN:609). The arrays exist with M3. So it is an item of M3's task list by name: M3 writes the fill into the one body of the constructors (section 3.2), adds the arrays to the fills of section 4.8 and to the layout table, and runs the array clause of M2 (section 6.2) again at the gate of `row_account` with the switch on, on both memory paths. The orchestrator carries this item to M3 (the fidelity critic's finding 5) |
| Work lists as sets; masks as byte arrays or 32-bit words; device work lists | AM-16 (PLAN:301); the list form is M3's (PLAN:747), the device lists and the status record M6's (PLAN:750) |
| Persistent scheduling lists of rows and columns by length class | PLAN:132: made "after a build, a rebuild or a column merge"; rebuild and column merge are M6 (final.json:248) |
| The state that stays on the device; the uploaded input kept for the output; the device start step; the step interface with two executors; the hand-over; the output; the sum hash; record arrays | The content of M6 (final.json:248); "the start step moves before the fold only with activities as values" (final.json:372) |
| The values of the hybrid rule; `device_min_nnz`; the hand-down of a small state | H1 to H7 (PLAN:110-116); AM-59 (PLAN:677); M7 for the hand-down (AM-54, as `scope_plan.md` reads it); every value fixed once at M12 (PLAN:119) |
| `plan_memory` of the whole engine; the reserve of the column store; the compaction rule | AM-29 (PLAN:375); AM-57 (PLAN:665): "M5 measures the store on the host and M6 on the device" |
| Pools of device or host memory that outlive a call; the result landed in pooled memory; delivery as device arrays | AM-61 (PLAN:691): "M6 measures delivery and landing before its other work" |
| The device state build timed again in one series with the engine on the measurement node | AM-61 (PLAN:691); AM-67 item 8 (PLAN:750): M6 |
| The bit test and the self-test of the device code inside cuOpt's build | AM-44 (e) (PLAN:520): M6, again at M12 |
| The self-test itself, the NaN rule on every call of `fmax` and `fmin`, the step-hash harness, the split of the functions that take the state, the bit test of the value functions | M1: AM-44 (d) (PLAN:519), AM-45 (PLAN:526), AM-46 (d) and (e) (PLAN:536-537), AM-47 (PLAN:546) |
| A second GPU type; a Grace Hopper node; the context and the pools owned by the caller; the adapter with device arrays | M12 (final.json:278); AM-31 (PLAN:393) |
| A campaign with the device state build forced, and the random draw of the time-only switches in the campaigns | The register's end test of AS-304 ("the campaign with the device path forced") and PLAN:107 ("by drawing them at random"). Not a condition of the gate of M2. Owed, and named in the register entry of the size switch (T5). The device variant of a campaign tool is built as T8 builds `gprs_ident_device`; the draw comes with the executor in M6 (the fidelity critic's finding 12) |
| A host-to-device copy of a reduced state for a later phase | AM-37: "None of this is designed or costed here" (`scope_plan.md`, PLAN:433) |
| Any measurement on Grace Hopper | DESIGN:177-178 (the owner): at the end |

Two items are put off by a decision of this spec and not by the plan, and stand in section 9 for
that reason: a state made of single managed allocations instead of the plan's one managed slab,
if open decision 9.26 goes that way; and the work of groups 5 and 6 on the device, if open
decision 9.7 leaves T11 out.

### 8.2 The check against the owner's rule

The rule: "I want the whole presolve suite to be built on GPU. It can be hybrid CPU/GPU presolve
where smaller and non-parallel work to CPU. Otherwise, all methods that can be parallelized
should be on GPU." (DESIGN:182-186, A11), and "What stays on the host needs a measured reason"
(DESIGN:197-198).

What the host still does in a device state build of M2, with the kind of reason each has. A
reason that is an argument and not a measurement is called so.

| Work the host does in a device state build | Bytes | The reason, and its kind | Ends with |
|---|---|---|---|
| Groups 5 and 6 on the pinned path, in the position `host_part = host`: the constants, the derived sizes, the copies of the input | 12 per nonzero, 45 per row, 66 per column | To be measured in M2, not argued: the position `host_part = device` exists (section 4.8), and the benchmark of T13 gives the figure per size class on both paths. The expectation, an argument until then: the bytes have to be in host memory for the host engine, the host has to create those pages in any case and writes while it creates them, and the device would add a download of the same bytes. Measured so far is only the cost of the two ways: a hand-over of a whole state into pageable memory that exists runs at 5.7 to 13.8 GB/s down below 1e7 nonzeros and takes 0.35 to 0.45 s for the states of 5.8 to 7.2 GB of three of the nine, and creating the host memory in the call adds 0.39 to 0.45 s per GB (PLAN:692) | M6: "The result stays on the device" (final.json:8) |
| The same groups on the managed path | the same | None: the default there is `host_part = device`, the device writes them in place | not host work in M2 |
| The work lists and their masks | 26 per row, 18 per column | A reason of planning, not a measured one: today's form (one uint16 mask and index lists as vectors that the rules grow by pushes, `state.hpp:107-128`) is replaced on the host by M3 and has another form on the device (AM-16, PLAN:301; AM-50); a device build of a form the plan replaces would be thrown away, and the lists are not on the state's memory resource, so the device could not write them in place. The content of M2 does not name the lists (final.json:228), the part description of the state build does ("list masks by a fill", final.json:8). The host seconds they cost are part of `state_host` and are printed per size class. This is device work put off: recorded under A14 and listed for the owner (open decision 9.6) | M3 (the form), M6 (the device) |
| The record stack and the scalars | | Not parallel work: a few values and the start of the postsolve stack | stays |
| The start step | | "In M2 (today's engine) it stays on the host after the device fold", because the stored hashes hold activities that it changed by two-term updates (final.json:16-18) | M6 (final.json:248) |
| The whole state build of a model below the threshold | | The plan's reason for small models (final.json:9; H1, PLAN:110); the threshold is the measured crossover of this milestone, reported with its distance to the break-even (section 6.4) | stays, by the hybrid rule |
| Every rule, storage, output, hash | | Not part of M2 (final.json:227) | M3 to M11 |

Three things keep these items honest: the tools print the host part of every device state build
(`state_host`, section 3.7), per size class in the tables of the gate, so that the parallel work
left on the host is a number in the report of M2; the register gets one entry that lists the
items with their reasons, names the kind of each reason, and holds the measured figure of
`host_part` (AM-35: "a switch or a stated reason why none can exist"); and what stays on the
host by a decision of the orchestrator is on the list for the owner.

Kernels of the build that stay on the device for every size when the device is chosen: none is
handed back to the host. Nothing of the fold runs on the host in a device build, also not the
long rows.

---

## 9. Open decisions

The orchestrator decides these; the owner is away (DESIGN:264-276, A14). How each decision is
recorded (the fidelity critic's finding 3): every decision of this section that the orchestrator
takes is a decision under A14. It is written into HISTORY.md as "decided under A14" with its
reason and the measured facts, it gets a register entry with the switch that reverses it or with
the sentence that no setting reverses it, and it is put on the list for the owner (DESIGN:268-272;
PLAN:464; AM-68). A decision that changes a default of the engine keeps both positions
switchable. T16 holds the table with one line per decision: the choice, the HISTORY entry, the
register entry, the switch.

Three points are the owner's and stay on the owner's list whatever is set here; what is set is
provisional until the owner answers, and both positions stay switchable: 9.9 (the behaviour after
a failed allocation, D7, PLAN:785; the register says "HISTORY.md records no decision under A14 on
it"), 9.16 (the warm call, PLAN:786), and 9.24 (the order against A9, D3 at PLAN:783, and the
start without the owner's look at the numbers of M0, A12, PLAN:790).

### Decided by the plan, recorded here

These were listed as open in the draft. The plan decides them (the fidelity critic's finding 9);
they are recorded so that nobody opens them again, and they get their register entries in the
tasks named.

- M2 has a threshold of its own, 1.3e6 nonzeros until the warm crossover is measured
  (final.json:7), and `device_min_nnz` stays at 100,000 (AM-59, PLAN:677). One option
  `device_min_nnz` with the default 1.3e6 would contradict both. T5.
- The counts of infinite terms are exact int32 arrays in today's position of the activities
  switch (AM-16, PLAN:301). T10.
- A row above 8,192 entries is folded in today's order in M2: the gate is against the base
  engine with `long_row_order` in its old position (PLAN:473, 565). Folding long rows on the host
  would break the owner's rule, and both orders behind the switch would build M3's switch. T10.
- M1 puts the call of the self-test into both libraries (AM-44 (d), PLAN:519); the context of M2
  has the call site. T7.
- M2 reserves the arrays of the row account and does not build them (AM-67 item 4, PLAN:746;
  AM-53 (g), PLAN:610). The fill at the state build belongs to the state build once the arrays
  exist (AM-53 (f), PLAN:609) and is an item of M3's task list (section 8.1). T6.

### Open

**9.1 The name of the size switch.** The plan gives the threshold and no name (final.json:7).
Options: (a) `state_build` with `state_build_min_nnz`; (b) another name. Recommended: (a).
Reason: it says what the switch decides, and it ends when M6 lets the device own the state.
Undo: rename the option at M6; time only.

**9.2 The exception to the owner's review rule on uint16 counts.** The owner's rule from PR 2372
says separate uint16 arrays (DESIGN:540-544); M2 builds exact int32 counts, as AM-16 says for
today's position. Options: (a) record the exception and put it on the list for the owner; (b)
build the uint16 arrays as a second output of the same scan already in M2. Recommended: (a).
Reason: (b) builds a form that M3 defines (capped at 2, with a rank) before M3 has defined it,
and the gate cannot compare it. Undo: M3 and M6 add the uint16 arrays as outputs of the same
scan; nothing of (a) is lost.

**9.3 What "the hand-made models" are.** Not defined (final.json:229). Options: (a) the models
of the device unit tests; (b) the 133 text models of `G/tools/numeric/models`; (c) the unit models
of the engine tests through M1's harness; (d) (a) and (b) as dumps, and (c) in the hash clause
once M1's harness exists (section 6.3). Recommended: (d). Reason: (a) and (b) exist as data or
as code today and can be run by the same commands as the instance sets; (c) needs a tool that is
not in the tree. Undo: add or drop a group in `m2_handmade.py`.

**9.4 The base commit, and when the gate runs.** B is the first head with S0, M1, M3 and M2 of
the repair merged, and the report of M1 names it (section 1). Options: (a) the gate runs when B
exists, on B itself, with B's hashes taken in the same campaign; the sets whose store only M1
writes (the fixed seed list, the unit models) are recorded as owed and run when the store exists;
(b) the gate waits for the report of M1, so that no set is owed; (c) the gate runs on a later
head (with M1 under it), which changes AM-67 item 4 and first has to show that this head gives
B's hashes on every set and B's seconds within 2% in every size class. Recommended: (a).
Reason: M1 "changes no result" (PLAN:526), so its hashes are B's, and waiting adds nothing to the
dump sets; the owed sets are named, not counted as met. Undo: run the hash clause again against
M1's store; nothing else changes.

**9.5 The dirty byte (Q4 of AM-68, PLAN:799; AS-531).** Whether the mark of the repair's M2
outlives its batch decides whether it is a state array of the base engine. The register says the
assistant decides it "when M2 of the repair is started". Options: (a) M2 of this plan adds
`row_left` and `row_err` as empty members, reserves all three names in the device layout, adds no
member `row_flags`, and marks T6 and the layout table "not final before Q4"; whatever array B
has is found by the compile-time guard at the rebase; (b) M2 adds all three members now; (c) M2
waits with the layout until Q4 is settled. Recommended: (a). Reason: an empty member of the same
name would meet the repair's own `row_flags` at the rebase if the answer is "state from the base
engine on" (REPAIR:59); a reservation in the layout does not depend on the answer. Undo: nothing
to undo.

**9.6 The work lists and their masks stay host work in M2.** Section 8.2 has the reason, which
is one of planning. Options: (a) as section 8.2: today's lists on the host, the list of rows by
length class as a temporary of the fold, persistent scheduling lists and device masks with M6;
the host seconds reported; recorded under A14 and listed for the owner; (b) M2 moves the lists
and masks onto the state's memory resource and fills them on the device (a fill and a sequence
of indices); (c) M2 builds the persistent scheduling lists. Recommended: (a). Reason: (b)
changes the type of lists that every rule grows by pushes, for a form M3 replaces (AM-50). Undo:
M3 and M6.

**9.7 Whether groups 5 and 6 are built on the device in M2 (T11).** Options: (a) build the
variant `host_part`, default device on the managed path and host on the pinned path, and measure
both positions on both paths; (b) leave them on the host and record them as device work put off
to M6, without a measured figure. Recommended: (a). Reason: the owner asks for a measured reason
for host work, the draft's reason does not hold on the managed path, and the kernels are fills
and maps. Undo: the switch.

**9.8 `state_build_bytes` and the byte budget in M2.** No milestone is named for `plan_memory`
(PLAN:116, 132, 375). Options: (a) M2 builds the size function of its own arrays with the stated
bounds of the libraries' storage, and the option `byte_budget` (0: none); (b) M2 keeps only the
existing behaviour (a failed allocation returns to the host). Recommended: (a). Reason: M2 is the
first code that allocates device memory in a call, the one-block form needs the size before the
upload in any case, and the function makes the fallback testable without exhausting a GPU. Undo:
M6 replaces it by the plan of the whole engine.

**9.9 After a failed device allocation (the owner's D7, PLAN:785).** Options: (a) the call runs
on the host with the warning in the report, and `on_device_failure = error` makes it an error
(PLAN:116); (b) a hard error always (AS-288). Recommended: (a) with both positions built,
provisional. Reason: the result bits are the same on both sides, so the fallback changes time
only; the switch is the reversal the plan names. Undo: the default of the switch.

**9.10 What the time clauses compare.** The gate names neither the seconds nor which host
(final.json:229). Options: (a) the strictest reading: whole-call seconds and state seconds,
against the base engine and against the host position of the same build; (b) one reading, for
example whole-call seconds against both hosts, with the state seconds printed; (c) against one
host only. Recommended: (a) together with 9.11 (b). Reason: (a) cannot be weaker than the clause
under any reading; its price is eight comparisons per instance, which with a confirmation fixed
in advance costs node time and not validity. Without 9.11 (b) the price is a gate that fails on
noise in about half of its evaluations (section 6.5). Undo: the orchestrator names the one
reading that is meant; the script prints every reading in any case.

**9.11 A cell of the per-instance clause that fails on three passes.** Options: (a) as written:
a failing cell fails the gate; the noise floor is reported beside it; (b) the confirmation of
section 6.5, fixed before the series, decides the cell; every cell it clears is listed in the
report. Recommended: (b). Reason: measured on stored runs of the kind of node that is available,
one engine against itself fails the clause in 10 of 20 evaluations; a gate that is repeated until
no cell fails cannot tell a real loss of 6% from noise, and a confirmation on more runs of both
sides can. It departs from the letter "smallest of three alternating runs", which is why it is a
decision and not a rule of this text. Undo: read the verdict "as written".

**9.12 The 2% rule on the off position, and a device context in the process.** AM-70 (b) is
written for M4 and M5 (PLAN:857); the task of this workflow asks for it in M2. Options: (a) both
the M2 host tool and the M2 device tool with the host forced are within 1.02 of the base engine
in every size class of the 240 before the on position is timed; a miss of the device tool alone
goes to the orchestrator; (b) the condition on the host tool only, the device tool printed; (c)
rely on the gate's own per-instance bound. Recommended: (a). Reason: one lost inline moved the
summed host time by 0.07 in the run m0b (PLAN:848, 857), M2 changes the array type under every
hot loop, and a context that slows host code would be a cost of the hybrid on small models that
the per-instance bound hides below 2 ms. Undo: none needed; it changes no result.

**9.13 Three runs or a balanced number of passes.** "Smallest of three alternating runs"
(final.json:229) against "each side follows each other side equally often" (PLAN:858), which
three passes cannot give for four sides. Options: (a) four passes in a balanced order, the clause
evaluated on passes 1 to 3 and on all four, both required; (b) four passes, the clause on passes
1 to 3 only; (c) four passes, the clause on all four only. Recommended: (a). Reason: it keeps the
clause as written and adds the balance. Undo: read one of the two.

**9.14 The host arrays on the pinned path.** The plan says they come from the resource without
a zero fill, with huge pages on request (PLAN:135), not how their pages are made. Stored: a copy
into untouched pageable memory was the slowest form, pages made by the host before the copy the
fastest without huge pages; M0: creating page-locked memory costs 0.26 to 0.32 s per GB against
0.39 to 0.45 pageable (PLAN:692). Options: (a) the four positions of section 3.5, the default
set by the benchmark of T13 on whole-call seconds plus release, `zero_filled` until then;
`locked` with `huge_pages` refused in M2; (b) as (a), and a huge-page mapping registered with
`cudaHostRegister` as a fifth position; (c) one position without a measurement. A further lever
that is not in the plan and was never measured here: page creation is work of the system per
thread, and `create_pages` by several host threads would cut the 0.39 to 0.45 s per GB (the
performance critic); it would be the first host threads of the engine. Recommended: (a), and the
threads as a point for the owner, not built. Reason: the measured facts decide between the
positions, and (c) drops the form the stored runs found fastest or the plan's content. If the
benchmark gives `zero_filled` as the fastest, the content item "no zero fill" is delivered as
switch positions only; the orchestrator is told. Undo: the switch.

**9.15 How huge pages are asked.** Options: (a) the engine's own mappings with `madvise`, off by
default; (b) the glibc tunable for the whole process, the only form measured so far; (c)
reserved huge pages, which the node does not have. Recommended: (a). Reason: a property of the
engine's resource, not of the process; the node grants transparent huge pages on request. Undo:
the switch; (b) needs no code.

**9.16 What "warm" means (the owner's point, PLAN:786).** Options: (a) the context exists and
the warm-up of section 3.4 has run; the instance is built once, timed; the first call and the
context seconds are reported apart; (b) the instance is built once untimed and then timed (the
"warm" of the stored bench); (c) the first call is the gate. Recommended: (a), provisional.
Reason: it is the plan's convention (final.json:576) and keeps host memory equally new on both
sides; (b) hands the device side memory the allocator has touched before. Undo: `--warm 0` or a
second build in the tool; time only.

**9.17 How the engine reaches the device build.** Options: (a) a hook in the host library
(`state_source_t`) that the device library fills; (b) an entry point in the device library that
builds the arrays and runs the host engine on a finished state. Recommended: (a). Reason: the
size switch and the fallback stay in one driver that also exists without CUDA, `presolve` keeps
its body, and the step interface of M6 needs a host-side interface that the device fills in any
case. Undo: (b) is a wrapper of the same pieces.

**9.18 The container of the state arrays.** Options: (a) the engine's own `array_t` with
`resize` as today and an explicit `resize_for_overwrite`; (b) `std::vector` with an allocator on
the resource that leaves new elements unwritten, which changes what every `resize(n)` leaves;
(c) keep `std::vector` and accept the zero fill. Recommended: (a). Reason: (c) cannot deliver
the positions without a fill, (b) changes the meaning of existing lines silently. Undo: the type
is one alias away from (b), since the engine uses a small part of the vector interface.

**9.19 RMM.** `DESIGN:834` lists rmm among the dependencies; the device project says "no cuOpt,
no rmm" (`G/device/CMakeLists.txt:6`). Options: (a) the engine's own memory over the CUDA
runtime; (b) RMM classes behind the interface in the standalone build; (c) the own interface
with an RMM backend inside cuOpt only. Recommended: (a) now, (c) at M12. Reason: linking RMM
switches the device code to CCCL 3.6.0 and adds two libraries (`scope_m0.md`, 4.1), and the
caller's pools are M12's (final.json:278). Undo: an RMM implementation of `image_memory_t`.

**9.20 Which CCCL the gate uses.** Options: (a) the toolkit's 2.8.2 for the gate, and a second
build with 3.6.0 that runs the unit tests and the hash clause on the 240 once; (b) 3.6.0 for the
gate; (c) both for every clause. Recommended: (a). Reason: 2.8.2 is the default of the device
project and the version of the M0 bit test; 3.6.0 is what cuOpt has, what M6 will meet, and what
every stored run of the device build was made with. Undo: `-DCCCL_DIR`.

**9.21 The host-and-device macro, and the term function of the fold.** The macro is on
`origin/m0/bits`, the plan gives it to M1, and the fold kernel needs it. Options: (a) M2 carries
the macro as its first commit, and takes the term function of the fold from the M0 test file, so
that the term function and the composition exist twice until M3; (b) M2 waits for M1; (c) the
device fold is a full copy of the arithmetic, `two_prod` and `dd_add` included, tied by a bit
test. Recommended: (a). Reason: the macro is empty on the host, neither repair branch touches
`numerics.hpp`, and (a) duplicates only what the host has outside `numerics.hpp` (its
`add_term`), where (c) would duplicate the compensated arithmetic as well. Undo: drop the commit
when M1's macro is merged.

**9.22 The machine, the lock and the scratch.** No node is reserved for the gate; the lock
helper is not fair (PLAN:756); the node scratch is 93% full (PLAN:782). Options: (a) the node of
slot a at gate time, every side new on it, the helper as it is while no other timed work shares
the node, the untimed campaigns under the same lock in chunks, results as small files only; (b)
wait for the repaired helper. Recommended: (a). Reason: M2 dumps nothing large, and the helper's
defect is waiting time between two works, which does not arise when M2 times alone. Undo: none
needed.

**9.23 The host constructor without double writes (T15).** Not named by the plan. Options: (a)
do it, as the last commit of code, measured alone in series 1; (b) leave the host constructor as
it is. Recommended: (a). Reason: section 5, T15. Undo: revert one commit; time only.

**9.24 The order against A9 and A12 (the owner's point).** Starting M2 before the cheap column
rules reverses the owner's A9 (DESIGN:154; D3 at PLAN:766, 783), and M2 starts without the
owner's look at the numbers of M0 (A12; PLAN:757, 790). The work goes on under A14 as AM-67
decided. Options: (a) go on; (b) stop until the owner is back. Recommended: (a). Reason: AM-67
is decided under A14 with its reversal named, and M2 changes no result. Undo: the owner
overrules and the rules go first; nothing has to be reverted.

**9.25 What "both memory paths" covers.** Options: (a) the array clause and the hash clause on
both paths; the time clauses on the default path, with the managed path timed once and reported;
(b) the time clauses on both paths. Recommended: (a). Reason: the gate names both paths in the
hash clause only, and the managed path is "functional only until a node is measured" (PLAN:135).
Undo: add the managed side to series 2.

**9.26 One managed slab or one managed allocation per array.** The plan says "the same arrays in
one managed slab" (PLAN:135). Under today's engine the host grows state arrays
(`G/src/state_ops.cpp:179-181`), which a slab of fixed size cannot hold. Options: (a) one slab
for the arrays of a state at its build, through `reserve()`; an array that grows later leaves the
slab as a single managed allocation; (b) one managed allocation per array in M2, the slab with
the device-owned state in M6. Recommended: (a). Reason: it is the plan's form as far as today's
engine allows it, and the helper that hands out parts of one block is needed for page-locked
memory and for huge pages in any case. If (b) is taken, the slab is put off by this decision and
not by the plan: it gets a row in section 8.1, a register entry of its own, and a place on the
list for the owner (the fidelity critic's finding 7). Undo: the resource ignores the hint.

**9.27 One device block per build.** Options: (a) build both forms, `per_array` (the current
one) and `one_block`, the default by the benchmark of T13; (b) per array only, a pool with M6.
Recommended: (a). Reason: the measured fixed cost and the stalls of the allocation calls sit at
the size of the crossover and inside the kernel intervals (section 3.3). Undo: the variant.

**9.28 The rule that sets the default threshold.** Options: (a) the crossover of AS-307 as it
stands (smallest summed time, ties to the host, no instance slower by more than the larger of 5%
and 2 ms), set once from series 2a; (b) the same with a margin: the smallest size S at or above
it at which the device is at least 10% faster in the sum from S to 2 S. Recommended: (b).
Reason: what a candidate changes is a handful of instances near it, by milliseconds that are
inside the measured noise there; at the break-even the per-instance clause of series 2b would be
decided by noise. (b) departs from AS-307 by one step toward the host; the value is provisional
until M12 either way, and the break-even is printed. Undo: the value of the option.

**9.29 The assertion build in the hash clause.** The stored runs are "in both builds"
(final.json:224); the clause says "three runs, both memory paths" and names no build. Options:
(a) the assertion device build runs every set three times on both paths, as the release build;
(b) the assertion build runs every set once per path (the fidelity critic proposed once, on the
pinned path). Recommended: (a), unless the first assertion pass shows that the nine take more
node time than the rest of the gate together; then (b) for the nine only. Reason: (a) is the
strictest reading; the three runs serve determinism, which the release build already shows, so
(b) loses little. Undo: run the missing passes.

**9.30 What becomes of the existing bench variants.** Options: (a) `untouched_destination`
becomes `host_arrays = untouched`; the staging transfers `pinned` and `pinned_chunked` are
dropped with one sentence in the register; `spmv_ones` stays as a bench function; the transposes
`cusparse` and `scatter_sort` stay for the bench and the test; (b) the staging transfers are
kept as a variant of the bench and the test. Recommended: (a). Reason: the staging transfers did
not pay in the stored runs, `host_arrays = locked` is the same idea without the second copy, and
M6 measures landing in pinned memory again (AM-61). Undo: the code is at `d2e49ffc3`.

---

## 10. Risks and what is not known

Risks:

1. The gate waits for others. B needs the repair's M1, M3 and M2 merged; only S0 is. M2 can be
   finished long before its gate can run, and the rebase then meets `presolve.hpp`,
   `gprs_presolve.cpp` and whatever the repair's M2 does to `state.hpp`. Two sets of the hash
   clause wait for M1's stores on top.
2. The landing may eat the gain. In the stored runs three quarters of the device path was the
   host creating the result arrays. Without huge pages the device path can be at most about 1.8
   times faster on the largest instances (section 1). If no position of `host_arrays` lands
   cheaply, the measured crossover is high and the gain of M2 under today's engine is small;
   clause 5 can still hold, because it starts at the threshold, but the threshold may leave few
   instances above it.
3. Noise against a clause without a noise term (section 6.5). Decision 9.11 settles what the
   gate does; without it the gate fails on noise about every second time.
4. A CUDA context in the process may cost the host. Side G of series 1 shows it; nothing in M2
   repairs it.
5. A home-made array type under every hot loop. Code generation can differ from `std::vector`;
   the off series of T3 and T5 and the symbol sizes are the checks. New code of the repair
   branches may use vector members that `array_t` lacks; that fails at compile time at the
   rebase.
6. Memory that nobody wrote. `resize_for_overwrite` is safe only where every element is written
   afterwards. The assertion build's 0xff fill, the test resource of the device tests and of the
   comparison tool, and the poisoned device outputs are the guards; a host path that only a
   release build of the engine takes outside those tools is not covered.
7. Stalls in `cudaMalloc` and `cudaFree`: about one stored build in seventeen. The one-block
   form takes them out of the kernel intervals, not out of the call; a pool is M6's. The tables
   print the median and the largest so that they are seen.
8. The managed path on this hardware. The node reports "Addressing Mode: HMM"; what that changes
   for managed memory forced on x86 is not known. The host engine then works on managed arrays
   for the whole call and grows them through `cudaMallocManaged`; only function and hashes are
   asked. Pages that the device wrote migrate to the host at the host's first read.
9. Page-locked host arrays. Locking 7 GB and more per call costs 0.26 to 0.32 s per GB, a later
   growth of a locked array costs it again in full, their release was never timed, and another
   machine may limit locked memory.
10. Transparent huge pages on request. With the node's `defrag` setting a request may wait for
    compaction, and the share that is granted is not known; this form was never measured here.
11. The lock helper is not repaired, and the node of the gate is not known.
12. The long rows. One block per row costs up to 9.48 ms on the longest measured row; on an
    instance with many rows above 8,192 entries the fold of M2 is slower than the chunk form of
    M3 will be. The 240 have 2,589 such rows.
13. The term function and the composition of the fold exist twice until M3. A change of the host
    fold between now and M3 has to be made in the kernel as well; the bit comparisons catch a
    miss.
14. The test above 2^31 nonzeros may not fit: about 143 to 145 GB of 150.8 GB on the device and
    most of the node's host memory. If the complete build does not fit, it runs in two builds;
    if those do not fit either, the item fails and the orchestrator is told.
15. The device variants of host tools rest on renaming a call by a forced include. A tool whose
    source uses the word `presolve` in another way would not compile; that is seen at build
    time, and the summary line shows whether the device built the states.
16. The size plan rests on bounds of the libraries' storage that are fixed from two CCCL
    versions. A third version can exceed them; the release build then falls back with the
    reason `size_plan`, which the gate counts.

Not known, and measured for the first time by M2:

- The warm crossover by size class; the stored runs have three or four instances below 1e6
  nonzeros and none between 852,384 and 1,283,181, they compare the derived arrays only, and
  they were made with CUB 3.6.0.
- The seconds of the fold kernel with today's outputs (exact counts, slot sums) and with long
  rows in today's order; M0 timed another output form, and its fitted lines understate its own
  measured seconds.
- The singleton counts on a device, and the fills of section 4.8: no figure exists.
- The device bytes at the peak of the complete build, and the libraries' temporary storage with
  CUB 2.8.2.
- Landing in each of the four positions from the engine's own resource, with and without huge
  pages by `madvise`; the release of a state in each; the growth of page-locked arrays.
- Any second of the managed path, of the device context on the node of the gate, and of a first
  call.
- Whether a device context in the process changes host seconds.
- The rate at which the smallest of three runs fails the per-instance clause on noise.
- The host seconds of the base engine: it does not exist yet.
- Whether every hand-made text model is well-formed and so can be a dump.
- The node time of the assertion runs of the hash clause.

Stated from memory and not read, to be confirmed by the implementer before a line rests on them:
that a call of a CUB algorithm with a null storage pointer launches nothing; that CUB's radix
sort is stable and its exclusive scan accumulates in the type of its initial value in both CCCL
versions (the existing header says so for the sort); that a library call chooses its kernels by
the size of its input.

Not checked by anyone of this workflow, and to be checked by the implementer before the first
line: the reader of text models in `gprs_numeric.cpp`; every use of a state array in the rule
sources (the grep for vector members covers `G/src` and `G/include` by pattern, not by reading);
whether the engine copies a `state_t` anywhere but in tests; the diffs of the repair branches;
which instances of the sets are infeasible in the start step; whether the 240 or the 40 hold a
row whose slots of infinite terms sum above 2^32.

---

## 11. The split for parallel work

What makes the split possible: the host library and the device project share no file except
`G/device/bench/reference.hpp` (T3 changes its types); the new kernels have fixed entry points
and are tested on plain device pointers (section 4.11), so they need neither the memory interface
nor the context; and the scripts of the gate read report keys that section 3.7 fixes. To keep the
CMake file of the device project out of every later task, T12 lists every source and test file
that this spec names and creates each one that does not exist yet with an empty body.

With three implementers, at the same time, without touching the same files:

| Who | Tasks, in order | Files |
|---|---|---|
| 1, the host library | T2, T3, T4, T5, T6 | `G/include/gprs/memory.hpp`, `array.hpp`, `state.hpp`, `state_compare.hpp`, `state_source.hpp`, `presolve.hpp`; `G/src/memory.cpp`, `state_build.cpp`, `state_storage.cpp`, `hash.cpp`, `state_compare.cpp`, `presolve.cpp`; `G/tools/gprs_presolve.cpp`, `state_flags.hpp`; `G/tests/*`; `G/device/bench/reference.hpp` |
| 2, the kernels | T1, then T10, T9, T11 as kernel bodies with their tests on device pointers | `G/include/gprs/numerics.hpp`; `G/device/src/fold.cuh`, `fold.cu`, `singletons.cu`, `fills.cu`; `G/device/test/fold_test.cpp`, `singletons_test.cpp`, `fills_test.cpp` |
| 3, the build and the scripts | T12, then T14 on made-up series | `G/device/CMakeLists.txt`, `G/device/test/flags_check.py`, `G/device/src/kernels.hpp`, `G/device/test/device_arrays.hpp`, `G/tools/m2_build.sh`, `G/cuopt_runs/build_against_engine.sh`; `G/tools/m2_*.py`, `G/tools/m2_base_flags.patch`, `G/testbed/handmade_m2.json`, `G/analysis/overheads.py`, `G/analysis/stage1c_time.py` |

Implementer 2 waits for T12 only for the files and declarations it creates, which is the first
half-day of implementer 3; T1 needs nothing. Implementer 2 touches `numerics.hpp` and no other
host file; implementer 1 does not touch it.

The rest follows in this order, because each step needs the one before:

1. T7 (after T2, T3, T5 and T12): the context, the image memory, the layout table, the existing
   build on them. It changes `G/device/src/state_build.cu`, the device header, the bench and the
   old test, and none of the kernel files of implementer 2. Whoever is free builds it;
   implementer 1 knows `built_arrays_t` best.
2. T8 (after T7): the device source, the tools, the warm-up. From here the dry run of T14 works.
3. The delivery of groups 3, 4, 5 and 6 through `build_state`: no edit when a kernel body lands
   after T7, because T7 already calls the launch functions; the unit tests of the build then
   start to see the group as delivered by the device.
4. T13 (after T8, T9, T10, T11): the benchmark of the variants on the node; it sets defaults in
   the code, so nothing else changes device code beside it.
5. T15: the last commit of code.
6. T16: the rebase onto B, the builds, the gate, the report.

With two implementers: the first takes T2 to T6 and then T7 and T8; the second takes T12, T1,
T10, T9, T11 and T14; T13, T15 and T16 follow together.

Files that more than one task changes, and the order that avoids a conflict: `state.hpp` (T3,
T5, T6: one implementer, in this order); `state_build.cpp` (T3, T5, T15: the same);
`G/device/bench/reference.hpp` (T3, then T7); `G/device/src/state_build.cu` and the device header
(T7 only, then T13 for defaults); `G/tools/gprs_presolve.cpp` (T5 only; T8 adds a block under
`GPRS_WITH_DEVICE` for the context figures, after T5).

Each task ends in one commit that can be attacked alone: T2, T3, T4, T5 and T6 on the Mac and on
the node without a GPU; T9, T10 and T11 with their own tests on the node; T7 and T8 with the
unit tests of the build; T12 and T14 with their own failing cases.

---

## 12. The attack plan for the finished code

What an attacker of the finished M2 should try. The aim of every attack is one of four findings:
a state array or a hash that differs from the host's; a result that depends on the run; memory
written outside an array or left allocated; a gate tool that passes although something is wrong.

Inputs:

- Models without rows, without columns, without entries; one entry; one dense row; one dense
  column. The device must build them when forced and must not fall back.
- Column counts and row counts at page borders of the element sizes: 511 to 513, 1,023 to 1,025,
  4,095 to 4,097, and counts for which 4 C and 8 C are multiples of 4,096 and of 2 MiB (the
  overrun of the two arrays that are longer on the device).
- Row lengths at every border: 0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 255, 256, 257,
  8,192, 8,193, 65,535, 65,536, 65,537, and one row with millions of entries
  (neos-4332810-sesia has one of 3,732,481). Many heavy rows in one model; a model of heavy rows
  only; a model of empty rows only.
- Infinite terms: 0, 1, 2 and many per row and side; 65,535 to 65,537; 100,000 and more, so that
  the sum of slots passes 2^32; a row of infinite terms that starts at a high slot; infinite
  terms on one side only; every term of a row infinite.
- Bounds: plus and minus infinity on either side, lower == upper, lower > upper, -0.0, integer
  columns with fractional bounds, bounds for which |a * bound| is just below, at and just above
  the infinite-term limit; the limit itself at 50, 1e20, 1e300 and at a value that makes a lane
  overflow (the comparison must then report the NaN, not pass).
- Coefficients: the largest and the smallest doubles, denormals, sums that cancel so that `lo`
  carries the value, signs that make every infinite term enter as -0.
- Columns: no entry, one entry (a singleton), a fixed singleton, all entries in one row; many
  singleton columns in one row.
- Input outside the contract in a release build (rows that are not sorted, duplicate entries,
  explicit zeros): nothing is promised, but host and device should stay equal where the kernels
  call the functions of `numerics.hpp` unchanged; a difference there shows a rewritten
  comparison.
- The instances of the sets on which the engine moves columns and rebuilds, so that the arrays
  the device built grow and are replaced during the call.

Option sets:

- The size switch: `host`, `device`, `auto` with `state_build_min_nnz` at the model's nonzeros,
  one below, one above, 0 and the largest int64; `device` in a tool without a device.
- Every combination of memory path, `host_arrays`, `huge_pages` (the refused combination must be
  refused), `host_part`, the form of the device memory, and each kernel variant; random
  combinations beyond the 20 of the unit test.
- The engine's own options with the device forced: the identity tool over seeds
  (`gprs_ident_device random`), whose models carry the random option draw of the campaign; every
  line must equal the host tool's.
- `--phase-hashes` on and off; `on_device_failure` in both positions; `byte_budget` at the plan,
  one byte below it, and 1.

Memory paths and sizes:

- The managed path forced on x86 through a whole presolve, on instances that grow and rebuild
  the column store.
- Page-locked host arrays through a whole presolve on the same instances; huge pages the same.
- The device forced at every size, the smallest models included, and at the largest that fits
  (`state_build_test --big`, complete and by groups).
- Two contexts in one process, used from two threads, one call each at a time; two processes on
  one GPU; a co-running GPU load while the array comparison runs 100 times.

Faults:

- Short device memory: another allocation holds device memory (as `state_build_test --memory`
  does), with the held amount varied so that each allocation of the build fails in turn, in both
  forms of the device memory. After each: the build returned false with the right reason,
  `device_bytes_now` is 0, the free device memory is what it was before (`cudaMemGetInfo`), the
  call gave the host's result with `built_by = host_after_device`, and with the switch at
  `error` the status is `failed`.
- Short host memory: a low limit on locked memory (`ulimit -l`) for `host_arrays = locked`; a
  managed allocation that fails. The fallback reason must be `host_memory`, and nothing may
  abort.
- A library bound set too small: `size_plan` in a release build, an assertion in an assertion
  build.
- A failure in the middle of the landing (a host array that cannot be made after some have
  been): no array half moved into a state.
- The planted faults of section 4 through `--fault`: each must be seen by the unit test, by
  `gprs_state_compare` with `m2_arrays.py`, and by the hash run with `m2_hashes.py`.
- A forced run that falls back silently: `m2_hashes.py`, `m2_arrays.py` and the summary line of
  the device variants must report a state that the device did not build.
- A compile option taken off one target, or `-ffast-math` added: `flags_check.py` must fail. An
  object that includes an engine header without the options, linked first: the bits of the host
  functions must not change (the link-order effect of PLAN:521).
- The time gate: the same binary as two sides must not fail the gate after the confirmation and
  must show the noise floor; a side that is made 6% slower on purpose must fail it; a series
  with runs of two hosts must be refused.
- The overhead columns: the parts must add up to the state seconds; the host part must not be
  negative; the seconds of a failed attempt must not appear as host seconds; the release must be
  measured on every side.

Tools of the repository the attacker can use: `gprs_state_compare`; `state_build_test` with
`--memory`, `--big` and `--dump-models`; the unit tests of the host and of the device project;
`gprs_presolve_device` with `--state-build`, `--memory-path`, `--host-arrays`, `--huge-pages`,
`--variant`, `--fault`, `--warm`, `--phase-hashes`; `gprs_ident` and `gprs_ident_device` with
`G/tools/run_ident.sh`; the campaign tools `gprs_fuzz` and `G/tools/run_campaign.sh`, whose
device variant is built as T8 builds `gprs_ident_device`; the text models of
`G/tools/numeric/models` with `gprs_numeric`; `G/tools/run_engine.py` (its `--reps` fails on
unequal hashes) and `G/tools/compare_runs.py`; the scripts `m2_arrays.py`, `m2_hashes.py`,
`m2_seeds.py`, `m2_time.py`, `m2_gate.py`; `flags_check.py`; `nm` and `objdump` for a lost
inline; `G/tools/with_node_lock.sh` for anything timed; the environment variables of
`tool_presolve.cpp`. For memory errors: the test resource with its guard words and 0xff fill,
the poisoned device outputs, the address sanitizer of the host compiler on the host unit tests,
and the memory checker of the CUDA toolkit if the node has it (not checked).

---

## Appendix. What changed against the draft, finding by finding

Taken means: the finding was checked against the place it cites and the spec was changed.

Fidelity critic:

| Finding | Verdict | Where |
|---|---|---|
| 1 (serious) the hash clause runs fewer sets than have stored hashes | taken; checked at final.json:224, PLAN:534, 546. The assertion build runs in the stricter form than the critic proposed (9.29) | 6.3, T8, 9.4 |
| 2 (serious) the base engine is defined by the rebase | taken; checked at PLAN:473, 533, 746, 748 | 1, 6.1, T16, 9.4 |
| 3 (serious) no record rule for decisions; three are the owner's | taken; checked at DESIGN:264-276, PLAN:464, 783-790 | 9 (head), T16 |
| 4 (serious) host work on the managed path for a reason that does not hold | taken for the constants, the derived sizes and the copies (a variant, measured); the lists and masks stay on the host with a planning reason, named as such and put before the orchestrator | 4.8, 8.2, 9.6, 9.7, T11 |
| 5 (serious) the row account: owner of the fill, the check, Q4, the look by hand | taken in all four parts; checked at PLAN:609, 746, 799 and REPAIR:59 | 3.2, T4, T6, 8.1, 9.5 |
| 6 (serious) the landing benchmark has no baseline; a variant without a switch; existing header parts | taken; checked in `state_build.hpp:83-99` and the stored runs | 3.5, 3.6, 3.7, 4.7, 4.9, 9.14, 9.30 |
| 7 the managed slab | taken; checked at PLAN:135 | 3.1, 3.3, 9.26 |
| 8 AM-43 and AM-41 (c) not named | taken; checked at PLAN:482, 507 | 6.7 |
| 9 five open decisions are decided by the plan | taken | 9, "Decided by the plan" |
| 10 no hash run for huge pages and page-locked arrays | taken | 6.3 |
| 11 the first touch is a figure of its own | taken; checked at PLAN:691 | 3.7 |
| 12 the end test of AS-304 is owed | taken; checked in AS-304 | 8.1, T5 |
| 13 the term function is written twice | taken; checked in `state_build.cpp:75-97` and `bits_fold.hpp` | 4.6, T10, 9.21 |
| 14 a misquoted figure | taken; PLAN:692 has 5.7 to 13.8 GB/s | 8.2 |
| 15 the gate tools are not shown to fail | taken; checked at PLAN:139 | T14, 6.2 |
| 16 the distance of the threshold to the break-even | taken | 6.4 |

Identity critic:

| Finding | Verdict | Where |
|---|---|---|
| 1 (blocking) two outputs are one element longer on the device | taken; checked at `state_build.cu:339, 456-461, 791-792` and `hash.cpp:50-56` | 2.2, 3.3, T7 |
| 2 (serious) the width of the sum of slots | taken; checked in the prototype (`m0_kernels.cu:628`, `m0_ops.hpp:194`) and `m0/bits.json` | 4.6 |
| 3 (serious) host arrays nobody poisoned in the gate tool | taken | 3.2, 4 (level 1), 6.2, T7 |
| 4 (serious) `--big` covers eight arrays and no infinite term | taken; checked at `state_build_test.cpp:370-441`; the comparison by pieces is mine | 4.6, 7.3 |
| 5 (serious) four models that are not well-formed | taken; checked at `state_build_test.cpp:490-500`, `state_build.cpp:261` | 4 |
| 6 (serious) what the state hash covers; no hash at the build | taken; checked at `hash.cpp:64-100, 140-180`, `presolve.cpp:468`; the build hash | 3.7, 4 (level 3), 6.2, 6.3 |
| 7 the array clause is run once per path | taken | 6.2, 4.6 |
| 8 no case with other tolerances | taken | 4, 4.6 |
| 9 the bound for which the column type matters | taken | 4.6 |
| 10 what M0 measured is worded too widely; "ten" arrays | taken | 4.6 |
| 11 the contract for input that is not well-formed | taken | 2.1, 3.6 |
| 12 `compare_states` in four points | taken | T4, 3.2 |
| 13 zero-length arrays | taken; checked at `state_build.cu:106` | 3 (head), 3.2, 3.3, T7 |
| 14 the flags check and `-Xcompiler=-mfma` | taken | T12, 7.2 |

Performance critic:

| Finding | Verdict | Where |
|---|---|---|
| 1 (blocking) the managed array of C elements against the block of C + 1 | taken in the form of two device-only blocks. The critic's other form, an array with room for C + 1 elements and the size C, is rejected: it would let a kernel write behind the host length of a state array and change `array_t` for two arrays; the form taken costs 12 bytes per column and one device copy on the managed path | 2.2, 3.3 |
| 2 (serious) the default landing is the slowest measured form | taken; the figures were read again for three instances. Page creation by several host threads is listed as a point for the owner, as the critic asked | 3.5, 4.7, 9.14 |
| 3 (serious) the release of the state is outside every figure | taken; checked at `presolve.cpp:582-590` | 3.6, 3.7, 4.10, 6.5 |
| 4 (serious) the benchmark is not in the regime of the gate | taken; checked at `state_build_bench.cpp:28-32` | 4.10, 3.4 |
| 5 (serious) the per-instance clause fails on noise | taken in part; the script was run again. Taken: the noise floor is printed, a confirmation fixed in advance, no series repeated for a cell, median and largest printed. Rejected: "those cells are not failures of the gate" for cells below the threshold, because the clause counts every instance. Whether a cleared cell counts as met, and which reading is the condition, are put before the orchestrator, because both change the letter of the clause | 6.5, 9.10, 9.11 |
| 6 (serious) about forty device allocations per build | taken as a benchmarked variant against the current form; allocation and freeing are columns of their own | 3.1, 3.3, 3.7, 9.27 |
| 7 (serious) the warm-up | taken, with one addition of mine (its host memory goes back to the system) | 3.4 |
| 8 (serious) the rule that sets the threshold | taken in part. Taken: an instance counts once, state seconds, set once, a second series judges, the split without download and landing, the label. The margin of 10% departs from AS-307 and is an open decision with the plan's rule as the other option | 6.4, 9.28 |
| 9 (serious) overheads without a column | taken | 3.7, 7.4 |
| 10 (serious) the test above 2^31 nonzeros | taken, together with the identity critic's finding 4 | 4, 4.6, 6.6 |
| 11 the array type is measured for the first time at the gate; the device tool's host position | taken | 3.2, T3, T5, 6.5, T15 |
| 12 `state_build_bytes` and the libraries' storage; the managed outputs | taken; `"cub": 300600` was read in the stored files | 2.2, 3.8 |
| 13 no way for the inputs to stay where they are | taken | 3.3, 4.1 |
| 14 untimed campaigns without the lock | taken | 6.1, 6.6 |
| 15 one number of nonzeros for a cost with three sizes | taken as a report, as the critic says | 6.4 |
| 16 two figures quoted with the wrong meaning | taken; the totals 3.4915 s and 4.1455 s and the downloads 3.1026 s and 3.7735 s were read in `R/` | 1, 4.6, 4.7 |
