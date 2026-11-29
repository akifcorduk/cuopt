# Milestone M2 of the GPU plan (the device state build): what the plan and its amendments say

Written on 2026-11-29 by the reader of the plan, for an implementer who has not seen the plan.
The repository is `/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve`, branch
`feat/gpu-presolve`, head `d2e49ffc32f122524f31b686784a6cc5fdf2e3b1`. Nothing in it was changed.

## How to read this file

Every statement names its source as file and line. The files:

- `PLAN.md` = `design_summaries/gpu_mip_presolve/stage1_gpu_design/PLAN.md` (867 lines; a line is a
  whole paragraph, so a line number names a paragraph). Lines 29 to 202 are the plan text, 204 to
  452 the amendments AM-1 to AM-39, 454 to 867 the amendments AM-40 to AM-71. A later amendment
  replaces earlier text where it says so (PLAN.md:456).
- `final.json` = `.../stage1_gpu_design/final.json`. It holds the plan **before** AM-40 to AM-71
  (PLAN.md:456), so its text of M2 has to be read together with the amendments.
- `M0_REPORT.md` = `.../stage1_gpu_design/M0_REPORT.md`; `m0/*.json` beside it.
- `DESIGN.md`, `ASSUMPTIONS.md`, `HISTORY.md` = files of `design_summaries/gpu_mip_presolve/`.
- Code paths are relative to `gpu_presolve/`.

There are two milestones called "M2" in the plan text. This file is about M2 of the GPU plan (the
device state build). "M2 of the repair" is a milestone of the numerical repair
(`numeric_defects/design/REPAIR_DESIGN.md`), built on the host before M1 of the GPU plan
(PLAN.md:589, 744). Where the plan means the repair's M2 I say so.

What I read: PLAN.md completely; final.json fields `milestones` (M0, M1, M2, M3, M6, M7, M12),
`per_part` 1, 2, 19, 20, 22, 23, `hybrid_rule`, `identity_rule`, `acceptance`, `assumptions`,
`unsure`, `defects_open`, and a search of all other fields for "M2" and the words of the state
build; M0_REPORT.md lines 1 to 180 and its sections 3.10, 4.11, 5.3, 7.5, 8 (last line), 9.1, 9.6,
10, 11; DESIGN.md lines 27 to 66, 154 to 276 (A9 to A14), 395 to 570 (sections 2.1 to 2.5), 831 to
883, 956 to 1030; the code files named below at the lines named below.

What I did not read: `REPAIR_DESIGN.md` (everything about the repair below is what PLAN.md says
about it); HISTORY.md, except the headings of Entries 70 to 83 and the lines of Entry 83 that name
M2; ASSUMPTIONS.md, except its headings and the bodies of AS-304, AS-307, AS-308 and AS-531 and the
sentences of AS-290, AS-455, AS-465, AS-482 that name M2; `device/src/state_build.cu` (961 lines),
the device bench, the stored device results under `results/stage1/device/`; `src/state_ops.cpp`,
`src/state_storage.cpp`; the m0 JSON files beyond a search for M2 and the state build, the
consequences of `m0/bits.json` and the inventory table of `m0/model.json`; `verification.json`, the
designs and critiques of the design round. Nothing was built or run.

---

## 1. The content of M2, item by item

The milestone as final.json has it (final.json:227-228):

> M2 Device state build under today's engine (no result changes); runs beside M3 to M5.
> Content: Device context and the memory resource with the pinned and the managed path; the
> existing device build plus the singleton counts of rows and the fold kernels in lane order
> (fold on the input bounds; the start step stays on the host as today); state_t takes arrays
> that are moved in (no zero fill, huge pages on request); a size switch; the overhead columns
> for upload, download, device seconds and landing.

The amendments change three things in the title and add two items to the content:

- "today's engine" is the base engine of the plan: the head of the project branch after the
  stateless milestones of the numerical repair, with the repair's switches at their new defaults
  and every switch that the GPU plan designs in its old position (AM-40, PLAN.md:473).
- "runs beside M3 to M5" is replaced. M2 runs beside the stateless milestones of the repair and
  beside M1 of the GPU plan. It starts when the timing run m0b has left the node (AM-67 item 4,
  PLAN.md:746). That run is reported and M2 "starts now" (AM-70 (e), PLAN.md:860; HISTORY Entry
  83, HISTORY.md:5608). The scope is worded there as "the device state build; device code and the
  storage of the state" (PLAN.md:746).
- "no result changes" stays. M1 and M2 "do not depend on the refuted criteria" of M0
  (PLAN.md:758).
- Added: M2 builds the memory resource interface with a host backend and the huge-page option
  (AM-47, PLAN.md:546; AM-67 item 4, PLAN.md:746).
- Added: M2 reserves the three arrays of the row account in the layout of the state (AM-53 (f),
  PLAN.md:609; AM-67 item 4, PLAN.md:746).

### 1.1 The device context

The content names it with two words and the plan gives it no section of its own. What other
places of the plan fix about it:

- Its creation time is reported apart from every other figure: "context creation apart"
  (section 7 item 10, PLAN.md:148; criterion 10, final.json:282). The time gate of the plan says
  the same: "The device context and the adapter's conversions are reported apart"
  (AM-41 (c), PLAN.md:482). A stored figure is 0.68 s once per process; the machine is not named
  and the figure is in no M0 result (PLAN.md:488).
- Gates are measured on a warm call, which means that the context and the memory pools exist
  already; the cold start is reported apart (assumption 20, final.json:576-578). The owner has
  not confirmed the warm call (PLAN.md:482, 786).
- A self-test of the arithmetic with stored result bits runs at the first host call and at
  device context creation and fails hard (AM-17, PLAN.md:306). M1 puts the call into both
  libraries (AM-44 (d), PLAN.md:519). It costs 181 to 228 microseconds per device call
  (PLAN.md:521). M2 builds the context that this call hangs on; see open point 6 in section 6.
- Inside cuOpt the context and the pools are to be owned by the caller. That is content of M12
  and is not designed (final.json M12 content, line 278; `defects_open` item 12). So the context
  of M2 must be an object that a caller can hand in later, not a hidden global.
- In the code today the device builder owns its context: `state_builder_t` and
  `device_info_t::context_seconds`, "first CUDA call to a usable stream"
  (device/include/gprs/device/state_build.hpp:122-135).

### 1.2 The memory resource, its interface, the pinned and the managed path

AM-47 (PLAN.md:543-547) gives M2 the item that the old text of M0 held and no M0 task did:
"The memory resource interface with a host backend and the huge-page option" (final.json M0
content, item 7). The reason given: M2's own content is "the memory resource with the pinned and
the managed path" and "state_t takes arrays that are moved in" (PLAN.md:547). The decision was
taken by the assistant under amendment A14 of DESIGN.md; its reversal is to move the item to a
later milestone before that milestone starts (PLAN.md:546).

What the resource has to serve, from section 6 of the plan (PLAN.md:135):

- **x86 path, which the plan calls the pinned path.** The state arrays are device memory. In the
  regime where a small state is handed to the host, "the host state takes its arrays from a pool
  of the presolve's memory resource", and a hand-over is a whole copy.
- **Managed path, for Grace Hopper.** "The same arrays in one managed slab with preferred
  location GPU and accessed-by host; host_access waits for the stream and returns the array
  itself; cudaMalloc memory is used for nothing the host must read. That path is functional only
  until a node is measured and is tested on x86 by forcing managed memory."
- **Host arrays of every path.** "The host arrays of every path come from the presolve's memory
  resource, so that device-built arrays are moved in without a zero fill and huge pages can be
  asked for (with huge pages the host constructor goes from 34 to 24 s on 15 instances, HISTORY
  Entry 32). Without CUDA the host state on ordinary memory and the host executor are the whole
  engine."

The interface itself is described only in the older design text: "One presolve-owned memory
resource with a `host_access(range, mode)` / `release` pair" (DESIGN.md:437), and section 6 of the
plan uses the name `host_access` (PLAN.md:135). The plan gives no signature.

The switches (both change time only, PLAN.md:186): `memory_path = auto | pinned | managed` and
`huge_pages = off | on` (assumption 19, final.json:571-573). The register says neither exists in
the code (ASSUMPTIONS.md, AS-308, "Switch").

No Grace Hopper node is in any gate: the managed path is tested by forcing it on x86
(AM-31, PLAN.md:393; DESIGN.md:177-178).

What later milestones will ask of the resource (so that M2 does not block them): M6 measures the
landing of results "as device arrays, in pooled memory, in pinned memory, and in pageable memory
created in the call" (AM-61, PLAN.md:691); the memory fallback H7 needs a size plan and a byte
budget (PLAN.md:116, 375); M12 lets the caller own the pools (final.json:278).

Measured facts that size the work (all of node V, one H200, the engine `aa757b81f`): a copy of
the whole state into pageable memory that exists costs 1.0 to 8.8 ms down and 1.1 to 12.9 ms up
below 1e7 nonzeros; states of 5.8 to 7.2 GB cost 0.35 to 0.45 s down and 0.62 to 0.77 s up,
pinned 0.11 to 0.14 s; creating the host memory inside the call adds 0.39 to 0.45 s per GB
pageable and 0.26 to 0.32 s per GB pinned (PLAN.md:692; M0_REPORT.md:171).

### 1.3 "The existing device build plus the singleton counts of rows and the fold kernels in lane order (fold on the input bounds; the start step stays on the host as today)"

**The existing device build.** It is `device/src/state_build.cu` with the interface
`device/include/gprs/device/state_build.hpp`. It returns eight arrays: `csc_start`, `csc_size`,
`csc_index`, `csc_value`, `csc_twin`, `csr_twin`, `down_locks`, `up_locks`
(state_build.hpp:61-73). The plan says of it: "transpose with twins by the stable radix sort that
exists (G/device/src/state_build.cu, bit-equal in 3,734 builds)" (PLAN.md:88). It is 961 lines
with 508 lines of tests and 816 of bench (PLAN.md:165). It is not integrated into the engine
(DESIGN.md:154-157, 188-189). cuSPARSE's transpose stays a benchmarked variant, because its order
inside a column is only observed, and its sparse product cannot give the lane fold (AM-36,
PLAN.md:427).

**The whole device algorithm of the part "state build"**, of which M2 builds a subset
(section 3.1, PLAN.md:88; final.json:8): upload of the CSR and the row and column arrays from
pageable memory; column counts by an integer histogram and column starts by an exclusive scan;
the transpose with both twin arrays by the stable radix sort; the locks by the existing integer
kernel; "singleton counts of rows by a map over columns"; "both activities of every row by fold
kernels in the lane order of numerics.hpp (lane groups of a warp up to 64 entries, one block of
256 lanes above; infinite terms counted in the scan into two uint16 arrays, one integer atomic per
thread only when its count is not zero)"; list masks by a fill; scheduling lists of rows and
columns by length class by a stable partition. Its conflict rule: "None: maps, a histogram, a
scan, a sort with unique keys, integer sums" (final.json:11). The content of M2 names the
singleton counts and the fold kernels; it does not name the masks and the scheduling lists (see
open point 8).

**Singleton counts of rows.** Per row the number of live columns whose one live entry lies in the
row (include/gprs/state.hpp:277-279). The host computes it after the transpose by a loop over the
columns (src/state_build.cpp:315-318).

**Lane order.** It is the summation order of an activity that the engine fixes for every engine:
"the n live entries of the row, in storage order, are dealt to activity_lanes(n) lanes (entry k
to lane k mod lanes), each lane adds its terms in order with dd_add_product, and the lanes are
merged by for (off = lanes / 2; off > 0; off /= 2) lane[l] = dd_add(lane[l], lane[l + off]),
l < off" (include/gprs/numerics.hpp:154-158). A row up to 64 entries has up to 64 lanes, so that a
lane holds at most two entries; a longer row has 256 lanes (numerics.hpp:159-170). The host code
is `fold_light_row` and `fold_heavy_row` (src/state_build.cpp:132-209). The plan's words for it:
"entry k of the row in storage order to lane k mod lanes, compensated lanes, the fixed merge
tree" (PLAN.md:70). "Fold kernels in lane order" are device kernels that add each row in exactly
this order, so that the stored words equal the host's.

Measured in M0: the lane fold on the device equals the engine's activities on 38,731,171 rows
per pass and variant (50 instances), on 3,040 generated rows and on 1,880 rows up to 200,000
entries with 65,535 to 65,538 infinite terms (PLAN.md:474, 560; M0_REPORT.md:146). "The
one-lane-per-thread form is bit-equal, also for rows with more than 65,535 infinite terms with
int32 counts. The fold is invariant under a rotation of the lanes" (m0/bits.json, consequence 9,
which names "M2 and M7 fold kernels"). The kernels of M0 are scratch code on the branches
`m0/device-kernels` and `m0/bits`; a scratch patch of M0 that a later milestone uses is rebased on
the base engine first and gives the base engine's hashes with its switch off (AM-46 (c),
PLAN.md:535).

**What the fold has to produce in M2.** The activity of today's engine is six arrays per side
(include/gprs/state.hpp:86-92): `hi`, `lo` (the compensated sum of the finite terms), `inf_count`
(int32, exact), `inf_slot` (int64, the sum of the CSR slots of the counted terms), `max_term`
(the largest |a * bound|) and `updates` (uint32, the number of finite terms summed). The gate of
M2 compares every state array, so M2 has to give all six with the host's bits (see open point 2:
the part description speaks of uint16 counts, which belong to the later form of the state).

**"Fold on the input bounds; the start step stays on the host as today."** The start step is the
first step of a presolve call: it deals with sides that cross within the tolerance, rounds the
bounds of integer columns and fixes columns with equal bounds (final.json:15;
src/presolve.cpp:137, called at src/presolve.cpp:462-469, after the state is built at
src/presolve.cpp:582). Today the state is built on the bounds of the model as given, and the
start step then changes activities by two-term updates. The stored hashes hold those updated
activities ("64,520 columns are fixed by it on the 240", final.json:18). So in M2 the device folds
the activities on the bounds of the input model, the arrays go to the host, and today's start
step runs on the host afterwards, unchanged (final.json:16; `defects_taken` item 22,
final.json:372: "In M2 the device folds on the input bounds and today's start step runs on the
host afterwards; the start step moves before the fold only with activities as values"). The
device form of the start step belongs to M6 (final.json:248).

### 1.4 "state_t takes arrays that are moved in (no zero fill, huge pages on request)"

The reason is a measurement of the existing device build as a presolve call would get it: as the
first build of a fresh process it lost below 8.5e5 nonzeros, "with three quarters of its time in
the host sizing result vectors (15 instances, HISTORY Entry 32)" (final.json:9; ASSUMPTIONS.md,
AS-304). A `std::vector` that is resized fills its memory with zeros before the download
overwrites it. So the host state has to take over arrays that the device path filled, without a
zero fill, and those arrays come from the presolve's memory resource, which can use huge pages
when asked (PLAN.md:135). "On request" means that huge pages are a switch that is off unless set
(`huge_pages = off | on`, final.json:572).

Today `state_t` has one constructor that builds everything from the model
(include/gprs/state.hpp:257; src/state_build.cpp:246-341) and all its arrays are `std::vector`
(state.hpp:62-69, 86-92, 266-300). The driver builds it at one place (src/presolve.cpp:582). The
device builder already has two measurement aids for this point: `untouched_destination` and
`download_resize_seconds` (device/include/gprs/device/state_build.hpp:83-86, 97-99). The code
inventory of M0 assigns to M2 the constructor ("arrays moved in from the device build"), the fold
functions of `src/state_build.cpp` ("the fold: one source for host and device kernels") and the
entry of `presolve()` ("size switch of the device build; device context and self-test"); it counts
3 files, 285 source lines, 534 interface lines, 2 test files with 14 tests and 1 wrong engine
(m0/model.json, table T6; the inventory file is on branch `m0/model`,
`gpu_presolve/results/gpu_s1_m0/model/inventory.txt` lines 103, 266, 375-386; it is of the
engine `aa757b81f` and is a reading of the plan by the M0 model task, not plan text).

A build without CUDA stays the whole engine on ordinary memory (PLAN.md:78, 135; criterion 12,
PLAN.md:178).

### 1.5 The size switch

The plan gives the switch no name. Its default is stated once, in the part description: "In
milestone M2, under today's engine, it has a threshold of its own (1.3e6 nonzeros until the warm
crossover is measured)" (final.json:7). The figure comes from the stored measurement of the
existing device build: as the first build of a fresh process the device loses up to 850,000
nonzeros and wins from 1.3 million (ASSUMPTIONS.md, AS-304). The register says "no switch yet:
needs one (a size switch)" (AS-304, "Switch").

The gate needs three positions: the default, the device build forced for every model, and the
host (final.json:229). The plan's general switch for this is `executor = auto | host | device`
(assumption 16, final.json:556-557).

How it stands to `device_min_nnz`: `device_min_nnz` is the threshold of the finished hybrid rule.
Below it "the host does the whole call and nothing is uploaded" (H1, PLAN.md:110); from it "the
device builds the state and owns it until the output" (H2, PLAN.md:111). It stays at 100,000,
provisional, is not raised on a model, comes from a stored crossover measurement and may not
exceed 200,000 without the owner's consent (AM-59, PLAN.md:677; criterion 2, PLAN.md:170). The
table of provisional values names M12 as the first milestone that measures it on the engine
(PLAN.md:634). The switch of M2 decides something narrower: who builds the state while the whole
engine still runs on the host. Its measured warm crossover is the first of the stored crossover
measurements "device forced against host, per part and size class" that H1 and criterion 2 ask
for (PLAN.md:110, 170), and the register lists it as one of the two things that will set
`device_min_nnz` (ASSUMPTIONS.md, AS-455, "Switch"). Whether the two are one option or two is not
said (open point 1).

The switch changes time only: with the arrays bit-equal no value of it can change a result
(PLAN.md:107, 186). Every hybrid value is "a function of the model and the settings. Nothing is
read from the machine" (PLAN.md:107), so the switch is a count of input nonzeros and a setting,
not a reading of the GPU.

### 1.6 The overhead columns for upload, download, device seconds and landing

The owner's rule: the time outside the rules (state build, storage, output, hash, adapter,
transfers) is reported with every run by `gpu_presolve/analysis/overheads.py` (DESIGN.md:154-157).
The plan's list for the finished engine: "upload, download, hand-overs (count, bytes, seconds),
column merges, rebuilds, record flushes, output, hash, landing of results in host memory, context
creation apart" (section 7 item 10, PLAN.md:148), "as columns of overheads.csv" (criterion 10,
final.json:282). M2 adds the first four that exist once a device builds the state: upload,
download, device seconds and landing. "Landing" is the arrival of device results in host memory;
AM-61 keeps "the landing of the results in host memory and the first touch of host memory" as
figures of their own, reported per size class (PLAN.md:691).

Today the result has `seconds_state`, `seconds_start`, `seconds_storage`, `seconds_finish`,
`seconds_hash` (include/gprs/presolve.hpp:519-531), and `results/stage1/overheads.csv` has the
columns `state_seconds`, `start_seconds`, `storage_seconds`, `finish_seconds`, `hash_seconds`. The
device builder times `alloc`, `upload`, `device`, `download`, `free` and the part of the download
that sizes the vectors (device/include/gprs/device/state_build.hpp:91-110).

### 1.7 What every milestone carries besides its content

- One commit, pushed; the register entries of the milestone with their switches; the history
  entry (AM-35, PLAN.md:423). Every assumption gets an entry in ASSUMPTIONS.md with its switch
  (DESIGN.md:171-176). For M2 that is at least the size switch, `memory_path`, `huge_pages` and
  what a failed device allocation does.
- The contraction options on every device source, and the list of the device sources in the
  build files (AM-44 (a), PLAN.md:516; section 4 below).

---

## 2. The gate of M2, clause by clause

The gate as final.json has it (final.json:229):

> Every state array bit-equal on the 240, the 40 and the hand-made models. Every stored hash equal
> with the device build forced, three runs, both memory paths. The warm crossover is measured by
> size class. With the default switch no instance is slower than the host by more than the larger
> of 5% and 2 ms (smallest of three alternating runs), and the state build is faster in the sum
> from its threshold up.

### 2.1 Against which engine, and on which commit

AM-40 names the gate of M2 among the gates it changes (PLAN.md:471). "In every gate and criterion,
'today's engine' is the base engine: the head of the project branch after the stateless milestones
of the numerical repair (AM-46). In it the switches that those milestones bring are at their
defaults of REPAIR_DESIGN.md (the new positions; propagation_rounding at column, today's position),
and every switch that this plan designs (section 11, AM-13, AM-49, row_account) is in its old
position. The report of M1 names its commit and stores its hashes and its seconds" (PLAN.md:473).

"M2 is built on the head of its start and is rebased on the base engine before its gate; its gate
is evaluated against the base engine (AM-40)" (AM-67 item 4, PLAN.md:746). So the work starts on
the present head, and the gate is run only after a rebase onto the commit that M1's report names.
The stateless milestones of the repair are S0, then M1 and M3, then M2 of REPAIR_DESIGN.md
(PLAN.md:744); the register adds a step M1b between them (ASSUMPTIONS.md, AS-482, heading).

For M2 the base engine means: activities updated incrementally, lists in the order of the first
event, the chain hash, rows above 8,192 entries folded as one fold of 256 lanes, no row account.
These are the old positions of the switches `activities`, `list_order`, `hash_kind`,
`long_row_order` and `row_account` (PLAN.md:186, 565, 610).

### 2.2 "Every state array bit-equal on the 240, the 40 and the hand-made models"

- The comparison is array by array between the state that the device path builds and the state
  that the host constructor builds, before the start step. The plan's general form: "Both hold the
  same arrays with the same slots, so a hand-over is a copy and 'device equals host' is tested
  array by array" (PLAN.md:78). The arrays are listed in section 3 below.
- It covers the three arrays of the row account "once they exist" (AM-53 (f), PLAN.md:609).
- The layout arrays (start, used, capacity, size) are part of it here: they are compared "only
  between executors that claim an equal layout" (AM-18, PLAN.md:311), and a fresh build has one
  layout, no dead slot and no free capacity (src/state_build.cpp:264-289).
- A NaN in a compared array fails the comparison (AM-45, PLAN.md:526).
- **The 240** are the 240 MIPLIB benchmark instances (PLAN.md:34): 93, 21, 29, 67, 28 and 2
  instances in the classes below 5e4, 5e4 to 1e5, 1e5 to 2e5, 2e5 to 1e6, 1e6 to 1e7 and from 1e7
  nonzeros (PLAN.md:458). The list is `testbed/benchmark240.json` (233 entries under `main` and 7
  under `status`; DESIGN.md:62-64). The files are on the node under
  `/home/scratch.acoerduek_sw/cuopt_dev/datasets/mip/miplib2017` (field `dataset_dir` of that
  file).
- **The 40** are the testbed: "the 31" below 1e7 nonzeros and "the nine" above (PLAN.md:34). The
  list is `testbed/testbed.json`, field `main` (40 entries; the table is DESIGN.md:969-1010), with
  four status instances beside it (DESIGN.md:1016-1017). Same dataset directory, plus
  `/home/scratch.acoerduek_sw/gpu_presolve_deps/miplib_extra`. 17 of the instances exist on the
  Mac as dumps in `local_dumps/` ("the 17", PLAN.md:208).
- **The hand-made models.** The plan does not say which models these are (open point 4). The
  device test has a set of "small models made here": empty models, single entries, dense rows and
  columns, a diagonal, long runs of empty lines, rows and columns above 8,192 entries, random
  models, rows that are not sorted, duplicate entries, and two planted faults
  (device/test/state_build_test.cpp:8-12, 453-506).

### 2.3 "Every stored hash equal with the device build forced, three runs, both memory paths"

- **Stored hash.** The hashes of the base engine, which M1 takes again at the base commit
  (AM-46 (b), PLAN.md:534; AM-40, PLAN.md:473). There are two kinds today: the hash of the reduced
  model (src/presolve.cpp:587) and, with the option `phase_hashes`, the state hash of
  `src/hash.cpp:140-177` with the hash of the record stack after every phase
  (src/presolve.cpp:382-385). M1 stores the sequences of phase hashes for the base engine on the
  unit models, the 240 and the 40 (AM-47, PLAN.md:546). The state hash covers every state array,
  the layout and the lists with their order (src/hash.cpp:137-139), so an equal sequence of phase
  hashes is a second proof of the first clause, through the whole call.
- **Device build forced.** The size switch is set so that the device builds the state of every
  instance, the small ones too.
- **Three runs.** This is the determinism test of the plan: "three runs, a co-running GPU load, a
  second GPU type, managed memory forced on x86 ... zero differences" (section 7 item 7,
  PLAN.md:145). The gate of M2 asks for the three runs and the two memory paths; the second GPU
  type is named at M6 and tested at M12 (PLAN.md:451; final.json:278).
- **Both memory paths.** The pinned path, and the managed path forced on x86 (AM-31, PLAN.md:393).

### 2.4 "The warm crossover is measured by size class"

- **Warm** means that the device context and the memory pools exist when the timed call starts;
  the first call of a fresh process is reported apart (assumption 20, final.json:576-578;
  criterion 6, final.json:282). The earlier measurement was of the cold call and is the reason for
  this clause: "that cost does not arise when the state stays on the device, so the crossover is
  measured again in M2 (warm) and M6" (final.json:9).
- **Crossover** is the size from which the device build is faster than the host build: "device
  forced against host, per part and size class" (H1, PLAN.md:110).
- **Size classes** are the six classes of PLAN.md:458.
- The device state build was not timed on the machine of M0; the model of M0 took its seconds
  from stored runs of another H200 machine (PLAN.md:826). M6 times it again "on the measurement
  node, in one series with the engine" (AM-61, PLAN.md:691).

### 2.5 "With the default switch no instance is slower than the host by more than the larger of 5% and 2 ms (smallest of three alternating runs)"

- This is the plan's rule for every device threshold (PLAN.md:119; criterion 6, PLAN.md:174;
  ASSUMPTIONS.md, AS-307): no instance slower than the host path by more than the larger of 5% and
  2 ms, each side taken as the smallest of three alternating runs.
- The instance sets of this clause are not named in the gate. The rule it comes from is stated
  "on the 240 and the 40" (PLAN.md:119).
- "A time gate has both of its sides measured on one machine in alternating passes. No stored
  second of V, N47 or N43 is the base of a later gate" (AM-40, PLAN.md:473; standing condition,
  PLAN.md:756). The rules for the order of the sides are in section 4.4 below.
- "The host" is the host state build of the base engine (AM-40). Whether the compared seconds are
  those of the whole call or of the state build is not said (open point 11).

### 2.6 "And the state build is faster in the sum from its threshold up"

Summed over the instances at or above the default of the size switch, the device state build
(with its upload, download and landing, since the engine runs on the host in M2) takes less time
than the host state build. The sets are again not named.

### 2.7 What the amendments add to every gate

One commit, pushed; the register entries with their switches; the history entry (AM-35,
PLAN.md:423). The review rules of cuOpt PR 2372 hold for the kernels: tests with MIP variable
types, and every kernel variant benchmarked before it replaces the current one (section 7 item 9,
PLAN.md:147).

---

## 3. The state as the plan defines it, and what M2 does with each array

### 3.1 The state of the base engine, which the gate of M2 compares

This is `state_t` (include/gprs/state.hpp:251-324) as the state hash lists it
(src/hash.cpp:140-177). "Existing" means: one of the eight arrays the device build returns today
(device/include/gprs/device/state_build.hpp:61-73). "New in M2" means: named by the content of M2.
For the other arrays the plan does not say where M2 makes them; they are copies of the input or
fills of a constant on the host today (src/state_build.cpp:250-340).

| Array (state.hpp line) | Type, per | How the host makes it (state_build.cpp) | In M2 |
|---|---|---|---|
| `csr.start` (63) | int64 per row | copy of `row_start` (264) | copy of the input |
| `csr.size`, `csr.used`, `csr.capacity` (64-66) | int32 per row | differences of `row_start` (265-270) | derived from the input |
| `csr.index`, `csr.value` (67-68) | int32, double per slot | copies of the model (271-272) | copy of the input |
| `csr.twin` (69) | int64 per slot | position of the entry in its column (304) | existing device build |
| `csc.start` (63) | int64 per column | exclusive sum of the counts (279-284) | existing device build |
| `csc.size`, `csc.used`, `csc.capacity` | int32 per column | column counts (275-286) | `csc_size` existing; the other two equal it |
| `csc.index`, `csc.value`, `csc.twin` | int32, double, int64 per slot | transpose in row order (294-304) | existing device build |
| `down_locks`, `up_locks` (290-291) | int32 per column | in the transpose loop (305-308) | existing device build |
| `row_lower`, `row_upper` (266-267) | double per row | copies (250-251) | copy of the input |
| `row_alive` (268) | uint8 per row | fill 1 (312) | fill |
| `row_free_size` (270) | int32 per row | equals `csr.size` (313) | derived |
| `row_version` (276) | uint32 per row | fill 0 (314) | fill |
| `row_singletons` (279) | int32 per row | loop over columns of size 1 (315-318) | **new in M2, on the device** |
| `min_act`, `max_act`: `hi`, `lo` (87-88) | double per row and side | lane fold of every row (335-337) | **new in M2, on the device** |
| `min_act`, `max_act`: `inf_count` (89) | int32 per row and side | counted in the fold | **new in M2, on the device** |
| `min_act`, `max_act`: `inf_slot` (90) | int64 per row and side | sum of the slots of the counted terms | **new in M2, on the device** |
| `min_act`, `max_act`: `max_term` (91) | double per row and side | largest finite term | **new in M2, on the device** |
| `min_act`, `max_act`: `updates` (92) | uint32 per row and side | number of finite terms summed | **new in M2, on the device** |
| `col_lower`, `col_upper`, `cost` (283-285) | double per column | copies (252-254) | copy of the input |
| `col_type` (286), `col_status` (287) | uint8 per column | cast of the input (320-323); fill live (324) | copy; fill |
| `implied_lower`, `implied_upper` (295-296) | double per column | fill -inf, +inf (325-326) | fill |
| `implied_lower_row`, `implied_upper_row` (297-298) | int32 per column | fill -1 (327-328) | fill |
| `implied_lower_version`, `implied_upper_version` (299-300) | uint32 per column | fill 0 (329-330) | fill |
| `row_frontier`, `col_frontier` (320-321) | a uint16 mask per line and one index list per consumer (state.hpp:107-121) | every row and column on its construction lists (339-340) | not named by M2; see open point 8 |
| `objective_offset`, `live_rows`, `live_cols`, `live_nnz`, `fixed_nnz`, the three change counters (303-314) | scalars | from the model (255-259) | scalars |
| `lane_scratch` (324) | host scratch | not part of the state (hash.cpp:139) | not compared |

So "the existing device build plus the singleton counts of rows and the fold kernels" is: the
eight existing arrays, one new integer array per row, and twelve new arrays per row (six per side)
from the fold.

### 3.2 The device state as the plan defines it for the finished engine

Section 6 (PLAN.md:132): "Matrix. The line stores of state_t on both sides: per line start
(int64), used, capacity, size (int32); per slot index (int32, -1 for a dead entry), value
(double), twin (int64). ... Rows: sides, alive, free size, singleton count, version, mask, and per
side of the activity hi, lo (its own array), largest term, uint16 count of infinite terms.
Columns: bounds, cost, type, status, locks, implied-bound records, mask, family data, the column's
contribution to the offset." Storage is in index order; two scheduling lists (rows and columns by
length class: six classes up to 64 entries, one class up to 8,192, longer lines) "made by a stable
partition after a build, a rebuild or a column merge" give the kernels their classes. "Sizes are
planned from the model before the first allocation."

Changed by amendments:

- **Counts of infinite terms.** Capped at 2, in two uint16 arrays; "the thread group that owns the
  row reduces and clamps; where a scan counts across rows it uses a 32-bit scratch that is
  clamped. No 16-bit atomic add is assumed." "The count type follows the activities switch: exact
  int32 counts in the position incremental" (AM-16, PLAN.md:301). The base engine is in the
  position incremental.
- **The single infinite entry.** "The fold gives, per side, the rank of the single infinite
  entry; it is valid when the count is 1" (AM-19, PLAN.md:317). Today's state stores the sum of
  the slots instead (`inf_slot`).
- **Masks.** "One byte array per list, or a 32-bit word with atomicOr on both sides; never a plain
  store into a shared 16-bit word" (AM-16, PLAN.md:301). Today's mask is one uint16 word
  (include/gprs/state.hpp:107).
- **Marks of the activities.** One mark per side of a row; a stored activity is always a fold
  (AM-48, PLAN.md:556-557).
- **Rows above 8,192 entries.** Folded in chunks of 8,192 under the switch `long_row_order =
  one_fold (today) | chunks`; "The device supports chunks only" (AM-49, PLAN.md:565).
- **Row account.** Three more arrays per row, see 3.4.
- **Versions and counters.** `row_version` is +1 per row changed in a step; the change counters
  count cells written (AM-15, PLAN.md:296).
- **Column store.** A reserve of at least 2.051 times the input nonzeros and a compaction rule
  (AM-57, PLAN.md:665).

### 3.3 Byte counts

- Plan: "About 40 bytes per nonzero, 100 per row and 90 per column persistent; sort scratch up to
  32 bytes per nonzero for a full rebuild (2.57e8 nonzeros: 10.3 GB plus 8.2 GB)" (PLAN.md:132).
  The 40 bytes per nonzero are two stores of 20 bytes per slot (int32 index, double value, int64
  twin).
- Measured on the device image of M0: "exactly 40 bytes per slot, 119 per row and 89 per column
  (model task, recomputed from 49 hand-over blocks, V)" (PLAN.md:609).
- With the row account: 17 bytes more per row, so "117 bytes per row where the plan has 100" and
  "136 per row with the account" on the M0 image (PLAN.md:604, 609).
- With the reserve of the column store: "the column store then takes about 41 bytes per input
  nonzero where the plan counts 20, so the two stores take about 61 bytes per nonzero where the
  plan has about 40" (recomputed in the amendment, not measured; PLAN.md:665).
- The memory plan `plan_memory` also counts: "the uploaded input that the output step compares
  against (12 bytes per nonzero plus row and column arrays), the reduced model next to the state,
  the record arrays and the saved-entry pool, fold and candidate buffers, and a reserve for the
  column store" (AM-29, PLAN.md:375). Peaks recomputed from stored sizes: 18.6 GB on
  neos-4535459-waipa by the plan's formula, 21.7 GB with the uploaded input (PLAN.md:376).
- These are figures of the finished device state. M2 builds a tight state (capacity equal to
  size, as the host does), keeps it on the device only until the download, and needs the sort
  buffer of the transpose on top (`library_buffer_bytes`, `device_bytes_peak`,
  device/include/gprs/device/state_build.hpp:100-103).

### 3.4 The row account (AM-53): reserved by M2, built by M3

- The arrays: `row_left`, one double per row, what the row has left of the tolerance, start value
  `tol.feasibility` = 1e-6; `row_err`, one double per row, the booked noise, start value 0;
  `row_flags`, one byte per row, with the bit "dirty". 17 bytes per row. "They are history: they
  cannot be recomputed from the matrix, the sides and the bounds" (PLAN.md:604). The plan does not
  state a start value for `row_flags`.
- What M2 does: "M2: the state build fills the three arrays with the start values or with the
  input arrays, and its gate 'Every state array bit-equal' covers them once they exist; M2 starts
  before M3 and reserves them in the layout" (PLAN.md:609). "The input arrays": the options accept
  `row_left` and `row_err` as input, for a second presolve and for a re-entry from a later phase
  (PLAN.md:608).
- What M3 does: "The account is built once, with M3 of this plan, behind the switch row_account =
  on | off" (PLAN.md:610). The arrays enter the state hash and the step hash "in the new position
  of the switch only" (PLAN.md:608). `plan_memory` and the state bytes of the hand-down rule count
  them (PLAN.md:609).
- None of the three arrays exists at the head: the words `row_left`, `row_err`, `row_flags` and
  `dirty` do not occur in `include/gprs/state.hpp`, `src/state_build.cpp`, `src/hash.cpp` or
  `include/gprs/presolve.hpp` (grep at `d2e49ffc3`).
- The byte `col_flags` of the repair is not part of AM-53 and not of the plan (PLAN.md:604).

### 3.5 Which arrays belong to later milestones

| What | Where the plan puts it |
|---|---|
| uint16 counts capped at 2, the rank of the single infinite entry, no `updates` and no `inf_slot` | the position `activities = values`: M3 on the host (PLAN.md:301, 317, 555-557; final.json:10, 233), the device from M6 |
| one mark per side of a row | M3 (PLAN.md:556) |
| the chunk fold of rows above 8,192 entries, one function for both executors in numerics.hpp | M3 (PLAN.md:565) |
| the error bound of a fold | M3 defines it (PLAN.md:802) |
| the row account as working arrays, its value functions, its hash | M3 (PLAN.md:610, 747) |
| masks as byte arrays or 32-bit words; work lists compacted or tested by flag | AM-16, AM-58; M6 builds the lists and the status record (PLAN.md:301, 671) |
| scheduling lists by length class | made "after a build, a rebuild or a column merge" (PLAN.md:132); M6 ports the rebuild and the column merge (final.json:248) |
| the uploaded input kept for the output step, the reduced model on the device, the sum hash | M6 (final.json:248; PLAN.md:375) |
| record arrays with the flush | M6; the saved-row pool M10 (final.json:248, 267) |
| the reserve of the column store and its compaction rule | measured by M5 on the host and M6 on the device (PLAN.md:665) |
| the column's contribution to the objective offset, the offset tree | the batch form of the output, M5 and M6 (PLAN.md:65, 102) |
| the device start step | M6 (final.json:248) |
| a host-to-device copy of a reduced state for a later phase | not designed (AM-37, PLAN.md:433) |

---

## 4. Rules that bind device code from its first line

### 4.1 Identity of host and device

- **The rule.** "With and without a GPU: equal in every bit. For the same model and settings the
  reduced model, the record stack, every statistic counted in work units or findings, the status
  and the hash of the state after every step are the same for a build without CUDA, the host
  executor forced, the device executor forced, the hybrid rule with any thresholds, either
  candidate form, the pinned path on x86 and the managed path on Grace Hopper, any GPU type, any
  run and any co-running load. Reasons: one function of values per rule; one fold order for every
  floating-point sum; reductions under a total order; sorts on unique integer keys; integer
  atomics only; no library reduction of a floating-point sum" (PLAN.md:124; final.json:214).
  "What differs by design: seconds and the device counters."
- **Shared arithmetic.** "The arithmetic of every rule lives in shared headers of value functions
  (numbers in, numbers out) that both compile" (PLAN.md:78). Measured: 0 of 3,580,079,890 inputs
  differ between host and device with contraction off (PLAN.md:474).
- **Contraction (AM-44, PLAN.md:516-520).** "The option --fmad=false of nvcc and the host option
  -ffp-contract=off are set on every C++ and CUDA source that includes an engine header ... For a
  CUDA source the host option is written out for the host compiler of nvcc
  (-Xcompiler=-ffp-contract=off) ... The build files hold the list of the device sources."
  Measured reason: a second object that includes the engine's header without the option changes
  the engine's bits by link order (PLAN.md:521). The device library has both options today
  (device/CMakeLists.txt:67); its test and bench have the host option (lines 72, 79). The engine
  has three explicit fused multiply-adds (PLAN.md:517). The self-test runs at device context
  creation (PLAN.md:519). Inside cuOpt's build the bit test and the self-test are due at M6 for
  the device (PLAN.md:520); nothing of M2 is built inside cuOpt.
- **Preconditions (AM-17, PLAN.md:306).** The calling thread rounds to nearest and does not flush
  to zero; "the entry checks, or saves, sets and restores".
- **NaN and signed zeros (AM-45, PLAN.md:526).** "The bits of a NaN are not part of the identity
  of host and device. No double that is stored in the state, in a record or in the result may be a
  NaN, and no double that enters a hash. Assertion builds test the state arrays after every step.
  Step equality fails on a NaN in a compared array. No shared value function calls fmax or fmin on
  two zeros whose signs can differ." For the state build: the input model has no NaN
  (`well_formed`, src/state_build.cpp:34-44), so a NaN in a built array is a defect, and the fold
  kernels must not take a maximum of two zeros of unknown sign through `fmax`.
- **Sums (AM-13, PLAN.md:286).** Every floating-point sum over a line has a stated form. The
  activity is the lane fold. "thrust and cub sums of doubles are repeatable but never the host
  loop's bits" (M0_REPORT.md:150).
- **Hash and comparison over live slots (AM-18, PLAN.md:311).** Dead slots, free capacity and
  unfilled device arrays have no defined content. The existing builder can poison its outputs
  before a build for this reason (device/include/gprs/device/state_build.hpp:80-82).

### 4.2 Determinism

- "No floating-point atomic is used anywhere" (PLAN.md:67). Integer atomics only; reductions
  instead of atomics where an order matters (the owner's constraint; DESIGN.md:554-558).
- Sorts on unique integer keys, stable (PLAN.md:124). The default transpose is the stable radix
  sort; cuSPARSE's order inside a column is observed, not promised
  (device/include/gprs/device/state_build.hpp:20-35; PLAN.md:427).
- Which atomics exist (measured): "No atomic for 8-bit integers; for 16 bits only atomicCAS on
  unsigned short; 64-bit atomicMin exists" (M0_REPORT.md:150). So a count is added in a 32-bit
  scratch and a mask is a byte array or a 32-bit word (AM-16, PLAN.md:301).
- The review rules of cuOpt PR 2372: "counts in separate uint16 arrays, counted in the scan with
  one integer atomic only when nonzero, tests with MIP variable types, every kernel variant
  benchmarked before it replaces the current one" (section 7 item 9, PLAN.md:147;
  DESIGN.md:530-550).
- Compensated sums stay (the owner; DESIGN.md:502-504). Scaling stays off (DESIGN.md:41-46).
- The test: three runs, a co-running GPU load, managed memory forced on x86; zero differences
  (PLAN.md:145).

### 4.3 The hybrid rule, as far as M2 is touched

- "The driver chooses the executor of every step from numbers that are functions of the model and
  the settings. Nothing is read from the machine. Because both executors give the same bits, no
  value below can change a reduced model, a record or a work count; that claim is itself tested by
  forcing each value low and high and by drawing them at random" (PLAN.md:107).
- H0: "Build without CUDA, or executor = host: everything on the host" (PLAN.md:109). The host
  library stays plain C++17 and is the whole engine without CUDA; the device code is in `device/`
  (PLAN.md:78; criterion 12, PLAN.md:178).
- H1: below the size threshold "the host does the whole call and nothing is uploaded"
  (PLAN.md:110).
- H2: from the threshold the device builds the state "and owns it until the output"
  (PLAN.md:111). M2 builds the first half of that sentence. In M2 the state still comes down to
  the host, because every rule runs on the host.
- H3 and H4 (hand-down of a small state, AM-54) are M7; they read the state bytes, which count the
  row account (PLAN.md:609, 642).
- H7, the memory fallback: "when plan_memory(rows, columns, nonzeros, options) exceeds the byte
  budget, the whole call runs on the host. After a failed device allocation the call runs on the
  host with a logged warning (a switch makes it an error)" (PLAN.md:116). It is on the closed list
  of reasons for host work, with a bound: on the node of the acceptance no instance of the 240 and
  the 40 falls back (AM-29, PLAN.md:375). The switches: `byte_budget`; `on_device_failure = host |
  error` (assumption 21, final.json:581-583). Whether a failed allocation falls back or is an
  error is the owner's open decision D7 (PLAN.md:376, 770, 785). The existing builder returns
  false when the device has not the memory, leaves nothing allocated, "and the caller builds on
  the host" (device/include/gprs/device/state_build.hpp:148-154). The plan names no milestone that
  builds `plan_memory` (open point 9).

### 4.4 Measurement rules

- Overheads in every run (section 7 item 10, PLAN.md:148; DESIGN.md:154-157).
- "A time gate has both of its sides measured on one machine in alternating passes. No stored
  second of V, N47 or N43 is the base of a later gate" (AM-40, PLAN.md:473; PLAN.md:756). "Every
  figure names its instance set, its machine and its kind"; "No ratio divides seconds of one
  machine by seconds of another" (PLAN.md:458).
- AM-70 (c), a rule for every timed comparison from now on: "within a pass the sides are ordered
  so that over the passes each side follows each other side equally often, and no engine side runs
  right after a HiGHS run of the same instance unless every engine side does. The ratio that is
  reported is the ratio of the sums; the per-pass range stands beside it" (PLAN.md:858).
- AM-70 (b), written for M4 and M5: "a hot function that gets a second caller keeps its inlining.
  The gate of the off position (the batch switches off) is the time of the base engine within 2%
  in every size class on the 240, in alternating passes; a miss is repaired before the batch
  position is timed" (PLAN.md:857). The reason: one lost inline moved the summed host time by 0.07
  (PLAN.md:848, 857). The text names M4 and M5 only. M2 touches the host fold and the host state's
  storage, so the same care applies; whether the 2% gate of the off position binds M2 is not said
  (open point 11).
- Every kernel variant is benchmarked before it replaces the current one (PLAN.md:147).
- The lock helper for timed runs "is not fair; it is repaired before two works share a node
  again" (PLAN.md:756). The register keeps slot a for timed work and lets a timed pass run only on
  a slot on which nothing else runs (ASSUMPTIONS.md, AS-507, heading).
- Large dumps have no place on the node: the node scratch is 93% full and the large scratch is not
  mounted in the containers (PLAN.md:756, 782).
- A device campaign runs under a restartable driver (AM-35, PLAN.md:423).
- No later text may quote as a measurement: the device state build on the machine of M0, a second
  GPU type, a cold call, anything inside cuOpt's build (AM-69, PLAN.md:826, 832-833).

---

## 5. The border: what M2 does not build, and what it has to leave ready

### 5.1 M3, the state without history on the host (final.json:232-234; PLAN.md:747)

M3 is host work behind switches: activities as values with one mark per side (AM-48), work lists
as sets (AM-50), the rebuild decision on counters, the least-common-multiple scale, the sum hash
and the step hashes, budgets between steps (AM-51), the chunk fold for long rows (AM-49), and the
row account with its value functions and the extraction guard of the repair (AM-53). M2 builds
none of these. In particular M2 does not move the start step before the fold: that happens "only
with activities as values" (final.json:372).

What M2 leaves for M3: room for `row_left`, `row_err`, `row_flags` in the layout and in the size
plan (PLAN.md:609); a fold whose order lives in one place, because M3 writes the chunk form "into
the fold of numerics.hpp as one function for both executors, before the host fold is fixed"
(PLAN.md:565), and the rank of the single infinite entry and the capped counts become outputs of
that fold (PLAN.md:301, 317, 565).

### 5.2 M6, the device executor: foundation, storage, output, hash

Content of M6 (final.json:248): "The step interface with two executors; upload; start step; the
fold of marked rows; the status record; row rewrite, column merge and rebuild; output with
delivery as device arrays or as a download; the sum hash; record arrays with the flush; every
other step through the transitional rule (whole-state hand-over, seconds reported); the hybrid
rule with provisional values and a hand-over as a whole copy." Added by the amendments: delivery
and landing measured first; the device state build timed on the measurement node in one series
with the engine (AM-61, PLAN.md:691); the status record from the lists of the step (AM-58,
PLAN.md:671); the bit test of the device code inside cuOpt's build (AM-44 (e), PLAN.md:520); the
arrays of the row account in the hand-over (AM-53; AM-67 item 8, PLAN.md:750); the column merge,
the re-sort rule and the reserve of the column store measured on the device (AM-57, PLAN.md:665).
The gate of M6 runs "on both memory paths" (final.json:249).

None of this is M2: no step interface, no executor choice per step, no state that stays on the
device after the build, no device start step, no status record, no storage step, no output, no
hash on the device, no record arrays, no hand-over of a changed state, no delivery of results as
device arrays.

What M6 expects M2 to have left, each from the text above:

1. A device context that exists before a call and that a caller can own (final.json:228, 278).
2. The memory resource with its interface, a host backend, the huge-page option, the pinned path
   and the managed path that can be forced on x86 (final.json:228; PLAN.md:546). M6 measures
   landing in pooled, pinned and pageable host memory (PLAN.md:691).
3. A host `state_t` that takes arrays from that resource without a zero fill (final.json:228).
   The hand-over of M6 is "a whole copy" between the two sides of "the same arrays with the same
   slots" (PLAN.md:78; final.json:248).
4. The device build of every state array with the host's bits, as the first half of H2 "the
   device builds the state and owns it until the output" (PLAN.md:111). M6 keeps the result on
   the device ("The result stays on the device", final.json:8), so the build must not depend on
   the download.
5. The upload of the input (M6 names "upload"; the output step compares against the uploaded
   input, PLAN.md:375).
6. The fold kernels in lane order. M6 reuses them for "the fold of marked rows" (final.json:248)
   and M7 for the cascade families ("M2 and M7 fold kernels", m0/bits.json, consequence 9).
7. The three arrays of the row account reserved in the layout (PLAN.md:609, 746, 750).
8. The size switch with a forced position on each side, and the stored warm crossover by size
   class, which feeds `device_min_nnz` (final.json:7, 229; PLAN.md:110, 170).
9. The overhead columns for upload, download, device seconds and landing (final.json:228), on
   which M6 builds its "first measured costs of a step, of a hand-over and of landing results in
   host memory" (final.json:249).
10. Device sources that are in the list of the build files with both contraction options
    (PLAN.md:516), so that the bit test of M6 inside cuOpt's build finds them (PLAN.md:520).
11. A bench of the device state build that M6 can run "on the measurement node, in one series
    with the engine" (PLAN.md:691; `device/bench/` exists).
12. Register entries with switches for the size switch, `memory_path`, `huge_pages` and the
    behaviour after a failed allocation (PLAN.md:186, 423).

### 5.3 M7 and later

- M7 (cascade families on the device): the hand-down of a small state to the host and its host
  copy (AM-54, PLAN.md:642). M7 "builds no two-way hand-back, no warm pool and no ordered dirty
  records". Kernel variants are benchmarked against each other and against the Stage 0 kernels
  (final.json:254).
- M12: all thresholds fixed once; a second GPU type; the managed path on a Grace Hopper node
  (function and hashes; no condition of the go, AM-31); the cuOpt adapter with device arrays in
  and out, the context and pools owned by the caller, the byte budget next to cuOpt's heuristics
  (final.json:278). The adapter's conversions are a milestone of their own after M11
  (PLAN.md:754).
- Re-entry from later phases (AM-37, PLAN.md:433) needs a rebuild into new stores and a
  host-to-device copy of a reduced state. "None of this is designed or costed here."

---

## 6. Open points and contradictions that touch M2

Each point gives the places and the options. None is decided here.

1. **The size switch of M2 and `device_min_nnz`.** The part description gives M2 "a threshold of
   its own (1.3e6 nonzeros until the warm crossover is measured)" (final.json:7). AM-59 says
   `device_min_nnz` "stays at 100,000 and stays provisional" and criterion 2 caps it at 200,000
   without the owner's consent (PLAN.md:677, 170). The register reads the M2 crossover as an input
   of `device_min_nnz` (AS-455). Options: (a) a separate option for the state build under the host
   engine, with its own register entry, which ends when M6 lets the device own the state; (b) one
   option `device_min_nnz` whose default is 1.3e6 during M2, which contradicts the wording of
   AM-59 and criterion 2 until M6. The plan gives no name in either case.

2. **The type of the counts of infinite terms in M2.** The part description and the owner's
   review rule speak of "two uint16 arrays" counted in the scan (final.json:8; PLAN.md:147). The
   state of the base engine has exact int32 counts, the sum of the slots of the infinite entries
   and an update count (include/gprs/state.hpp:86-92), and the gate compares every state array.
   AM-16 says "The count type follows the activities switch: exact int32 counts in the position
   incremental" (PLAN.md:301). Options: (a) the fold kernels of M2 give today's six arrays per
   side (int32 counts, `inf_slot`, `max_term`, `updates`) and the uint16 form comes with the
   device form of `activities = values`; (b) the kernels give both forms from one scan, selected
   by the switch, so that M3 and M6 find the second form ready. Under either the gate needs
   today's arrays.

3. **Rows above 8,192 entries.** The base engine folds a long row as one fold of 256 lanes
   (src/state_build.cpp:176-209), and `long_row_order` is in its old position in the base engine
   (PLAN.md:473, 565). AM-49 says "The device supports chunks only" (PLAN.md:565). One block per
   row costs the device 1.3 to 2.5 ns per entry, 9.48 ms for the longest row of
   neos-4332810-sesia against 54 microseconds in chunks (PLAN.md:566). The chunk order changes the
   stored words of 81 of 2,589 long rows of the 240 at the state build (PLAN.md:566), so a chunk
   fold cannot pass "every state array bit-equal" against the base engine. Options: (a) M2 folds
   long rows on the device in today's order (bit-equal, slow on a few rows) and the chunk form
   replaces it when M3 brings the switch; (b) M2 builds both orders behind `long_row_order` and
   gates the old one; (c) M2 folds long rows on the host. The plan does not choose.

4. **"The hand-made models" of the gate.** The term is not defined (final.json:229). Options: (a)
   the small models of the device test (device/test/state_build_test.cpp:453-506), which is the
   set the existing build was compared on; (b) the unit models of the engine's tests (`tests/`),
   which M1's harness uses ("the unit models, the 240 and the 40", PLAN.md:546); (c) both. Tests
   with MIP variable types are required in any case (PLAN.md:147).

5. **When the gate can be run.** M2 starts before the base engine exists and is rebased before its
   gate (PLAN.md:746). The stored hashes of the base engine are taken by M1 (PLAN.md:473, 534). So
   the gate waits for the stateless milestones of the repair and for the hashes of M1. Options:
   (a) the gate of M2 is run after M1 has stored its hashes; (b) M2 stores the base hashes itself
   at the base commit, with the host build, and compares against them. The plan does not say
   which.

6. **The self-test at device context creation.** AM-44 (d) gives the call to M1 "in both
   libraries" (PLAN.md:519); the device context is built by M2 (final.json:228); the code
   inventory of M0 assigns "device context and self-test (AM-17)" at the entry of `presolve()` to
   M2 and M6 (inventory.txt line 266 on branch `m0/model`). The self-test exists only on a branch
   and nothing calls it (ASSUMPTIONS.md, AS-461, heading). Options: (a) M2 leaves the place of the
   call in the context and M1 adds the call when the two meet at the rebase; (b) M2 takes the
   device half of the self-test from the M0 branch.

7. **The dirty mark of a row (Q4 of AM-68, PLAN.md:799).** REPAIR_DESIGN.md says both that its
   stateless milestones "add no state" and that its M2 builds "the dirty byte". "If it does
   [outlive its batch], it is history in the base engine, a state array of M2 of this plan, and
   part of the state hash and of the step hash from the base engine on." To be settled "before the
   repair's M2 is merged and before M2 of this plan fixes the layout". Options (ASSUMPTIONS.md,
   AS-531): the mark lives inside one batch only; the mark is state from the repair's M2 on,
   hashed and handed over; the row account is built before the repair's M2. The assistant has said
   it decides this when the repair's M2 is started (AS-531). At the head no such array exists.

8. **Masks and scheduling lists.** The part description lists "list masks by a fill, scheduling
   lists of rows and columns by length class by a stable partition" as part of the device state
   build (final.json:8; PLAN.md:88). The content of M2 does not name them (final.json:228). The
   base engine's lists are a uint16 mask and index lists in event order
   (include/gprs/state.hpp:107-121), which the gate compares; the device's masks have another
   form (PLAN.md:301) and the scheduling lists exist only on the device. Options: (a) M2 makes
   today's lists on the host and leaves the device masks and scheduling lists to M6; (b) M2 builds
   the scheduling lists already, because its fold kernels need the length classes.

9. **`plan_memory` and the byte budget.** H7 and AM-29 define them (PLAN.md:116, 375) and section
   6 says "Sizes are planned from the model before the first allocation" (PLAN.md:132). No
   milestone is named. M2 is the first code that allocates device memory for a call. Options: (a)
   M2 builds `plan_memory` for the arrays it allocates (the state, the row account, the sort
   buffer) with the byte budget as a setting; (b) M2 keeps the existing behaviour (a failed
   allocation returns to the host) and M6 builds the plan.

10. **A failed device allocation: fallback or error (D7, open for the owner; PLAN.md:770, 785).**
    The plan's text is a fallback with a logged warning and a switch that makes it an error
    (PLAN.md:116); the register entry AS-288 says error (PLAN.md:376). The smallest GPU memory for
    which "complete" is claimed is open with it.

11. **What the time clauses of the gate compare.** "No instance is slower than the host" names no
    instance set and does not say whether the seconds are of the whole call or of the state build,
    nor whether "the host" is the base engine's build or the M2 build with the switch at host
    (final.json:229; PLAN.md:473). The change of the host state's storage (arrays from the memory
    resource in place of vectors) can move the host time with the device off. AM-70 (b) has a gate
    for that case, "the time of the base engine within 2% in every size class", but names M4 and
    M5 (PLAN.md:857). Options: (a) both sides are whole warm calls on the 240 and the 40, the host
    side is the base engine, and the M2 build with the switch at host is also held within 2% of
    the base engine; (b) only the gate's literal clauses.

12. **"The pinned path."** The plan calls the x86 path the pinned path (PLAN.md:124;
    final.json:571), section 6 describes it as device memory (PLAN.md:135), and the part
    description uploads "from pageable memory" (PLAN.md:88). The existing builder has three
    transfers: pageable, pinned, pinned in chunks
    (device/include/gprs/device/state_build.hpp:37-45). Which host memory the transfers of the x86
    path use is not fixed; it is a benchmarked choice. The gate's "both memory paths" means the
    x86 path against the managed path (PLAN.md:393).

13. **The warm call.** The gate measures a warm crossover; the convention is the plan's
    (final.json:576) and the owner's answer on the warm call is open (PLAN.md:482, 786). A stored
    statement says that at a first call, with the device context of 0.68 s, two instances are not
    faster than the HiGHS reference (PLAN.md:832). Options: warm only with the cold start reported
    (the plan), or the cold call in the gate.

14. **The order.** Starting M2 before the cheap column rules reverses the owner's amendment A9 of
    2026-11-27 ("The GPU state build is integrated after the cheap column rules",
    DESIGN.md:154). The assistant reads the owner's A13 as the go; the literal answer (D3) is open
    (PLAN.md:766, 783), and the whole order of AM-67 was started without the owner's look at the
    numbers of M0 (PLAN.md:757, 790).

15. **The form of delivery inside cuOpt** (device arrays or host memory; open for the owner,
    PLAN.md:691, 780). It does not change M2, where the state lands in host memory, but it decides
    how much the landing path of M2 is worth later.

16. **Where dumps go.** The node scratch is 93% full and the large scratch is not mounted in the
    containers (PLAN.md:782). State dumps of the nine are several GB each.

17. **Two wordings of when M2 runs.** Section 8 and final.json say "runs beside M3 to M5"
    (PLAN.md:154; final.json:227); AM-67 item 4 says beside the repair's stateless milestones and
    M1 (PLAN.md:746). AM-67 replaces section 8 where it differs (PLAN.md:742).

18. **The other points of AM-68 between the plan and REPAIR_DESIGN.md.** Q1, Q2, Q3, Q5 and Q6
    concern rules of a step and do not touch the state build (PLAN.md:796-801). Q7 (the error
    bound of an activity under `activities = recomputed`, PLAN.md:802) is defined by M3 with the
    fold; it touches M2 only in that today's bound is computed from `updates` and `max_term`
    (include/gprs/state.hpp:81-83), which M2 has to deliver. Q8 (whether the hash of the reduced
    model covers the returned account arrays and the low part of the offset, PLAN.md:803) is due
    before M3 gates the row account.

---

## 7. Every place that names M2 of the GPU plan

### PLAN.md

| Line | What it says |
|---|---|
| 88 | Section 3.1, the part "state build": device from `device_min_nnz`, the device algorithm, the host below the threshold. |
| 89 | Section 3.2: the start step runs with the executor of the state build. |
| 154 | Section 8: "M2 Device state build under today's engine (no result changes); runs beside M3 to M5." |
| 165 | The existing device state build is 961 lines with 508 of tests and 816 of bench. |
| 182 | Section 10: the recommended order reverses the owner's A9 on the GPU state build. |
| 427 | AM-36: cuSPARSE stays a benchmarked variant of the transpose; SpMV cannot give the lane fold. |
| 471 | AM-40 lists "the gates of M1, M2 and M3 to M5" among what it changes: the gate is against the base engine. |
| 544, 546, 547 | AM-47: M2 builds the memory resource interface with a host backend and the huge-page option; the reason quotes M2's content. |
| 601 | AM-53 lists "MILESTONES M2 (gate 'Every state array bit-equal')" among what it changes. |
| 609 | AM-53 (f): the state build fills the three arrays of the row account; the gate covers them once they exist; M2 starts before M3 and reserves them in the layout. |
| 691 | AM-61: M6 times the device state build on the measurement node, in one series with the engine. |
| 740, 741 | AM-67 lists M2 ("runs beside M3 to M5") among what it changes and quotes the old line. |
| 746 | AM-67 item 4: M2 beside the repair's stateless milestones and M1; starts when the run m0b has left the node; builds the memory resource interface; reserves the row account; built on the head of its start, rebased on the base engine before its gate. |
| 750 | AM-67 item 8: M6 with the device state build timed on the measurement node and the arrays of the row account in the hand-over. |
| 758 | AM-67, reason: "M1 and M2 do not depend on the refuted criteria." |
| 766 | AM-68, D3: this order starts the device state build (M2) before the cheap column rules, which reverses A9. |
| 799 | AM-68, Q4: a dirty mark that outlives its batch is a state array of M2; to be settled before M2 fixes the layout. |
| 826 | AM-69: the device state build was not measured on the machine of M0. |
| 860 | AM-70 (e): "M2 starts now (AM-67, item 4): the run has left the node." |

Lines that say "M2" and mean M2 of the numerical repair: 533, 589, 604, 744, 758 (second half),
799 (first half), 800.

### final.json

| Line | What it says |
|---|---|
| 7 | Part 1, where it runs: in M2 the state build has a threshold of its own, 1.3e6 nonzeros until the warm crossover is measured. |
| 8 | Part 1, the device algorithm of the state build. |
| 9 | Part 1, why the host: the crossover is measured again in M2 (warm) and M6. |
| 10 | Part 1: the same result as today for every array that exists today. |
| 16, 18 | Part 2, the start step: in M2 it stays on the host after the device fold, because the stored hashes hold activities that it changed. |
| 227-229 | The milestone M2: name, content, gate. |
| 283 | The order with the remaining rules: "The device track (M2, M6 to M10) and the host track (M3 to M5) run meanwhile." |
| 372 | Defect 22 of the critiques, repaired: in M2 the device folds on the input bounds and the start step runs on the host afterwards. |

### M0_REPORT.md and m0/*.json

| Place | What it says |
|---|---|
| M0_REPORT.md:91-93 | Decision 11: M2 (device state build; device code and the state's storage) starts when the timing run has left slot a. |
| M0_REPORT.md:118 | Verdict: "M1 and M2 can start." |
| M0_REPORT.md:268 | The memory resource interface of the old M0 text was done by no task. |
| M0_REPORT.md:272 | Section 9.1: "Now: M1 and M2, as planned, from the present head of the project branch." |
| M0_REPORT.md:277 | Section 9.6: M6 times the device state build on the measurement node. |
| m0/bits.json, consequence 9 | "M2 and M7 fold kernels: the one-lane-per-thread form is bit-equal, also for rows with more than 65,535 infinite terms with int32 counts." |
| m0/model.json, figures 20 and 21, table T6 | The code inventory: M2 touches 3 files, 285 source lines, 534 interface lines, 2 test files (14 tests), 1 wrong engine. |
| m0/model.json, `not_done` and assumption 9 | The device state build was not timed again on the machine of M0; its seconds come from stored runs of another H200 machine. |
| m0/report.json, `plan_changes` 25, `open` 15 | Name the milestone that carries the memory resource interface. |
| m0/amendments_workflow.json | The drafting of AM-47, AM-53 (f) and AM-67 item 4; a critic's finding that M2 had no reference engine, which led to the sentence on the rebase; the unsure note that "M2 reserves the three arrays before M3 builds them" is the drafter's reading. |

### DESIGN.md, ASSUMPTIONS.md, HISTORY.md (searched, not read in full)

| Place | What it says |
|---|---|
| DESIGN.md:48-60 (A4) | The device builds the state with the host's bits and needs only a size switch; cuSPARSE is allowed. |
| DESIGN.md:154-157 (A9) | The GPU state build is integrated after the cheap column rules; overheads are reported with every run. |
| ASSUMPTIONS.md, AS-304 | The device state build: measured crossover of the cold call, no switch yet, the gate of M2 in the register's words. |
| ASSUMPTIONS.md, AS-308 | The memory paths; M2 builds the memory resource interface; the switches are designed and not in the code. |
| ASSUMPTIONS.md, AS-455 | The warm crossover of M2 is one of the two things that set `device_min_nnz`. |
| ASSUMPTIONS.md, AS-465 | M2 reserves the arrays of the row account in its layout. |
| ASSUMPTIONS.md, AS-482 | The order after M0, item 4 on M2. |
| ASSUMPTIONS.md, AS-290 | Device fold kernels are designed for M2 and M7. |
| ASSUMPTIONS.md, AS-531 | The dirty mark (Q4) has to be settled before M2 fixes its layout. |
| HISTORY.md:4730, 5608 | Entry 72, point 11, and Entry 83, point 4: M2 of the GPU plan starts when the timing run has left slot a; it starts. |
