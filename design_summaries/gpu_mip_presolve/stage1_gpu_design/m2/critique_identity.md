# Critique of the M2 spec draft: identity of host and device, determinism, numerics

Written on 2026-11-29 against
`/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/gpu_m2/SPEC_draft.md`
(2,205 lines, read completely). "SPEC:n" is line n of that file. "G/" is `gpu_presolve/` in the
repository `/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve` at head `d2e49ffc3`.
"PLAN:n" is line n of `design_summaries/gpu_mip_presolve/stage1_gpu_design/PLAN.md`.
Nothing was built or run; the Mac has no CUDA. Every statement below is from a file I read.

## Verdict in short

The arithmetic of the spec is right: I checked the fold as the spec words it against the host
code line by line and found no input on which it gives other bits (table in the next section).
The engine path has no floating-point atomic, no order taken from a scatter and no library
reduction of a double. What is wrong is around the arithmetic. One interface cannot hold the two
arrays that are longer on the device than in the state, so a literal implementation writes past
the end of an array. The width and the type of the sum of slots are left to a prototype that sums
in 32 bits. And several tests cannot see a difference that they are meant to see. The findings
are ordered by weight.

## What I checked for each array the device fills, and what I found

| Array | Kernel as the spec words it | Host bits on every well-formed input? | Depends on thread timing? |
|---|---|---|---|
| `csc.size` | one integer `atomicAdd` per entry (SPEC:986) | yes; a column has at most R entries, R fits int32 (`state_build.cpp:33` forbids duplicates) | no, integer sum |
| `csc.start` | exclusive scan of the counts into int64 (SPEC:989; `state_build.cu:458-461`) | yes | no |
| `csc.index`, `csc.value`, `csc.twin`, `csr.twin` | stable radix sort of positions by column, then a gather (SPEC:995-1002) | yes; the stable sort is the sort on (column, position), the host's order (`state_build.cpp:294-304`) | no; the two variants whose order is not fixed by construction stay out of the engine path (SPEC:1003-1006) |
| `down_locks`, `up_locks` | local integer sums, integer atomics (SPEC:1012-1015) | yes; same comparisons as `state_build.cpp:295-308` (`state_build.cu:318, 349`) | no |
| `row_singletons` | map over columns with an integer atomic, or counted in the fold (SPEC:1028-1034) | yes; both forms count the columns of size 1 at the row of their entry (`state_build.cpp:315-318`) | no |
| `hi`, `lo` of both sides | one compensated lane per thread, fixed tree (SPEC:1085-1095) | yes, see the four points below | no; one thread per lane, one tree |
| `max_term` | maximum through the tree with the written comparison (SPEC:1141-1144) | yes; every operand is `fabs` of a finite product or of `a * 0`, so never a NaN and never -0 (`state_build.cpp:86, 94-95`) | no |
| `inf_count` | int32, tree or one atomic when nonzero (SPEC:1122-1133) | yes; at most n | no |
| `inf_slot` | "one on the slot sum" (SPEC:1127) | only if the sum is kept in 64 bits everywhere: finding 2 | no |
| `updates` | n minus the count (SPEC:1139) | yes; the host counts `!infinite` per entry (`state_build.cpp:96`) | no |

The four points I checked for `hi` and `lo`, because the device form differs from the host's text:

1. The first term. The host writes the first term of a lane as `hi = 0. + p`, `lo = 0. + error`
   (`state_build.cpp:87-90`); the device form calls `dd_add_product` on a lane that starts at
   (+0, +0) (`bits_fold.hpp:59` on `origin/m0/bits`). I followed `two_sum(0, p)` and the sum of
   the two errors for p = +0, p = -0 and p finite and not zero: the pair is the same in every bit.
   It needs a finite product, which holds for every finite term while `tol.infinite_term` is
   finite.
2. Empty lanes. The host leaves out a merge with a lane that holds no term
   (`state_build.cpp:115-125`); the block kernel merges all 256. `dd_add(x, (+0, +0))` returns x
   in every bit when no part of x is -0, and no part of a lane is ever -0 (the host's own
   argument, `state_build.cpp:68-72`; it holds for the device form by point 1).
3. Signed zeros. An infinite term enters as `a * 0.`, which is -0 for a negative coefficient;
   added to a lane it changes no bit, and `fabs` makes it +0 for the maximum.
4. Order of the two arguments of `dd_add` in the tree. The sum and its exact error are the same
   for both orders when no operand is -0, so the shuffle form (thread l adds what thread l + off
   holds) gives the host's bits.

Contraction: the fold has no product that a compiler could fuse into a sum except through
`two_prod`, whose product is used twice. M0 measured that the fold comes out equal even with
nvcc's default contraction (`m0/bits.json`, summary: "fold 0 of 3,040 rows" in the build that
must fail; PLAN:518). So **no array comparison of M2 can see a missing `--fmad=false`**. The
flags check of T12 (SPEC:1443-1446) is the only guard, and the spec is right to have it.

Inputs outside the contract. Explicit zeros and duplicate entries are not well-formed
(`state_build.cpp:33-34`), and the host checks that only in a build with assertions
(`state_build.cpp:261`). On such input host and device still agree as long as the kernel calls
the functions of `numerics.hpp` and does not rewrite a comparison (`a > 0`, `!(x <= limit)`):
see finding 11.

## Every array the state hash does not cover

Read from `G/src/hash.cpp:140-180` and `:64-100`:

- `row_frontier.pending` and `col_frontier.pending`, the two mask arrays. Only the lists are
  hashed (`hash.cpp:94-100`). In a consistent state the masks follow from the lists.
- `lane_scratch` and `slot_visits` (`hash.cpp:139`).
- `value` and `twin` of a dead slot (`hash.cpp:77`), and `index`, `value` and `twin` of every
  slot that lies behind `used` of its line or that no line owns (`hash.cpp:73-80` walks
  `start[line]` to `start[line] + used[line]` only). Right after a build there is no such slot.
- The three reserved arrays `row_left`, `row_err`, `row_flags` of T6: not hashed in M2 by
  AM-53 (e) (PLAN:608).
- Nothing of the device image that is not a state array: element C of `csc_start` and
  `csc_size`, the temporaries.

So right after a build the state hash covers every element of all 21 device-built arrays. But
**no stored hash is taken right after the build**. The first phase hash is taken after the start
step, and only when the start step is feasible (`G/src/presolve.cpp:462-468, 483`); the other
stored hash is the hash of the reduced model (`presolve.cpp:587`). See finding 6.

---

## Findings

### 1. (blocking) Two outputs are one element longer on the device than in the state, and the interface has one length

The spec. `csc_start` and `csc_size` have C + 1 elements on the device and C of them land
(SPEC:266-267, SPEC:1166-1167). `shared_array_t` has one field `bytes` for both sides (SPEC:511-515).
`attach` gives a device block of that size on the pinned path and "a.host itself" on the managed
path (SPEC:536-538); `host_access(read)` copies device to host (SPEC:539-542). "On the managed path
the host array itself is the block the kernels write" (SPEC:294-296); "the kernels write them in
place, nothing is downloaded" (SPEC:570-571).

The code. The kernels need element C: the count array is cleared and scanned over `ncols + 1`
elements (`G/device/src/state_build.cu:456-461`), the lock walk reads `csc_start[col + 1]`
(`:339`), the blocks are allocated with `ncols + 1` (`:791-792`). The state array must have C
elements exactly: the hash adds the length of every array (`G/src/hash.cpp:50-56`) and walks
`store.start.size()` lines (`:73`).

What goes wrong. With `bytes` = 8 C the scan writes 8 bytes behind the device block (pinned) or
behind the state's managed array (managed). With `bytes` = 8 (C + 1) the copy to the host writes
8 bytes behind the host array (4 for `csc_size`). A managed array sized C + 1 gives another hash.
None of the listed tests sees the overrun: allocations are padded, so it is silent on most sizes.

Wording the spec should have, in sections 2.2 and 3.3: "`csc_start` and `csc_size` are built in
device-only blocks of C + 1 elements (`allocate_device`); they are not shared arrays. On the
pinned path the first C elements are copied from these blocks into the host arrays. On the
managed path the first C elements are copied device to device into the managed arrays of C
elements before the stream is synchronised. No kernel writes an element of a shared array behind
its host length. `shared_array_t::bytes` is the length of the host array; a test builds the unit
models on both paths with a guard word behind every host array and behind every device block
and finds the guard unchanged." The layout table and `state_build_bytes` count the two blocks as
scratch.

### 2. (serious) The sum of slots: the prototype the spec points to sums in 32 bits, the atomic the spec names does not exist for int64, and no listed test forces a sum above 2^32

The spec. `inf_slot` is an "int64 sum of slots" (SPEC:1122); the default form makes "one integer
`atomicAdd` per side on a counter of the block, and one on the slot sum ... (the form of
`fold_block_atomic_kernel`, `m0_kernels.cu:622-680`)" (SPEC:1125-1128); the term function is
"taken from `fold_term` ... with the slot in the place of the rank" (SPEC:1111-1112).

The evidence.
- That kernel keeps `__shared__ unsigned rank[2]` and adds 32-bit values to it
  (`m0_kernels.cu:628, 650` on `origin/m0/device-kernels`), and its accumulator has
  `uint32_t rank[2]`, "modulo 2^32" by its own comment (`m0_ops.hpp:186-194`). M0 compared
  `hi`, `lo`, the largest term, the count capped at 2 and the rank of the single infinite entry
  (`m0/device_kernels.json`, summary). It never compared an exact count above 2, a sum of slots
  or `updates` on an instance.
- nvcc 12.9.86 has no `atomicAdd` for `long long`; it has one for `unsigned long long`
  (`m0/bits.json`, table T3: "long long - - - yes yes yes yes yes -").
- The listed cases are 0, 1, 2, 65,535, 65,536 and 65,537 infinite terms in one row (SPEC:1156).
  The ranks 0 to 65,536 sum to 2,147,516,416, which is below 2^32. A kernel that sums ranks in
  `uint32_t` and adds `count * row_start` in 64 bits passes every listed case and is wrong for a
  row with about 92,700 infinite terms or more, or with fewer of them at high ranks (1,432 at
  rank 3,000,000). I did not check whether the 240 or the 40 hold such a row.

Wording the spec should have: "The sum of slots is kept in 64 bits in every accumulator: in the
term function, in what a lane group shuffles, and in the counter of the block. The block counter
is `unsigned long long` and is added to with `atomicAdd(unsigned long long*, ...)`; the signed
64-bit form does not compile. The sum is written to the int64 array unchanged (the same bits
as the host's signed sum, which stays far below 2^63 for every model that fits a machine). The
accumulator of the M0 prototype (`fold_acc_t`, 32-bit rank) is not taken over. Unit cases: one
row with 100,000 infinite terms on each side; one row with 65,537 infinite terms that starts
at a slot above 2^17; both must have a sum above 2^32."

### 3. (serious) The array clause of the gate runs with host arrays that nobody poisoned

The spec. `resize_for_overwrite` fills new elements with 0xff "in a build with assertions"
(SPEC:437-439). The gate's comparison tool poisons the device outputs (SPEC:1565-1566) and is the
release build (`$DEPS/build/m2/device/gprs_state_compare`, SPEC:1574-1585).

What goes wrong. On the pinned path the host array is new memory, which the system hands out as
zeros. If the landing copies too few bytes of an array (a wrong element size or length in the
layout table), the tail of the host array stays zero. Zero is the right value of most elements of
`inf_count`, `inf_slot`, `row_singletons` and often of `lo`, so the comparison can pass. The
poison of the device block does not help: the fault is in what was not copied.

Wording the spec should have: "The comparison tool and the unit test fill every host array of
the device-built groups with 0xff before the landing, in every build (a memory resource of the
test that fills each block it hands out), on both paths. The array clause of the gate is run
with this tool."

### 4. (serious) `state_build_test --big` covers eight arrays and no infinite term, and it is the only test with slots above 2^31

The spec keeps `--big` as "one model above 2^31 nonzeros ... run once for the gate" (SPEC:1863-1864)
and says nothing else about it. Today it compares the eight old arrays against the host loop,
with bounds [0, 1], coefficients of size 1 to 5 and no infinite term
(`G/device/test/state_build_test.cpp:370-441, 68-75`). The largest instance of the sets has
256,963,402 nonzeros (SPEC:1200), so no instance has a slot above 2^31. A fold that computes
`row_start + k` in 32 bits, or a sum of slots that is right only below 2^32, passes every clause
of the gate.

Wording the spec should have: "`--big` builds all 21 arrays. Its model has columns with an
infinite bound, so that rows behind slot 2^32 have one, two and many infinite terms on each
side. The 13 new arrays are compared with [say which: `state_t` if the node has the host memory,
about 56 bytes per nonzero for model and state at 32 entries per row; otherwise a host loop for
the singleton counts and `fold_row_activity` row by row]. The run counts only if the build
returned true and every array was equal; 'the device has not the memory' (return code 1) is a
failed gate item, so the fold's temporaries are allocated after the temporaries of the transpose
are freed." I did not read the node's memory size, and I did not check that the complete build
still fits the GPU at that size.

### 5. (serious) Four models of the unit test are not well-formed and have no reference for the 13 new arrays

The spec: the unit test "compares every device-built array with the array of
`state_t(model, tol)`" for "each of its small models" (SPEC:964-968), in the release and the
assertion build (SPEC:1860-1862). Four of the 24 models are not well-formed on purpose (rows in
random order, rows in decreasing order, duplicate entries twice;
`state_build_test.cpp:490-500`), and for them the test uses the host loop of
`reference.hpp:25-64`, not `state_t` (`state_build_test.cpp:8-12, 167-181`). That loop has no
singleton counts and no fold. `state_t` on such a model stops at
`gprs_assert(well_formed(model))` in the assertion build (`state_build.cpp:261`).

Wording the spec should have: "For the models that are not well-formed the eight old arrays are
compared with the host loop as today, in both builds. The 13 new arrays are compared with
`state_t` in the release build only (the constructor does not rely on the order inside a row),
and are not compared in the assertion build; the test prints which arrays it compared for each
model." Or the spec says that these models test the transpose only, and why that is enough.

### 6. (serious) The sentence on what the state hash covers is wrong, and the hash clause cannot stand in for the array clause

The spec: "The state hash covers every state array with the lists ..., so this is a second check
through the whole call" (SPEC:973-974).

What I read: the list above. And the stored hashes are not hashes of the built state. The first
phase hash is after the start step, which rewrites activities (some by a new fold on the host,
`G/src/state_ops.cpp:76-82`), and a call that is infeasible in the start step has no phase hash
at all (`presolve.cpp:467-468, 483`). For such an instance clause 2 tests nothing of the build.

Second point, same root. Clause 1 is "against the base engine" (SPEC:126; AM-40, PLAN:473), but
the tool compares the device state with `state_t(model, tol, memory)` of M2 itself (SPEC:1563-1566),
whose constructor M2 changes (T3, T5, T14). Nothing compares M2's host-built state with the base
engine's at the build.

Wording the spec should have: "The state hash leaves out the two mask arrays `pending`,
`lane_scratch`, `slot_visits` and the slots no line uses. The first stored hash of a call is
taken after the start step, and none is taken when the start step is infeasible; clause 2 does
not replace clause 1 for any instance. The tool flag `--phase-hashes` also writes
`"build_hash"`, the state hash right after the state exists and before the start step. The
patched base build writes it too. `m2_hashes.py` requires the same `build_hash` from the base
build, from the M2 host build and from the device build on both paths in all three runs; this
is what ties clause 1 to the base engine."

### 7. (minor) The array clause is run once per path

The identity rule names "any run and any co-running load" (PLAN:124), and the gate asks three
runs for the hashes. A race in the block kernel (thread 0 reads the counters before the barrier
that follows the last atomic) gives a wrong count now and then; one run of the array comparison
can miss it. The three hash runs see it only through the start step.

Wording: "`m2_arrays.py` runs every instance three times per path with four processes at a
time, and a block-kernel unit case (many heavy rows with infinite terms) is repeated 100 times."

### 8. (minor) No case with other tolerances than the default

`tol.infinite_term` is an option that the campaign tool sets (`G/tools/gprs_numeric.cpp:217`)
and a host test sets to 50 (`G/tests/test_state_random.cpp:719`). The gate runs default options
only. A kernel that uses 1e20 or a default `tolerances_t` passes every clause and builds another
state than the host for any other value. Also: SPEC:259 passes the limit "as a value", while
`is_infinite_term` takes the struct (`numerics.hpp:120-123`).

Wording: "The kernel gets `tolerances_t` by value and calls `is_infinite_term`; it does not
rewrite the comparison. The unit test builds its models with `tol.infinite_term` = 50, 1e20 and
1e300 on the device and compares all 21 arrays. The identity is stated for a finite limit that
no sum of a row can overflow; above it a lane can become a NaN, whose bits are outside the
identity (AM-45, PLAN:526), and the comparison reports it."

### 9. (minor) The fold cases lack the one bound for which the column type matters

The type of a column is no input of any device kernel (SPEC:253-257 uploads no type), so
"integer and binary columns in every model" (SPEC:1149) changes no device-built array. The type
matters in one way: the fold must use the bounds as given, not the bounds the start step rounds
(`presolve.cpp:152-155`). A model whose integer columns have the bounds [0, 1] cannot show a fold
on rounded bounds.

Wording, added to SPEC:1151-1153: "integer columns with fractional bounds ([0.5, 2.5];
[1.2, 1.9999999]), bounds of -0.0, and one whole presolve through the device-built state on
these models with the phase hashes compared."

### 10. (minor) What M0 measured is worded too widely

SPEC:1074-1076 says "this fold on a device differs from the engine's activities on 0 of 38,731,171
rows". That comparison was of `hi`, `lo`, the largest term, the count capped at 2 and the rank of
one infinite entry, on 50 instances (`m0/device_kernels.json`, summary). The exact count with
int32 was compared on generated rows only (`m0/bits.json`: 3,040 rows). `inf_slot` as a sum and
`updates` have never been compared on a device. The sentence should say so; M2 is the first
comparison of 6 of the 12 activity arrays on real instances. Also SPEC:1080: "The other ten
arrays" should be eight (12 less the four of `hi` and `lo`).

### 11. (minor) The contract for input that is not well-formed is not stated, and the check comes after the device build

With the device forced, `source->build` runs before the state constructor (SPEC:812-813), so in
an assertion build the kernels run on a model before `gprs_assert(well_formed(model))` has seen
it; a column index out of range is then a write outside an array on the device.

Wording: "`presolve` asserts `well_formed(model)` before it calls the source. The device build
has the contract of the host constructor. On input outside it (explicit zeros, duplicate entries,
NaN bounds) nothing is promised; the kernels still call the functions of `numerics.hpp`
unchanged, so that host and device stay equal there as far as the unit test shows it."

### 12. (minor) `compare_states`: length first, a tie to the member list, and a test that says nothing

- SPEC:1286-1288 says "by its bytes (`memcmp`)" and not that the lengths are compared first, as
  `reference.hpp:112-115` does. Say it.
- "the test walks all arrays, so an array the function forgets fails the test" (SPEC:1291-1292):
  the test has the same hand-written list as the function. Wording: "`state_compare.cpp` and
  `hash.cpp` each hold `static_assert(sizeof(state_t) == ...)` with a comment that a new member
  needs a line in the comparison".
- "`compare_states` equal implies `state_hash` equal" (SPEC:1293) holds for any two builds of one
  model and tests nothing. The useful test is the other way: for every hashed array, one changed
  element changes the hash and is reported by `compare_states`; for `pending`, it is reported
  by `compare_states` alone.
- `lane_scratch` is sized inside the block the third constructor leaves out when the device
  delivers the activities (`state_build.cpp:332-337`). It is not compared (SPEC:1289). Say that
  the third constructor sizes it and that `compare_states` checks its length
  (`state_storage.cpp:789-790` checks it in assertion builds only).

### 13. (minor) Zero-length arrays

`allocate` returns "nullptr when the memory cannot be had" (SPEC:328), `allocate_device` and
`attach` the same (SPEC:527, 536-538). Four unit models have no row, no column or no entry
(`state_build_test.cpp:454-457`); the existing code never asks for zero bytes
(`state_build.cu:106`). If a zero-length array counts as a failed allocation, a forced device
build of such a model falls back to the host and fails the test `built_by` (SPEC:1644-1646).
Wording: "An array of length 0 allocates nothing and is no failure on either path."

### 14. (minor) The flags check should also refuse options that change arithmetic

SPEC:1443-1445 fails a source that lacks the two contraction options. It should also fail on
`--use_fast_math`, `-ffast-math`, `-Ofast` and `-funsafe-math-optimizations`
(`m0/bits.json`: the host self-test fails with `-ffast-math`). And the function of T12 gives
CUDA sources no `-mfma` for their host side (SPEC:1440-1441); the bits are the same without it
(`G/CMakeLists.txt:38-39`), but an out-of-line copy of a function of `numerics.hpp` from that
object can replace the engine's at link time, which is the effect M0 measured for contraction
(PLAN:521). Add `-Xcompiler=-mfma` on x86-64 so that every object holds the same code.

---

## What I did not check

- Nothing was compiled or run. The table of atomics and every measured figure are quoted from
  `m0/bits.json` and `m0/device_kernels.json`.
- That CUB's radix sort is stable and that the exclusive scan accumulates in int64 with both
  CCCL versions: from the comment in `state_build.hpp:29-30` and from memory, not from the CCCL
  sources.
- Whether the 240 or the 40 hold a row whose ranks or slots of infinite terms sum above 2^32,
  and which instances are infeasible in the start step.
- The memory of the node and of the GPU against a complete build above 2^31 nonzeros.
- The stored counts of bit-equal builds (SPEC:1007) and everything under
  `G/results/stage1/device/` beyond the file names.
- `G/src/state_storage.cpp` outside lines 766 to 800, `G/src/state_ops.cpp` behind line 120,
  the host unit tests, the tools, `G/device/bench/state_build_bench.cpp`.
- PLAN lines other than 67, 78, 124, 132, 145 to 148, 299 to 302, 317, 473, 474, 512 to 527,
  565, 566, 608 to 610, 857, 858; `final.json` other than lines 5 to 18, 214 and 227 to 229;
  `M0_REPORT.md`, `DESIGN.md`, `ASSUMPTIONS.md`, `HISTORY.md`, `REPAIR_DESIGN.md`; the three
  scope files beside the spec.
- The parts of the spec outside my lens (time protocol, memory resource, switch, overhead
  columns) were read and not attacked.
