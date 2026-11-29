# M2 of the GPU plan (the device state build): what the code has today and what M2 has to change

Written by the reader of the code on 2026-11-29, from the sources of the worktree
`/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve` at head
`d2e49ffc32f122524f31b686784a6cc5fdf2e3b1` (branch `feat/gpu-presolve`). Nothing was edited, built
or run on a node. On the Mac I ran only `git` read commands, `grep`/`sed`/`awk`, the two table
scripts of the device bench on the stored result files, and small Python readers of stored JSON.

Path shorthands used below:

- `G/` is `/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/`.
- `P/` is `/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/design_summaries/gpu_mip_presolve/`.
- `PLAN` is `P/stage1_gpu_design/PLAN.md`; "AM-n" is an amendment in that file.
- `DEPS` is `/home/scratch.acoerduek_sw/gpu_presolve_deps` on the node (hard-coded in the scripts).

A statement about a file carries the file and the line. A sentence that starts with "My reading"
or "A possible place" is my proposal, not something the plan or the code says.

What M2 is, in the plan's words (`P/stage1_gpu_design/final.json`, field `milestones`, entry M2):

- Content: "Device context and the memory resource with the pinned and the managed path; the
  existing device build plus the singleton counts of rows and the fold kernels in lane order (fold
  on the input bounds; the start step stays on the host as today); state_t takes arrays that are
  moved in (no zero fill, huge pages on request); a size switch; the overhead columns for upload,
  download, device seconds and landing."
- Gate: "Every state array bit-equal on the 240, the 40 and the hand-made models. Every stored
  hash equal with the device build forced, three runs, both memory paths. The warm crossover is
  measured by size class. With the default switch no instance is slower than the host by more
  than the larger of 5% and 2 ms (smallest of three alternating runs), and the state build is
  faster in the sum from its threshold up."
- The same file, field `per_part`, first entry: in M2 the device build "has a threshold of its
  own (1.3e6 nonzeros until the warm crossover is measured)", and the start step "stays on the
  host after the device fold".

The amendments that change this are listed at the end of section 3 (3.10).


## 1. The host state today

### 1.1 The arrays of `state_t`

`state_t` is declared in `G/include/gprs/state.hpp:251-523`. Every array is a `std::vector` with
the default allocator. "lines" below means rows for the row store and columns for the column
store; "slots" is the number of entry positions of a store, which is the number of nonzeros
right after the build.

The two matrix stores (`line_store_t`, `state.hpp:62-75`; members `csr` at `state.hpp:263` and
`csc` at `state.hpp:264`):

| array | element | length | meaning |
|---|---|---|---|
| `start` | int64 | lines | first slot of the line |
| `used` | int32 | lines | slots of the line that hold an entry or a tombstone |
| `capacity` | int32 | lines | slots the line owns |
| `size` | int32 | lines | live entries of the line |
| `index` | int32 | slots | column of the entry (row store) or row (column store); -1 is a tombstone (`dead_index`, `state.hpp:50`) |
| `value` | double | slots | coefficient |
| `twin` | int64 | slots | slot of the same entry in the other store |

Note that `csr.start` has one element per row, not rows + 1 (`G/src/state_build.cpp:264` drops
the last element of `model.row_start`).

Row arrays (each of length rows):

| array | element | where | meaning |
|---|---|---|---|
| `row_lower`, `row_upper` | double | `state.hpp:266-267` | sides of the row |
| `row_alive` | uint8 | `state.hpp:268` | 1 while the row is in the problem |
| `row_free_size` | int32 | `state.hpp:270` | live entries of the row in live columns |
| `row_version` | uint32 | `state.hpp:276` | counts changes of an entry or a side |
| `row_singletons` | int32 | `state.hpp:279` | live columns whose one live entry lies in this row |
| `min_act`, `max_act` | `activity_t` | `state.hpp:280-281` | minimum and maximum activity, six arrays each |

`activity_t` (`state.hpp:86-95`) holds, per row and per side: `hi` and `lo` (double; the
compensated sum of the finite terms is `hi + lo`), `inf_count` (int32; number of infinite
terms), `inf_slot` (int64; the sum of the row-store slots of the infinite terms, so it is the
slot of the one infinite entry when the count is 1), `max_term` (double; the largest
|coefficient * bound| among the finite terms) and `updates` (uint32; the number of finite terms
added or removed since the last sum from scratch, the terms of that sum included).

Column arrays (each of length columns):

| array | element | where | meaning |
|---|---|---|---|
| `col_lower`, `col_upper`, `cost` | double | `state.hpp:283-285` | bounds and objective |
| `col_type` | `col_type_t` (uint8) | `state.hpp:286` | continuous or integer |
| `col_status` | `col_status_t` (uint8) | `state.hpp:287` | live, fixed or removed |
| `down_locks`, `up_locks` | int32 | `state.hpp:290-291` | rows that stop the column from moving down or up |
| `implied_lower`, `implied_upper` | double | `state.hpp:295-296` | recorded implied bounds, -inf / +inf without a record |
| `implied_lower_row`, `implied_upper_row` | int32 | `state.hpp:297-298` | source row of the record, -1 without one |
| `implied_lower_version`, `implied_upper_version` | uint32 | `state.hpp:299-300` | version of the source row at the record |

Other members: the sizes `nrows`, `ncols` and the tolerances `tol` (`state.hpp:259-261`); the
compensated objective offset `objective_offset` (a pair of doubles, `state.hpp:303`); the
counters `live_rows`, `live_cols`, `live_nnz`, `fixed_nnz` (`state.hpp:305-308`) and
`bound_changes`, `side_changes`, `coefficient_changes` (`state.hpp:312-314`); `slot_visits`
(`state.hpp:318`, a cost counter for tests); the two work-list sets `row_frontier` and
`col_frontier` (`state.hpp:320-321`); and `lane_scratch` (`state.hpp:324`), 512 pairs of
doubles that the fold of a long row uses as its lanes.

A work-list set (`frontier_set_t`, `state.hpp:112-154`) holds `pending` (one uint16 per row or
column, one bit per list) and `list` (one `std::vector<int32_t>` per list). There are 11 row
lists and 5 column lists (`state.hpp:159-187`).

There is no array of the "row account" of the numerical repair (`row_left`, `row_err`,
`row_flags`) in `state_t` at this head.

### 1.2 How the constructor fills them

The only constructor is `state_t(const model_t&, const tolerances_t&)` (`state.hpp:257`,
`G/src/state_build.cpp:246-341`). Its passes, in order:

1. Copies of the model arrays: `row_lower`, `row_upper`, `col_lower`, `col_upper`, `cost` are
   copy-constructed (`state_build.cpp:250-254`); the offset becomes the pair (model offset, 0)
   (`:255`); the live counters are the model sizes (`:256-259`).
2. Row store: `csr.start` from `model.row_start` without its last element (`:264`), `csr.size`
   as differences (`:265-268`), `csr.used` and `csr.capacity` as copies of `csr.size`
   (`:269-270`), `csr.index` and `csr.value` as copies of the model's column indices and values
   (`:271-272`), `csr.twin` sized to the nonzeros (`:273`; `resize` writes zeros first).
3. Column counts: `csc.size` set to 0 and counted in one pass over the nonzeros (`:275-278`);
   `csc.start` by a running sum (`:279-284`); `csc.used` and `csc.capacity` as copies
   (`:285-286`); `csc.index`, `csc.value`, `csc.twin` sized to the nonzeros (`:287-289`, zeros
   first).
4. Transpose, twins and locks in one pass over the rows in index order (`:291-310`): each entry
   goes to the next free slot of its column, so the entries of a column are in increasing row
   order; both twin arrays are written; the locks are counted without a branch from two flags
   per row ("lower side finite", "upper side finite") and the sign of the coefficient
   (`:295-296`, `:306-308`).
5. Row and column flags: `row_alive` all 1, `row_free_size` a copy of `csr.size`, `row_version`
   all 0 (`:312-314`); `col_type` cast element by element from the model (`:320-323`);
   `col_status` all live; the six implied-bound arrays at their "no record" values
   (`:324-330`).
6. The singleton counts of rows (`:315-318`): `row_singletons` starts at 0; for every column
   with exactly one entry, the count of the row of that entry is increased by one. Column status
   is not looked at (every column is live here); a column with lower == upper counts until the
   start step fixes it (the test `state_build_singleton_counts`,
   `G/tests/test_state_build.cpp:480-510`, says so).
7. Activities (`:332-337`): the twelve activity arrays are sized (zeros first,
   `state_build.cpp:47-55`), `lane_scratch` is sized to 512, and every row is summed from
   scratch on the bounds of the model as given (`store_row_activity`, `:228-242`).
8. Work lists (`:339-340`): every row is put on the lists of `row_event::construction`, which
   are six lists (row rules, propagation, tightening, doubleton, parallel rows, simple probing;
   `state.hpp:198-227`), and every column on the lists of `col_event::locks`, which are four
   (dual fixing, singleton columns, dual columns, parallel columns; `state.hpp:232-236`). Each
   list is the indices 0, 1, 2, ... in order (`frontier_set_t::init`, `state.hpp:117-128`).

### 1.3 The activity sum ("fold"), lanes, compensation

The order of an activity sum is defined once, in `G/include/gprs/numerics.hpp:154-170`, "the
same in every engine": the n live entries of a row, in storage order, are dealt to
`activity_lanes(n)` lanes, entry k to lane k mod lanes; each lane adds its terms in order; the
lanes are merged by a fixed tree, `for (off = lanes / 2; off > 0; off /= 2) lane[l] += lane[l +
off]` for l < off. `activity_lanes(n)` is 1 for n up to 2, then the smallest power of two with
2 * lanes >= n up to n = 64 (2 lanes for 3 to 4 entries, 4 for 5 to 8, ..., 32 for 33 to 64),
and 256 for every row above 64 entries (`numerics.hpp:159-170`).

This is where "lanes" appear in the host code: the definition (`numerics.hpp:154-170`), the
scratch member (`state.hpp:323-324`), and the two fold functions in `state_build.cpp`.

- Rows of at most 64 entries without a tombstone ("light" rows, `state_build.cpp:211-214`) are
  folded by `fold_light_row` (`:132-173`), lane after lane, each lane holding at most two
  entries.
- Every other row is folded by `fold_heavy_row` (`:176-209`): a walk in storage order that
  skips tombstones, over the lanes in `lane_scratch`. At the build no row has a tombstone, so
  this path is taken by exactly the rows above 64 entries, always with 256 lanes.
- The merge tree is `merge_lanes` (`:115-125`). Lanes that hold no term are not merged
  (`:117-118`).

One term (`add_term`, `state_build.cpp:75-97`):

- The term is "infinite" when `!(|a * bound| <= tol.infinite_term)` (`numerics.hpp:120-123`;
  the default limit is 1e20, `numerics.hpp:28`). An infinite term adds 1 to `inf_count` and
  its slot to `inf_slot`, and enters the lane as `a * 0` (`state_build.cpp:83-86`). The comment
  at `:68-74` explains why that leaves the lane unchanged bit for bit.
- The first term of a lane is `hi = 0 + fl(a * b)`, `lo = 0 + error` (`:87-90`); every later
  term goes through `dd_add_product` (`:92`).
- `max_term` is the maximum of `|a * finite bound|` (`:94-95`); `terms` counts the finite terms
  (`:96`) and is stored as `updates` (`store_side`, `:216-224`).
- The bound a side takes is chosen by the sign of the coefficient (`numerics.hpp:126-134`,
  used at `state_build.cpp:111-112`).

Which sums are compensated: the two activity sums of every row. A product is split into its
rounded value and its exact error by one fused multiply-add (`two_prod`, `numerics.hpp:57-62`),
a sum into its rounded value and its exact error (`two_sum`, `numerics.hpp:48-54`), and both
errors are collected in `lo` (`dd_add_product`, `numerics.hpp:83-90`; the merge `dd_add`,
`numerics.hpp:103-108`). The counts (`inf_count`, `updates`), the slot sum and the maximum are
plain integer sums and a maximum. The objective offset is a compensated pair too, but at the
build it is just (model offset, 0). Every translation unit that includes `numerics.hpp` has to
be compiled with contraction off; the only fused multiply-add is the explicit one
(`numerics.hpp:14-15`).

`fold_row_activity` (`state.hpp:479`, `state_build.cpp:343-350`) is "the only place where an
activity is summed" (`state.hpp:477-478`); `recompute_row_activity` stores its result
(`state_build.cpp:352`). The other operations change an activity by removing the old term and
adding the new one (`G/src/state_ops.cpp:26-55`).

### 1.4 The start step is not part of the build

The start step is `start_step` in `G/src/presolve.cpp:137-170`, called through
`engine_t::run_start_step` (`presolve.cpp:462-479`) as the first thing of `engine_t::run`
(`presolve.cpp:483`), after the constructor has returned (`presolve.cpp:582-585`). It closes
sides that cross within the tolerance (`:140-146`), rounds the bounds of integer columns
(`:152-155`), writes changed bounds through `set_col_lower` / `set_col_upper` (`:163-166`),
which update the stored activities term by term (`state_ops.cpp:199-219`), and fixes columns
with equal bounds (`:167`). So the activities that the stored hashes hold after the start step
are the build's fold on the input bounds plus these updates. That is why the plan keeps the
start step on the host in M2.

### 1.5 Allocation

- Every array is a `std::vector<T>` with the default allocator (`state.hpp:62-70`, `86-93`,
  `266-324`). No `reserve` is called in the constructor.
- `resize(n)` and `assign(n, v)` write every element before the build writes it again. Zero
  filled and then overwritten in full: `csr.twin`, `csc.index`, `csc.value`, `csc.twin`
  (28 bytes per nonzero; `state_build.cpp:273`, `287-289`), `csc.start` (`:279`), the twelve
  activity arrays (80 bytes per row; `:332-333`), and the ten work lists (4 bytes per row for
  each of six lists, 4 bytes per column for each of four; `state.hpp:123`). Copied from the
  model: 12 bytes per nonzero (`:271-272`) and the row and column arrays.
- One temporary of 8 bytes per column is made (`fill`, `state_build.cpp:293`).
- The arrays do not keep their size later. `move_entry` moves a full column to the end of the
  column store and grows `csc.index`, `csc.value`, `csc.twin` by `resize`
  (`state_ops.cpp:171-197`, the three `resize` calls at `:179-181`). `rebuild` shortens both
  stores (`G/src/state_storage.cpp:231-236`, `:304`, `:339`) and, when the columns are out of
  order, builds a new column store and moves it in (`state_storage.cpp:307-309`, `:341`).
  Whatever memory the build hands to `state_t` therefore has to live with reallocation.

### 1.6 What the hashes cover

- `state_hash` (`G/src/hash.cpp:140-180`) chains, in this order: the sizes, the tolerances, both
  stores, `row_lower`, `row_upper`, `row_alive`, `row_free_size`, `row_version`,
  `row_singletons`, both activities, `col_lower`, `col_upper`, `cost`, `col_type`,
  `col_status`, both lock arrays, the six implied-bound arrays, the offset pair, the four live
  counters, the three change counters, and both work-list sets.
- A vector is hashed as its length and then its elements; a double as its 64 bits
  (`hash.cpp:18-31`, `:49-56`). A store is hashed as `start`, `used`, `capacity`, `size`, the
  number of slots, and per line every used slot's `index`, plus `value` and `twin` when the
  slot is live (`hash.cpp:66-82`). An activity is its six arrays (`hash.cpp:84-92`). A
  work-list set is the number of lists and every list in its order (`hash.cpp:94-100`);
  `pending` is not hashed by itself.
- Not hashed: `slot_visits` and `lane_scratch` (`hash.cpp:137-139`).
- The hash of a result, `result_t::hash`, is `model_hash` of the reduced model
  (`presolve.cpp:587`, `hash.cpp:119-135`), not a hash of the state.
- A hash of the state is recorded only with `options_t::phase_hashes`
  (`G/include/gprs/presolve.hpp:311-312`): `record_phase` (`presolve.cpp:379-386`) combines
  `state_hash` with the hash of the record stack. Its first entry is taken after the start step
  (`presolve.cpp:468`). No hash is taken between the constructor and the start step.
- At this head `phase_hashes` is reachable from a tool only through `gprs_numeric`
  (`G/tools/gprs_numeric.cpp:259`). `gprs_presolve` does not print phase hashes; its report has
  the one field `"hash"` (`G/tools/gprs_presolve.cpp:114`). The step-hash harness that AM-47
  gives to M1 of the plan (`PLAN:546`) is not in the tree.

### 1.7 Host tests of the state

`G/tests/test_state_build.cpp` has twelve tests of the constructor (names at lines 160, 212,
241, 290, 332, 358, 460, 480, 512, 531, 547, 575), `G/tests/test_state_fold.cpp` two tests of
the summation order (`:148`, `:201`). They compare state arrays with `std::vector` literals,
for example `st.csc.twin == std::vector<int64_t>({...})` (`test_state_build.cpp:198`). A rough
search finds 49 lines of that kind over `G/tests`; some of them compare work lists, which would
stay `std::vector`. This matters for 3.5: the comparisons compile only while
the arrays are `std::vector` with the default allocator.


## 2. The device build that exists

Files: `G/device/CMakeLists.txt` (87 lines), `G/device/include/gprs/device/state_build.hpp`
(178), `G/device/src/state_build.cu` (962), `G/device/test/state_build_test.cpp` (509),
`G/device/bench/` (`state_build_bench.cpp` 816 lines, `reference.hpp` 147, four runner scripts,
two table scripts). There is no README or note under `G/device`. The stored results are in one
directory, `G/results/stage1/device/state_build_m1/` (186 files). The code is not called by the
engine (`P/DESIGN.md:154-157`, amendment A9; `P/DESIGN.md:187-189`).

### 2.1 Interface and ownership

- One class, `gprs::device::state_builder_t` (`state_build.hpp:132-174`). Its constructor
  creates a CUDA stream, a cuSPARSE handle and ten events, and reads the GPU's name and library
  versions (`state_build.cu:670-699`). It cannot be copied. All of this is private to the
  builder; there is no object that another device step could share.
- `build(const model_t&, const build_options_t&, state_arrays_t& out, build_timing_t&)`
  (`state_build.hpp:151-154`, `state_build.cu:765-871`). Input: the host model in pageable
  `std::vector`s. Output: eight `std::vector`s owned by the caller (`state_arrays_t`,
  `state_build.hpp:64-73`). It returns false when the device has not enough memory; then
  nothing stays allocated and "the caller builds on the host" (`state_build.hpp:148-150`).
- `reserve_staging` / `release_staging` allocate and free pinned host memory for the two pinned
  transfers (`state_build.hpp:139-146`, `state_build.cu:725-763`).
- `spmv_ones` times `cusparseSpMV` for x = (1, ..., 1) (`state_build.hpp:156-164`,
  `state_build.cu:873-958`). It is a timing probe: "Plain double sums in the order of the
  library: not the compensated sums of the engine and no replacement for them".
- Options (`build_options_t`, `state_build.hpp:75-88`): the transpose variant (default
  `radix_sort`), the transfer variant (default `pageable`), 64-bit positions, a poison fill for
  checks, a measurement mode for the download, and a fault made on purpose.

### 2.2 What it computes, array by array

It computes eight of the arrays of section 1.1, in the types and layout of `state_t`
(`state_build.hpp:61-73`): `csc.start`, `csc.size`, `csc.index`, `csc.value`, `csc.twin`,
`csr.twin`, `down_locks`, `up_locks`. Uploaded for that: `row_start`, `col_index`, `value`,
`row_lower`, `row_upper` (`for_each_input`, `state_build.cu:517-525`).

| state arrays | device build today |
|---|---|
| `csc.start`, `csc.size`, `csc.index`, `csc.value`, `csc.twin`, `csr.twin` | yes |
| `down_locks`, `up_locks` | yes |
| `csr.start`, `csr.size`, `csr.used`, `csr.capacity`, `csr.index`, `csr.value` | no (copies of the model, host) |
| `csc.used`, `csc.capacity` | no (copies of `csc.size`, host) |
| `row_lower`, `row_upper`, `col_lower`, `col_upper`, `cost`, `col_type` | no (copies of the model) |
| `row_alive`, `row_free_size`, `row_version`, `col_status`, the six implied-bound arrays | no (constants and one copy) |
| `row_singletons` | no; M2 asks for it |
| `min_act`, `max_act` (twelve arrays) | no; M2 asks for it |
| `row_frontier`, `col_frontier` | no; M2's content does not name them |
| the scalars | no |

On the device the model's `row_start` has rows + 1 elements and `csc_start`, `csc_size` have
columns + 1 (`state_build.cu:149-170`, `:786-792`); columns elements are downloaded
(`:530-532`). The column bounds are not on the device at all.

### 2.3 Memory

- Device memory: plain `cudaMalloc` for every array, through a small tracker
  (`device_memory_t`, `state_build.cu:98-130`). Each build allocates its 13 arrays
  (`:786-798`) and its temporaries, frees the temporaries at the end of the device interval
  (`:841`) and everything after the download (`:858`). No pool, no RMM (the CMake file says
  "no cuOpt, no rmm", `G/device/CMakeLists.txt:6`), no managed memory (`cudaMallocManaged`
  appears nowhere in `G/device`).
- Host memory for transfers: `cudaHostAlloc` with default flags, either one buffer for all
  arrays of a direction or two chunks (`state_build.cu:733-748`). Without staging, the transfer
  reads and writes the pageable memory of the vectors (`:549-550`, `:610-617`).
- A failed `cudaMalloc`, and `CUSPARSE_STATUS_ALLOC_FAILED`, throw and are caught by `build`,
  which frees and returns false (`:60-71`, `:108-109`, `:844-850`). Every other CUDA or
  cuSPARSE error prints a line and calls `abort()` (`:32-58`). That includes a failed
  `cudaHostAlloc` (`:739`, `:745`). `spmv_ones` has no catch for the out-of-memory exception.

### 2.4 How results come back

Into the eight `std::vector`s of `out`, in one of four ways (`download`,
`state_build.cu:596-642`):

- `pageable`: the vectors are resized (zero fill, timed as `download_resize_seconds`,
  `:611-613`), then `cudaMemcpyAsync` writes into their memory (`:614-617`).
- `pinned`: all arrays are copied to the pinned buffer, and each vector is filled from it with
  `assign` as soon as its copy has finished (`:618-636`).
- `pinned_chunked`: two pinned chunks; the host appends one chunk to the vector while the
  device transfers the next (`:572-594`, `:637-641`).
- `untouched_destination` (measurement only): the download goes into `malloc`ed memory that
  was never touched, and the vectors are filled after the last timed interval (`:603-609`,
  `:862-869`).

In every case the result ends in a default-allocated `std::vector`, so it could be moved into
the members of `state_t` as they are today (the eight types match `state.hpp:62-70` and
`:290-291`), but every byte is written twice or copied once more on the host.

### 2.5 Kernels, reductions, atomics

All in `state_build.cu`. Blocks of 256 threads (`:73`).

| kernel or library call | lines | what it does | atomics |
|---|---|---|---|
| `entry_rows_kernel` | 213-226 | row index of every entry; a thread owns 32 consecutive slots and walks the row starts | none |
| `positions_kernel` | 228-233 | 0, 1, 2, ... | none |
| `column_counts_kernel` | 247-251 | entries per column | one integer `atomicAdd` per entry |
| `cub::DeviceScan::ExclusiveScan` | 458-461 | column starts | library scan of integers |
| `cub::DeviceRadixSort::SortPairs` | 474-477 | sorts the entry positions by column (stable) | library |
| `scatter_positions_kernel` + `cub::DeviceSegmentedSort::SortKeys` | 253-261, 485-497 | the `scatter_sort` variant: a cursor per column hands out slots, then each column is sorted | integer `atomicAdd` on the cursor; the slot an entry gets depends on timing until the sort |
| `cusparseCsr2cscEx2` + `narrow_start_kernel`, `twins_from_positions_kernel`, `column_lines_kernel` | 402-452, 241-245, 285-298, 300-309 | the `cusparse` variant: the library transposes with the entry positions as its values | library |
| `gather_kernel` | 264-282 | `csc.index`, `csc.value`, `csc.twin`, `csr.twin` from the permutation | none |
| `finite_sides_kernel` | 312-319 | two bits per row: lower side finite, upper side finite | none |
| `locks_kernel` | 323-355 | a thread owns 32 slots of the column store, sums its locks locally and adds them to the column when it leaves the column and at its end | integer `atomicAdd`, also when the local sum is 0 (`:340-341`, `:353-354`) |
| `fault_kernel` | 358-388 | makes a wrong result on purpose (tests) | none |
| `ones_kernel`, `cusparseSpMV` | 235-239, 942-943 | the SpMV probe | library |

There is no floating-point sum and no floating-point atomic in the build. There is no
reduction written by hand; the scan and the sorts are CUB's.

### 2.6 How determinism is kept

- The entries of a column must be in increasing row order, as on the host. `radix_sort`
  (default) gets that from a stable sort of the entry positions by column; `scatter_sort` from
  a sort inside each column after the timing-dependent scatter; `cusparse` only "as far as the
  library keeps doing what it does today" (`state_build.hpp:20-35`).
- The integer atomics of the counts and the locks give sums that do not depend on order
  (comment at `state_build.cu:321-322`).
- The check is a bit comparison of all eight arrays with the host in the tests and after every
  run of the bench (`G/device/bench/reference.hpp:101-144`).

### 2.7 Compile flags

- The library `gprs_device` is compiled with `--fmad=false -Xcompiler=-ffp-contract=off`
  (`G/device/CMakeLists.txt:67`).
- The bench and the test are compiled with `-Wall -Wextra -Werror -ffp-contract=off`, and
  `-mfma` on x86-64 (`CMakeLists.txt:71-83`).
- These options are written by hand per target, because the host library is an imported target
  that carries only its include directory and the assertion define (`CMakeLists.txt:57-63`,
  comment at `:70`). The host project sets `-ffp-contract=off` and `-mfma` as public options of
  its own target (`G/CMakeLists.txt:37-43`), but they do not reach the device project.
- Release build with `-O2` for C++ (`CMakeLists.txt:27-31`); `CMAKE_CUDA_ARCHITECTURES` is
  `native` (`:19-21`); C++17 and CUDA 17 (`:33-38`); CCCL from the CUDA toolkit unless
  `CCCL_DIR` is given (`:51-54`).

### 2.8 Tests

`state_build_test` (`G/device/test/state_build_test.cpp`), registered with CTest as one test
without arguments (`G/device/CMakeLists.txt:85-86`):

- Default mode (`:453-507`): 24 small models made in the file (empty shapes, one entry, one
  dense row, one dense column, diagonal, long runs of empty lines, three dense rows or columns
  of 20,000, random sparse; then rows in random order, rows in decreasing column order and
  duplicate entries, which are not well-formed and are compared with the host loop of
  `reference.hpp:25-64` instead of `state_t`). Each model goes through every transpose, both
  position widths, every transfer and the untouched download, with poisoned outputs and pinned
  chunks of 64 bytes (`:216-250`), and all eight arrays are compared bit for bit. Then the two
  faults must be reported, in the arrays they touch and no other (`:253-293`, `:502-504`).
- `--memory` (`:325-368`): builds while another allocation holds the device memory; `build`
  must return false exactly when the peak does not fit. Not run by CTest.
- `--big <nonzeros>` (`:370-441`): one generated model above 2^31 nonzeros through
  `radix_sort`. Not run by CTest.
- Limits of what is tested: every model has continuous columns only, with bounds [0, 1] and
  zero cost (`set_columns`, `:68-75`; `big_test` uses it too). The rows have the four kinds of
  sides (`add_row`, `:78-90`) and values of both signs and extreme magnitudes (`:54-66`).
  Nothing tests activities, singleton counts, integer columns, infinite bounds or terms above
  the infinite-term limit, because the build computes none of that.

### 2.9 What the bench measures

`state_build_bench <model.csr> <out.json>` (`G/device/bench/state_build_bench.cpp:8-39`):

- Host: the constructor of `state_t`, the fold of all rows on the finished state, and the loop
  of the derived arrays alone, each the minimum of several runs (`:469-499`).
- Device: per transpose and transfer one untimed run (poisoned, device memory sampled) and
  several timed runs; per run the consecutive intervals alloc, upload, device, download (with
  its resize part) and free, each ended by `cudaDeviceSynchronize` (`state_build.hpp:90-110`,
  `state_build.cu:85-96`); every run is compared with the host (`:514-569`).
- Once per process: CUDA context seconds, `cusparseCreate` seconds, seconds and bytes of the
  pinned allocations (`:648-657`).
- `--cold` and `--cold-host`: the first build of a fresh process and the second one, and the
  host loop as the first work of a process (`:251-348`).
- `cusparseSpMV` against a plain host loop (`:571-599`).
- System facts in the JSON: GPU, library versions, load average, allowed and busy CPUs, the
  transparent-huge-page setting, `GLIBC_TUNABLES` (`:626-641`).

The four runner scripts (`run_state_build_m1.sh`, `run_state_build_m1_extras.sh`,
`run_state_build_cold.sh`, `run_state_build_review.sh`) run one process at a time on fixed
instance lists from `DEPS/csr_dumps_dev` and `DEPS/csr_dumps`. None of them takes the node lock
of `G/tools/with_node_lock.sh`.

### 2.10 What the stored results say

Directory: `G/results/stage1/device/state_build_m1/`. File name patterns, with counts: 15
`<instance>.json`, 15 `.hugetlb.json`, 15 `.review.json`, 15 `.review.hugetlb.json`, 15
`.review.quiet.json`, 24 each of `.review.cold.jsonl`, `.review.hugetlb.cold.jsonl`,
`.review.quiet.cold.jsonl`, and the checks (`.reverse_rows`, `.wide`, `.untouched`,
`.untouched.hugetlb`, three fault files). There is no summary table file; I made the tables by
running `G/device/bench/state_build_table.py` and `state_build_cold_table.py` on the directory.
The machine in the files is one NVIDIA H200 (150 GB), CUDA runtime 12.9, 28 allowed CPUs, a
shared node (load averages of 17 to 42 in the files I opened).

Bit equality: in the 111 JSON files without a fault (114 in all), 3,856 of 3,856 compared runs are equal;
in the cold files 1,680 of 1,680 device builds are equal; the three fault files report the
difference, as they must.

Warm build (a process that has built before), `radix_sort`, pageable transfer, run
`.review.quiet`, best of the timed runs, seconds:

| instance | nonzeros | host constructor without the fold | host derived arrays alone | upload | device kernels | download | of it: sizing the vectors | alloc + free | device total |
|---|---|---|---|---|---|---|---|---|---|
| istanbul-no-cutoff | 71,477 | 0.0021 | 0.0008 | 0.0001 | 0.0003 | 0.0005 | 0.0001 | 0.0004 | 0.0012 |
| piperout-d27 | 224,457 | 0.0048 | 0.0029 | 0.0002 | 0.0006 | 0.0011 | 0.0004 | 0.0008 | 0.0026 |
| neos-4306827-ravan | 639,474 | 0.0306 | 0.0092 | 0.0010 | 0.0009 | 0.0088 | 0.0067 | 0.0019 | 0.0126 |
| bab6 | 1,283,181 | 0.0416 | 0.0321 | 0.0012 | 0.0010 | 0.0121 | 0.0092 | 0.0016 | 0.0159 |
| neos-5116085-kenana | 3,032,792 | 0.1355 | 0.0582 | 0.0054 | 0.0012 | 0.0295 | 0.0228 | 0.0024 | 0.0385 |
| neos-5052403-cygnet | 4,898,304 | 0.2075 | 0.1754 | 0.0061 | 0.0013 | 0.0527 | 0.0440 | 0.0023 | 0.0625 |
| usafa | 16,485,102 | 0.5348 | 0.3373 | 0.0236 | 0.0028 | 0.1941 | 0.1655 | 0.0030 | 0.2235 |
| neos-4332810-sesia | 47,513,027 | 3.3962 | 1.2155 | 0.1040 | 0.0110 | 0.7527 | 0.6537 | 0.0041 | 0.8717 |
| dlr2 | 78,091,589 | 4.1366 | 1.9500 | 0.1133 | 0.0156 | 1.3019 | 1.1224 | 0.0049 | 1.4357 |
| hawaiiv10-130 | 183,263,061 | 6.4529 | 5.2675 | 0.2364 | 0.0238 | 2.2628 | 1.9584 | 0.0069 | 2.5300 |
| neos-4535459-waipa | 256,963,402 | 8.4145 | 6.8423 | 0.3165 | 0.0477 | 3.0954 | 2.6824 | 0.0481 | 3.5077 |

What the table says:

- The kernels are small: 0.3 ms at 7e4 nonzeros, about 1 ms at 3e6, 48 ms at 2.6e8.
- The device total is carried by the host: sizing the result vectors (the zero fill and the
  first touch of the pages) is 74% to 78% of the total from 1.6e7 nonzeros up, and the download
  as a whole 86% to 91%.
- The three transposes are equal within a few percent end to end; `cusparse` has slightly less
  kernel time (0.040 s against 0.048 s on waipa) and pays about 3.6 ms for its handle on a first
  call (`once.cusparse_create_seconds` in the files).
- The host fold, which the table leaves out, is 0.0003 s (istanbul), 0.015 s (kenana), 0.087 s
  (usafa) and 1.37 s (waipa) of a constructor of 0.0024, 0.151, 0.622 and 9.79 s (fields
  `host.fold_all_rows_seconds` and `host.state_build_seconds` of the `.review.quiet.json`
  files).
- A fresh process pays 0.62 to 0.77 s for the CUDA context (`once.cuda_context_seconds`).

Huge pages on the host (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, run `.review.hugetlb`,
`radix_sort`, pageable): usafa download 0.091 s (sizing 0.062), total 0.119 s, host constructor
without the fold 0.325 s; waipa download 1.35 s (sizing 0.95), total 1.71 s, host 5.87 s. So
huge pages halve the device total and take about 30% to 40% off the host.

Download into untouched memory without huge pages does not help (run `.review.untouched`):
waipa download 3.77 s with zero sizing time, total 4.15 s; the page faults move into the copy.
With huge pages (`.review.untouched.hugetlb`): waipa download 1.73 s, total 2.10 s.

Pinned staging as built (run `.review`): the transfer through one pinned buffer costs more
than the pageable one (waipa total 4.08 s against 3.51 s), and the pinned allocation itself
costs 0.14 s for 466 MB (usafa) and 2.15 s for waipa. The two pinned chunks of 16 MB cost 11 ms
to allocate and give totals equal to pageable (waipa 3.50 s; with huge pages 1.74 s).

First build of a fresh process (run `.review.quiet`, medians, `radix_sort`, pageable; the
ratio is the host loop of the derived arrays as the first work of a process over the device's
first call): the device loses up to 852,384 nonzeros (ratios 0.31, 0.63, 0.70, 0.82) and wins
from 1,283,181 nonzeros (2.00), with ratios of 1.21 to 2.70 up to 7.6e6 nonzeros and 1.29 to 3.95
from 1.6e7. This is the comparison of the derived arrays only, not of the whole constructor.

Not in the stored results: any fold, any singleton count, any managed memory, any build inside
a presolve call, and nothing on the 240 as a set (the instance lists are six instances below
1e7 nonzeros, nine above, and nine more for the cold runs).


## 3. The gap list: what M2 asks for and the code does not have

### 3.1 A device context object

Today: the stream, the cuSPARSE handle, the events, the memory tracker and the staging buffers
live in a private struct of the builder (`session_t`, `state_build.cu:132-147`,
`state_builder_t::impl_t`, `:646-648`). `presolve` takes no context
(`G/include/gprs/presolve.hpp:643`).

Needed: an object that is created once per process or per caller, holds the stream, the
library handles and the memory resource, and is handed to the state build now and to the later
device steps. A possible place is a new header and source in `G/device` with `session_t` moved
out of `state_build.cu`. It touches the constructor and destructor of `state_builder_t`
(`state_build.cu:670-714`), every kernel launch (they all take `s.stream`), the bench and the
test (both construct a `state_builder_t`), and the way the engine is called (3.7). The plan
wants context creation reported apart from the build (`PLAN:148`); the bench already does that
(`device_info_t::context_seconds`, `state_build.hpp:128`). AM-44 (d) (`PLAN:519`) says the
arithmetic self-test of M1 "runs ... at device context creation and fails hard"; the self-test
is not in the tree at this head, so the context needs a place where M1 can hook it in.

### 3.2 A memory resource interface with a pinned and a managed path

Today: `cudaMalloc` per array and `cudaHostAlloc` staging, both inside `state_build.cu`
(2.3). The host library has no allocator of its own at all.

Needed, from AM-47 (`PLAN:546-547`: "M2 builds the memory resource interface with a host
backend and the huge-page option") and from the plan's section on memory paths (`PLAN:135`):

- A host backend that hands out memory without writing it, with huge pages on request. It
  belongs to the host library, because "The host arrays of every path come from the presolve's
  memory resource" (`PLAN:135`) and the host library must stay free of CUDA
  (`G/CMakeLists.txt:6`). A new file under `G/src` is compiled into cuOpt as well, because
  cuOpt takes `G/src/*.cpp` by pattern (`cpp/src/presolve/CMakeLists.txt:8`).
- A pinned path for x86 (device memory for the device arrays, pinned host memory for what the
  host reads).
- A managed path: "the same arrays in one managed slab with preferred location GPU and
  accessed-by host", tested on x86 by forcing it (`PLAN:135`; AM-31, `PLAN:390-394`: no Grace
  Hopper node in the gate).
- The two device paths belong to `G/device`.

The huge-page measurement so far was made from outside, with the environment variable
`GLIBC_TUNABLES` (`G/device/bench/run_state_build_review.sh:55-62`); the node's
transparent-huge-page setting in the stored files is `always [madvise] never`, that is,
"madvise". Nothing in the code asks for huge pages.

The designed switch names in the register are `memory_path` and `huge_pages`
(`P/ASSUMPTIONS.md:354`, entry AS-308, "no switch yet: needs one").

### 3.3 The singleton counts of rows on the device

Today: host only, `state_build.cpp:315-318`. The device has what it needs after the transpose:
`csc_size`, `csc_start` and `csc_index`.

Needed: `row_singletons` (int32 per row) with the host's bits. Two forms give the same integers:
a map over the columns that adds 1 to the row of a column's single entry (an integer atomic),
or a count per row of its entries whose column has size 1 (no atomic; it can ride in the same
row pass as the fold). The owner's rules "Use reductions instead of atomics if needed" and
"every kernel variant benchmarked" apply to the choice. It goes into `state_build.cu` after
`count_locks` (`:828`), adds one device array, one output to `for_each_output` (`:527-539`),
one array to `state_arrays_t` and to the comparison of `reference.hpp`.

### 3.4 The fold kernels in lane order

Today: nothing in `G/device` at this head. A prototype exists on the branch
`origin/m0/device-kernels` (commit `d8ff363de`), file `gpu_presolve/device/bench/m0_kernels.cu`
(3,097 lines); I read only its kernel names and lines 296-330 and 596-682. Its fold outputs
`hi`, `lo`, `max_term`, a uint16 count and an int32 rank per side (lines 306-310 there), and
its summary says it was bit-equal to the engine on 38,731,171 rows per pass
(`P/stage1_gpu_design/m0/device_kernels.json`, field `summary`).

Needed for M2: both activities of every row on the bounds of the input model, bit-equal to
section 1.3, in the arrays that today's `state_t` holds. That means, per side: `hi`, `lo`,
`inf_count` as an exact int32, `inf_slot` as the int64 sum of row-store slots, `max_term`, and
`updates` as the uint32 number of finite terms. The prototype's count (capped, uint16) and rank
are not these arrays. AM-16 says "The count type follows the activities switch: exact int32
counts in the position incremental" (`PLAN:301`), and today's engine is the incremental
position.

The details that decide the bits (all from `state_build.cpp:75-173` and
`numerics.hpp:120-170`): the lane count by row length; entry k to lane k mod lanes; the first
term of a lane as `0 + product` and `0 + error`; an infinite term as `a * 0`; the test
`!(|a * b| <= limit)`; the bound chosen by `a > 0`; the fixed merge tree; one explicit fused
multiply-add per term and no other contraction.

More inputs go up: `col_lower`, `col_upper` (16 bytes per column) and the infinite-term limit.
More outputs come down: 80 bytes per row for the activities and 4 for the singleton counts.

Long rows: the prototype's one block of 256 threads per row costs 1.3 to 2.5 ns per entry,
9.48 ms for the row of 3,732,481 entries of neos-4332810-sesia (`PLAN:566`). AM-49 moves long
rows to chunks of 8,192 behind the switch `long_row_order`, which belongs to M3 and changes the
stored words of 81 of 2,589 long rows of the 240 (`PLAN:565-566`). See open point 1.

Where: `state_build.cu` (new kernels, new arrays in `arrays_t`, `for_each_input`,
`for_each_output`), the shared arithmetic (`numerics.hpp` must compile under nvcc for device
functions; today `state_build.cu` gets `gprs/state.hpp` through its own header and the only
engine symbol inside a kernel is `inf`, `:318`), `state_arrays_t`, `reference.hpp`, the test and
the bench.

### 3.5 `state_t` takes arrays that are moved in, without a zero fill

Today: one constructor that derives everything from the model (`state_build.cpp:246-341`); all
arrays `std::vector` with the default allocator (1.5).

Needed: a way to build a `state_t` from arrays that already exist, and a way to create those
arrays without writing them first.

- Moving in is simple for the eight arrays the device returns today: they are
  `std::vector`s of the same element types (`state_build.hpp:64-73` against `state.hpp:62-70`,
  `:290-291`). A possible place is a second constructor, or a split of the constructor into
  "derive the arrays" and "take the arrays", in `state.hpp` and `state_build.cpp`.
- "No zero fill" is not possible with `std::vector<T>` and the default allocator: sizing a
  vector writes it. It needs either another container, or `std::vector` with an allocator that
  leaves elements unwritten and takes its memory from the memory resource. Either one changes
  the type of the members. What that touches, as far as I checked: the hasher's
  `add(const std::vector<T>&)` (`hash.cpp:49-56`); the copy-construction from the model's
  vectors (`state_build.cpp:250-254`, `:271-272`); the temporary store of `rebuild`
  (`state_storage.cpp:43-52`, `:308-309`, `:341`); `reference_t` of the device bench
  (`reference.hpp:66-99`); and the test lines that compare a state array with a
  `std::vector` literal (about 49 by a rough search, 1.7). I found no engine function in `G/src` or `G/include` that takes
  a state array as a `const std::vector<T>&` parameter (grep over those two directories; the
  hits are the work lists in `hash.cpp:97` and postsolve functions that take points).
- The arrays must stay growable and replaceable (1.5: `state_ops.cpp:179-181`,
  `state_storage.cpp:304-341`).
- The arrays that are copies of the model (12 bytes per nonzero and the row and column arrays)
  cannot be moved in from the model, because `presolve` takes the model by const reference and
  compares the reduced model with it at the end (`presolve.cpp:574`, `:564`).
- The work lists (ten index lists and two `pending` arrays) are part of the state and of its
  hash, and nothing in M2's content says who fills them. On the host they cost a zero fill and
  a fill of 4 bytes per row for six lists and per column for four (`state.hpp:117-128`).

### 3.6 Huge pages on request

Today: nothing in the code (3.2). Needed: an option of the host backend of the memory
resource. A possible form is an anonymous mapping with the huge-page advice for arrays above a
size, since the node is in "madvise" mode. It touches only the host backend and the option
that turns it on; the measurement needs the bench to report whether the pages were granted.

### 3.7 The size switch, and how the engine reaches the device build

Today: `options_t` (`presolve.hpp:170` onward) has no executor, device or size option;
`build_options_t` has none either (`state_build.hpp:75-88`). No threshold is fixed in code
(`P/ASSUMPTIONS.md`, entry AS-304).

Needed: a switch with one default that sends a model to the device build from a number of
input nonzeros up and to the host below, and a way to force either side for the gate ("with the
device build forced"). The designed names in the register are `executor` (auto, host, device)
and `device_min_nnz` (`P/ASSUMPTIONS.md:348`, `:501`). The plan's hybrid rule requires that
nothing is read from the machine (`PLAN`, section 4, line 107) and that a failed device
allocation falls back to the host with a warning (`PLAN:116`).

The link direction is the hard part. The host library must not depend on CUDA, and the device
library links the host library (`G/device/CMakeLists.txt:65-68`). `presolve` constructs the
state itself (`presolve.cpp:582`). So one of these is needed, and the plan text I read does not
choose:

- an entry point in the device library that builds the arrays, constructs the `state_t` from
  them and then runs the host engine on it; this needs the part of `presolve` after the
  constructor (`presolve.cpp:583-590`) as a function that takes a finished state; or
- a hook in the host library (an abstract state builder or a function pointer carried by the
  options or by a context argument) that the device library fills in.

Either way `presolve.cpp:574-591` and `presolve.hpp:643` change, and the cuOpt adapter
(`cpp/src/presolve/gprs_presolve.cpp`, which includes `gprs/presolve.hpp` at its line 18) has
to keep compiling.

### 3.8 The overhead columns for upload, download, device seconds and landing

Today: the engine reports five parts outside the rules, `seconds_state`, `seconds_start`,
`seconds_storage`, `seconds_finish`, `seconds_hash` (`presolve.hpp:519-528`). `seconds_state`
runs from the start of `presolve` to the end of the constructor, so it includes the
initialisation of the record stack (`presolve.cpp:576-583`). The device bench has its own
intervals (2.9) that nothing carries into an engine report. Section 4.5 lists where the columns
have to be added.

Needed: per run, the seconds of the upload, of the device work, of the download, and of the
landing of the results in host memory (in the bench's terms: the part of the download that is
sizing and first touch, and any copy from staging), next to the state seconds; context creation
apart (`PLAN:148`). AM-61 says that upload, landing and first touch are reported beside the
bound of criterion 5, per size class (`PLAN:691`).

### 3.9 The arrays of the row account

Today: not in `state_t`. AM-53 (`PLAN:604`): per row `row_left` (double, starts at the
feasibility tolerance), `row_err` (double, starts at 0) and `row_flags` (one byte, with the
bit "dirty"), 17 bytes per row. AM-53 (f) (`PLAN:609`): "M2: the state build fills the three
arrays with the start values or with the input arrays, and its gate 'Every state array
bit-equal' covers them once they exist; M2 starts before M3 and reserves them in the layout."
AM-53 (e) (`PLAN:608`): they enter the state hash "in the new position of the switch only".
AM-53 (g) (`PLAN:610`): the account itself is built with M3 of the plan, behind the switch
`row_account`.

So in M2 this is a reservation: room for three row arrays in the layout of the state, in the
device image and in the memory plan, without changing any stored hash. Where: `state.hpp`
(members), `state_build.cpp` (the fill), `state_storage.cpp:769-790` (the size checks of
`consistency_error`), and `hash.cpp:140-180` only behind the switch. Whether the dirty byte is
state already in the base engine is open (Q4 of AM-68, `PLAN:799`): it has to be settled
"before the repair's M2 is merged and before M2 of this plan fixes the layout".

### 3.10 The amendments that change M2, as I found them

- AM-40 (`PLAN:470-474`): in every gate "today's engine" is the base engine, the head of the
  project branch after the stateless milestones of the numerical repair; a time gate has both
  sides on one machine in alternating passes; no stored second of an earlier node is a base.
- AM-44 (`PLAN:512-521`): `--fmad=false` and `-ffp-contract=off` on every C++ and CUDA source
  that includes an engine header; "The build files hold the list of the device sources"; the
  self-test runs at device context creation.
- AM-45 (`PLAN:523-527`): no stored double may be a NaN; step equality fails on a NaN in a
  compared array; no `fmax` / `fmin` on two zeros whose signs can differ.
- AM-47 (`PLAN:543-547`): M2 builds the memory resource interface with a host backend and the
  huge-page option.
- AM-53 (`PLAN:600-613`): the row account (3.9).
- AM-61 (`PLAN:688-692`): upload, landing and first touch are reported beside criterion 5; M6
  times the device state build on the measurement node again.
- AM-67, item 4 (`PLAN:746`): M2 runs beside the repair's milestones and M1; "M2 is built on
  the head of its start and is rebased on the base engine before its gate; its gate is
  evaluated against the base engine". Standing conditions (`PLAN:756`): the node scratch is 93%
  full; "The lock helper for timed runs is not fair; it is repaired before two works share a
  node again."
- AM-68 (`PLAN:760-805`): open points for the owner (memory fallback or hard error and the
  smallest GPU memory, D7 at `:785`; the form of delivery, `:780`) and Q4 (`:799`).
- AM-70 (b) and (c) (`PLAN:857-858`): a hot function that gets a second caller keeps its
  inlining; in every timed comparison the sides are ordered so that each side follows each
  other side equally often, the reported ratio is the ratio of the sums, and the range per pass
  stands beside it. AM-70 (e) (`PLAN:860`): "M2 starts now".
- Also touching M2 without naming it in the heading: AM-16 (`PLAN:299-302`, the count type),
  AM-17 (`PLAN:304-307`, the calling thread rounds to nearest and does not flush to zero),
  AM-31 (`PLAN:390-394`, managed memory is tested by forcing it on x86), AM-35
  (`PLAN:421-423`, every gate adds one pushed commit, the register entries with their
  switches and the history entry), AM-36 (`PLAN:427`, cuSPARSE's transpose stays a benchmarked
  variant and its product cannot give the lane fold), AM-49 (`PLAN:562-566`, long rows).

I searched `PLAN` for the word "M2" (18 hits, lines 154 to 860) and read each hit; hits that
mean M2 of the numerical repair (for example `PLAN:533`, `:589`, `:744`, `:799`) are not about
this milestone.


## 4. Integration points

### 4.1 Where the driver would call the device build

`presolve` (`G/src/presolve.cpp:574-591`): it initialises the record stack (`:578`), constructs
the state (`:582`), stores `seconds_state` (`:583`), runs the engine (`:584-585`), hashes the
reduced model (`:586-588`). The device build replaces part of line 582. The start step
(`:483`) stays as it is. The fold at the build must be on the input bounds, before the start
step (1.4).

### 4.2 Build system

- Host: `G/CMakeLists.txt`. A CMake project in C++ only (`:13`), sources by pattern
  (`:27-28`), one static library `gprs_host` with the public options `-ffp-contract=off` and
  `-mfma` (`:34-46`), the tests, and the tools `gprs_presolve`, `gprs_fuzz`, `gprs_quality`,
  `gprs_ident`, `gprs_numeric` (`:48-76`). A new host source or test needs no CMake edit. On
  the Mac the same sources build without CMake through `G/build_host_local.sh`.
- Device: `G/device/CMakeLists.txt`, a separate project in C++ and CUDA (`:23`) that imports
  the host library from a path, by default
  `DEPS/build/gprs_host[_assert]/libgprs_host.a` (`:40-49`, `:57-63`), and builds one library
  from one source (`:65`), the bench and the test. A new device source has to be added to
  line 65 by hand, with the options of line 67.
- For the gate "every stored hash equal with the device build forced" a tool that runs the
  whole presolve with the device build is needed. `gprs_presolve` is a target of the host
  project and links only the host library (`G/CMakeLists.txt:52-54`). A possible place is a
  second target in the device project built from `G/tools/gprs_presolve.cpp`.
- cuOpt compiles the engine sources into its own library by pattern
  (`cpp/CMakeLists.txt:598-602`, `cpp/src/presolve/CMakeLists.txt:8-12`) and sets
  `-ffp-contract=off` per source (`cpp/CMakeLists.txt:635-641`). Nothing of `G/device` is
  compiled there. The plan puts the device inside cuOpt's build at M6 (AM-44 (e), `PLAN:520`),
  so M2 only has to keep the host sources compiling in cuOpt.

### 4.3 How the device tests run on a node

`G/cuopt_runs/build_against_engine.sh <tag>`, started detached inside the dev container from
the worktree root (`:14-16`): it builds the cuOpt adapter test and runs its gprs tests
(`:43-46`); then it configures the device project from `DEPS/src/<tag>/gpu_presolve/device`
against `DEPS/build/<tag>/release/libgprs_host.a` (`:47-48`), builds it (`:49`) and runs CTest
(`:50`), which is `state_build_test` in its default mode. Logs go to
`DEPS/results/stage1c/dependents/<tag>/` (`:17-18`, `:24`). It needs the source tree and the
release library that `stage1c_engine_runs.sh` made for the same tag (`:10-12`).

Not covered by that script: the assertion build of the device code (the CMake file allows it,
`G/device/CMakeLists.txt:14-15`, `:42-46`), `state_build_test --memory` and `--big` (only
`run_state_build_review.sh`, steps `memory`, `models`, `big`, lines 52, 64-72), and any run on
real instances.

### 4.4 How an engine version gets onto the node

`G/tools/stage1c_engine_runs.sh <tag> <commit> [<base tag>]`, started detached inside the dev
container from the worktree root (`:14-16`). The version is a commit on the fork: the script
fetches it into the clone `DEPS/src/v4` and checks it out as a git worktree `DEPS/src/<tag>`
(`:166-180`), builds the host project twice, release and assertions, into
`DEPS/build/<tag>/release` and `/assert`, and runs `gprs_tests` in both (`:182-193`). Then it
runs the engine through `tools/run_engine.py` of that source tree (`:201-207`): the assertion
build on the 240 and the testbed (`:224-229`), the release build one process at a time with
three repetitions (`:232-236`), optional runs with rules off (`:239-247`), timing against a
base tag in three passes (`:251-279`, `:300-302`), and the checks (`:283-298`). The dumps are
`DEPS/csr_dumps_bench` (the 240), `DEPS/csr_dumps_dev` and `DEPS/csr_dumps` (`:72-75`).
Results go below `gpu_presolve/results` of the synced tree (`:69-71`). A step that ended well
leaves a marker and is skipped at the next start (`:123-146`).

Three facts for M2:

- The script builds only the host project. A device-built tool would have to be built by
  `build_against_engine.sh` or by a new step, and passed to `run_engine.py` with `--tool`;
  flags for it go through `--tool-arg` (`G/tools/run_engine.py:38`, `:50`, `:92-95`).
- The timing passes run the sides in a fixed order in every pass, base, then new, then off
  (`stage1c_engine_runs.sh:251-265`). AM-70 (c) asks for an order in which each side follows
  each other side equally often.
- The script takes the node lock itself and does not wait: when another run holds a fresh lock
  it exits with code 3 (`:100-116`). `G/tools/with_node_lock.sh <name> <command>` is the helper
  for other timed work: it waits for the same lock directory
  (`DEPS/results/stage1c/engine_runs/lock`), holds it with a heartbeat and runs the command
  (`with_node_lock.sh:5-20`, `:42-72`). "Builds do not need the lock; take it only around runs
  whose seconds are reported" (`:20`).

### 4.5 Where the reports write the overhead columns

- The engine: `result_t::seconds` and the five parts (`presolve.hpp:515`, `:524-528`), set in
  `presolve.cpp:469`, `:373`, `:402`, `:459`, `:541`, `:583`, `:588-589`.
- The tool's JSON report (`G/tools/gprs_presolve.cpp:105-113`): `"seconds"` and
  `"seconds_outside_rules": {"state", "start", "storage", "finish", "hash"}`. Other fields of
  the report: `"instance"`, `"status"`, `"original"`, `"reduced"`, `"hash"`,
  `"objective_offset"`, `"rounds"`, `"rebuilds"`, `"fixed_point"`, `"explicit"`,
  `"parallel_rows"`, `"dual_findings"`, `"sub_rules"`, `"columns"`, `"probing"`, `"options"`,
  `"column_counts"`, `"col_from_rows"`, `"objective_nnz"`, `"start"`, `"rules"` (`:93-238`).
- The runner's summary (`G/tools/run_engine.py:199-235`): per instance the report of the
  fastest repetition; `"seconds_outside_rules"` is copied as a whole (`:214-215`), so a new key
  inside that object reaches the summary without an edit, and a new top-level key has to be
  added to the list at `:217-233`. The summary also keeps `"hash"` and `"same_hash"` over the
  repetitions (`:207-208`).
- `G/analysis/overheads.py` reads the parts by name from the tuple `PARTS = ("state", "start",
  "storage", "finish", "hash")` (`:40`, `:59-70`) and keeps one line per run in
  `G/results/stage1/overheads.csv` (`:41`, `:221-237`). The columns of that file today: `run`,
  `instances`, `total_seconds`, `rules_seconds`, `overhead_seconds`, `state_seconds`,
  `start_seconds`, `storage_seconds`, `finish_seconds`, `hash_seconds`, `reference`,
  `reference_seconds`, `engine_share_of_allowance`, `overhead_share_of_allowance`,
  `instances_above_allowance`, `instances_overhead_above_half` (line 1 of the file;
  `overheads.py:152-159`, `:208-217`). New keys of a line become new columns by themselves
  (`:228-232`). The file has six data lines and is modified and not committed in the working
  tree (two lines added, `bench240 s1c_m0` and `testbed s1c_m0`); a run of the script on the
  Mac rewrites it.
- `G/analysis/stage1c_time.py` has the same `PARTS` tuple (`:33`).
- `G/analysis/stage1_time_gate.py` is not the gate of M2. It compares the engine with the HiGHS
  reference (`:78-81`, keys `presolve_core_seconds` and `seconds`), reads
  `results/stage1/timing/<name>/(ref|engine)_(dev|large|all)_<pass>` (`:52-70`), and applies
  the owner's rule by size: from 1e6 nonzeros the sum of the engine below the sum of the
  reference, below 1e6 the allowance 1.2 t + 0.02 s reported (`:13-28`, `:109-127`). M2's rule
  (no instance slower than the host by more than the larger of 5% and 2 ms, smallest of three
  alternating runs; the state build faster in the sum from the threshold up) has no script.
  `stage1c_time.py`, which compares an engine with a base engine and prints instances above a
  percent limit, is the nearest; I read only its first 60 lines.

### 4.6 The instance sets of the gate

- "The 240": `DEPS/csr_dumps_bench` with `G/testbed/benchmark240.json`
  (`stage1c_engine_runs.sh:72`). "The 40": the testbed, `DEPS/csr_dumps_dev` (below 1e7
  nonzeros) and `DEPS/csr_dumps` (above), `G/testbed/testbed.json`
  (`stage1c_engine_runs.sh:73-75`, `run_engine.py:51-65`).
- "The hand-made models": I did not find one definition in the code. Candidates at this head
  are the text models under `G/tools/numeric/models/` (84 files in `catalogue`, 47 in
  `critics`, 2 in `tests`) and the models made inside the unit tests. Their reader is in
  `gprs_numeric`, which I did not read.
- Stored hashes: the field `"hash"` per instance in the summaries under
  `G/results/bench240/<tag>/release_all` and `G/results/stage1/host/<tag>/release_dev` and
  `release_large`. Tags that exist: for example `s1c_base`, `s1c_s0`, `s1c_m0`, `s1c_m1`,
  `s1c_m2`, `s1c_m2c`. Which tag is the base engine of AM-40 is not decided by the code.


## 5. Host files M2 would change, and the risk of conflicts

### 5.1 What the two repair branches change

Both branches start at `2f83cdca4`, which is an ancestor of the head; the head has no
difference from `2f83cdca4` in `gpu_presolve/src`, `include`, `device`, `tools`, `tests`,
`analysis`, `cuopt_runs` or `CMakeLists.txt` (`git diff --stat 2f83cdca4 HEAD` on those paths
is empty).

`git diff --stat 2f83cdca4 numeric-m1 -- gpu_presolve/src gpu_presolve/include` (tip
`0ae6401af`): `include/gprs/presolve.hpp` (+29), `include/gprs/rules.hpp` (+144),
`src/alias_apply.hpp`, `src/implied.hpp` (+128), `src/presolve.cpp` (+1),
`src/rules_bounds.cpp`, `src/rules_propagation.cpp`, `src/rules_rows.cpp`,
`src/rules_singleton_cols.cpp`; 9 files, 527 insertions, 74 deletions.

The same for `numeric-m3` (tip `d9e8f95c2`): `include/gprs/presolve.hpp` (55 changed lines),
`include/gprs/rules.hpp`, `src/implied.hpp`, `src/presolve.cpp` (3 changed lines),
`src/rules_singleton_cols.cpp`; 5 files, 104 insertions, 32 deletions. The branch
`review-numeric-m3` (`d0059828b`) adds 12 lines in `presolve.hpp` and `implied.hpp` on top.

Outside `src` and `include` both change tools and tests: `tools/option_flags.hpp` (+66 and
+12), `tools/switch_values.hpp`, `tools/gprs_fuzz.cpp`, `tools/gprs_ident.cpp`,
`tools/gprs_numeric.cpp`, `tools/run_campaign.sh`, `tools/numeric/*`, `check/make_mutants.py`,
many tests; `numeric-m1` also `tools/gprs_presolve.cpp` (+8), `tools/run_engine.py` (+1) and
`tools/compare_runs.py`.

Neither branch touches `include/gprs/state.hpp`, `include/gprs/numerics.hpp`,
`src/state_build.cpp`, `src/state_ops.cpp`, `src/state_storage.cpp`, `src/hash.cpp`,
`CMakeLists.txt`, `device/`, `cuopt_runs/`, `tools/stage1c_engine_runs.sh`,
`tools/with_node_lock.sh`, `analysis/` or `cpp/` (the diff stat on those paths is empty for
`numeric-m1`, `numeric-m3` and `review-numeric-m3`). The comment that `numeric-m1` adds to
`options_t` says of its three switches "None adds to the state".

### 5.2 Files of M2 and where they meet the branches

| file | what M2 changes | meets the branches? |
|---|---|---|
| `include/gprs/state.hpp` | array types or a second constructor; the reserved row-account arrays | no |
| `src/state_build.cpp` | the constructor split; taking arrays | no |
| `src/state_storage.cpp`, `src/state_ops.cpp` | only if the container type changes (resizes, the temporary store, size checks) | no |
| `src/hash.cpp` | only if the container type changes; the row account behind its switch | no |
| new host files for the memory resource | new | no |
| `src/presolve.cpp` | `presolve()` at lines 574-591 | same file, other places: `numeric-m1` adds one line in `book` (after line 269), `numeric-m3` changes the name table at line 93 |
| `include/gprs/presolve.hpp` | new options (the size switch, the memory path, huge pages) and new seconds in `result_t` | yes for the options: `numeric-m1` appends three switches right after `offset_low` (line 411) and edits `choices_in_range` (line 418), `numeric-m3` edits the same region and an enum near line 136. In `result_t`, `numeric-m1` adds one member after `columns`; the seconds are at lines 515-531, a different place |
| `tools/gprs_presolve.cpp` | new flags, new seconds in the report (lines 105-113) | same file: `numeric-m1` edits the header comment (lines 21-28) and adds two lines after line 184 |
| `tools/run_engine.py` | only if a new top-level key is added | yes if so: `numeric-m1` appends `"numeric"` to the same list (after line 232) |
| `tools/option_flags.hpp`, `tools/switch_values.hpp` | only if M2's switches are put there | yes if so: both branches extend both files. `switch_values.hpp` is an append-only table for the random option draw (its lines 14-17); a switch that changes no result has no place in that draw unless the campaign is to run with the device forced |
| `analysis/overheads.py`, `analysis/stage1c_time.py` | the `PARTS` tuples | no |
| `CMakeLists.txt` | nothing needed for new sources | no |
| `device/*`, `cuopt_runs/build_against_engine.sh`, `tools/stage1c_engine_runs.sh` | device sources, device tool, runs | no |
| `tests/*` | new tests are new files; existing state tests only if the container type changes | the branches change other test files; `tests/harness.hpp` is changed by `numeric-m1` |

My reading of the risk: the state and device files are free of conflicts. The textual risk is
concentrated in `presolve.hpp` (the end of `options_t` and `choices_in_range`), in the two
option headers of the tools, in the header comment of `gprs_presolve.cpp` and in the key list
of `run_engine.py`. Putting M2's switches somewhere else than the end of `options_t`, parsing
its flags in the tool itself, and reporting its seconds inside `"seconds_outside_rules"` would
avoid all four. AM-67 item 4 expects a rebase on the base engine before the gate in any case.

The documents `P/ASSUMPTIONS.md`, `P/HISTORY.md` and `PLAN` are written by every milestone; I
did not look at how the branches change them.


## 6. Where the existing device code stands against the owner's rules

1. Atomics whose result depends on timing: none in the result. `scatter_positions_kernel`
   (`state_build.cu:253-261`) hands out slots with an integer atomic on a cursor, so the order
   inside a column depends on thread timing until `cub::DeviceSegmentedSort` sorts each column
   (`:485-497`); the final arrays were equal to the host in every stored run. It is the
   `scatter_sort` variant, not the default (`state_build.hpp:31-34`, `:76`). The stored runs
   show no time gain for it over the radix sort (waipa: 0.096 s against 0.048 s of kernel
   time), so it could be dropped under "Use reductions instead of atomics if needed".
2. Integer atomics with order-free results: `column_counts_kernel` (`:247-251`) and
   `locks_kernel` (`:323-355`). `P/DESIGN.md:557-558` allows integer atomics "because their
   result does not depend on order". The rule taken from PR 2372 is "one integer atomic only if
   its local count is nonzero" (`P/DESIGN.md:540-541`); it is worded for the counts of infinite
   terms, which this code does not have, but `locks_kernel` uses the same pattern (a local sum
   per thread, added when the thread leaves the column) and adds also when the local sum is
   zero (`:340-341`, `:353-354`).
3. A sum that is not compensated where the host's is: none in the build, which has no
   floating-point sum. `spmv_ones` (`:873-958`) is a plain sum in the library's order and says
   so (`state_build.hpp:156-159`); it must not become the source of an activity (AM-36,
   `PLAN:427`).
4. Contraction: off for the library (`G/device/CMakeLists.txt:67`) and for the bench and the
   test (`:72`, `:79`). The weak point is that the options are repeated by hand per target
   (2.7): a new target or source that includes an engine header and misses them would contract
   silently under nvcc's default. AM-44 (a) asks for the list of device sources in the build
   files (`PLAN:516`).
5. Counts in separate uint16 arrays: not applicable today (no counts of infinite terms). For
   M2 the rule meets the gate: the host array is `std::vector<int32_t>` (`state.hpp:89`) and
   has to be bit-equal. See open point 2.
6. Tests with MIP variable types: the device tests use continuous columns with bounds [0, 1]
   only (`state_build_test.cpp:68-75`). The existing kernels read neither types nor bounds, so
   nothing is untested today; the fold of M2 reads bounds, so its tests need integer columns,
   infinite and crossing bounds, fixed columns and terms above the infinite-term limit.
7. Every kernel variant benchmarked before it replaces the current one: the three transposes,
   the three transfers and the 64-bit positions all have stored runs (2.10). The constants
   `walk_chunk = 32`, `walk_linear_steps = 8` and `block_dim = 256` (`state_build.cu:73-75`)
   have no option in the bench, so no stored run varies them.
8. Overheads tracked in every run: the bench reports alloc, upload, device, download, sizing,
   free and the one-time costs (2.9). The engine's report has none of them (3.8).
9. Grace Hopper unified memory considered: not in the code; no managed allocation exists
   (2.3).
10. Every assumption in the register with a switch: the transpose and the transfer have
    switches in `build_options_t`; the register entry is AS-304 (`P/ASSUMPTIONS.md:5620`
    onward), which says "no switch yet: needs one (a size switch)".
11. Not a rule of the list above, but it matters for integration: every CUDA error except a
    failed device allocation ends the process with `abort()` (`state_build.cu:32-58`), and a
    builder is single-use at a time (`gprs_assert(mem.blocks.empty())`, `:772`).


## 7. Open points I could not settle from the sources

1. Long rows in M2. The gate wants every state array bit-equal with today's engine, whose fold
   of a row above 64 entries is one pass over 256 lanes (`state_build.cpp:176-209`). AM-49
   says "The device supports chunks only" and puts the chunk order behind the switch
   `long_row_order` in M3 (`PLAN:565`). Options: the device folds long rows in the host's
   one-pass order in M2 (slow per entry, 9.48 ms for the longest row measured); or the long
   rows are folded on the host in M2; or the array gate of M2 for long rows waits for M3's
   switch.
2. The type of the counts of infinite terms. The owner's rule says separate uint16 arrays;
   `state_t` has int32 `inf_count`, an int64 `inf_slot` and a uint32 `updates` per side, and
   the gate wants them bit-equal; AM-16 says exact int32 in the incremental position
   (`PLAN:301`). Options: int32 on the device in M2; or uint16 on the device with a widening
   at landing and a separate exact path for rows above 65,535 infinite terms.
3. How the engine reaches the device build across the link direction (3.7): a device-side
   entry point that runs the host engine on a finished state, or a hook in the host library.
4. The container of the state arrays (3.5): keep `std::vector` and accept the zero fill for
   arrays the device does not build, or change the type (an allocator or a container of the
   memory resource) and adapt the hasher, the temporary store of `rebuild`, the bench
   reference and the test lines of 1.7.
5. Who fills the work lists and the constant arrays when the device builds the state (3.5,
   last item): the host as today, or the device.
6. The dirty byte of the row account (Q4, `PLAN:799`): whether it is a state array of the
   base engine, which decides whether M2 reserves two arrays or three and whether a hash
   changes.
7. What "the hand-made models" of the gate are as a set of files (4.6), and which stored tag
   holds "every stored hash" for the base engine (AM-40 names the engine, not a tag).
8. What "both memory paths" means for today's engine, where the state lives on the host after
   the build: pinned against managed for the device arrays and the transfer only, or also for
   the host arrays that `state_t` keeps (which `move_entry` and `rebuild` reallocate, 1.5).
9. The node lock: the bench scripts of the device build take no lock (2.9), and AM-67 says the
   lock helper is repaired before two works share a node again (`PLAN:756`). Whether M2's
   timed runs wait for that repair is not said.


## 8. What I read and what I did not

Read in full: `G/device/CMakeLists.txt`, `G/device/include/gprs/device/state_build.hpp`,
`G/device/src/state_build.cu`, `G/device/test/state_build_test.cpp`, all eight files of
`G/device/bench/`, `G/include/gprs/state.hpp`, `G/include/gprs/numerics.hpp`,
`G/src/state_build.cpp`, `G/src/state_ops.cpp`, `G/src/state_storage.cpp`, `G/src/hash.cpp`,
`G/src/presolve.cpp`, `G/CMakeLists.txt`, `G/cuopt_runs/build_against_engine.sh`,
`G/tools/stage1c_engine_runs.sh`, `G/tools/with_node_lock.sh`,
`G/analysis/stage1_time_gate.py`, `G/analysis/overheads.py`, `G/tools/gprs_presolve.cpp`,
`G/tools/run_engine.py`, `G/results/stage1/overheads.csv`.

Read in part: `G/include/gprs/presolve.hpp` (the options head, the timing members of
`result_t`, the comments on `presolve`, the hash declarations); `G/analysis/stage1c_time.py`
(first 60 lines); `G/tools/option_flags.hpp` and `switch_values.hpp` (first 60 and 45 lines);
`G/tools/gprs_ident.cpp` (first 40 lines); `G/tests/test_state_build.cpp` and
`test_state_fold.cpp` (test names and a few lines); `G/build_host_local.sh` (first 40 lines);
`cpp/CMakeLists.txt` lines 595-650 and `cpp/src/presolve/CMakeLists.txt` lines 1-30; the
stored device results through the two table scripts and a few fields of about twenty files,
not every file; `PLAN` (lines 1-160 cut at 220 characters per line, lines 88, 89, 110, 116,
119, 132-135 and 148 in full, and the amendments AM-16, AM-17, AM-29, AM-31, AM-35, AM-36,
AM-40, AM-44, AM-45, AM-47, AM-49, AM-53, AM-61, AM-67, AM-70, AM-71 in full, AM-68 cut at
1,400 characters per line); `final.json` (the M2 milestone and the first two entries of
`per_part`); `M0_REPORT.md` (the lines a search for the state build, the fold and the memory
paths found); `m0/device_kernels.json` (the first 3,000 characters of its summary);
`P/DESIGN.md` (amendments A4, A9, A11 to A14 and sections 2.4 and 2.5); `P/ASSUMPTIONS.md`
(the table lines of AS-302, AS-308 and AS-455 and the entry AS-304); the branch
`origin/m0/device-kernels` (kernel names and two passages of `m0_kernels.cu`, the option lines
of its CMake file); the branches `numeric-m1` and `numeric-m3` (the diff stats, the diffs of
`presolve.cpp`, `gprs_presolve.cpp` and `run_engine.py`, the first 90 lines of the
`presolve.hpp` diff of `numeric-m1`, the hunk headers of `numeric-m3`).

Not read: `P/HISTORY.md`; the repair design `REPAIR_DESIGN.md`; the other amendments of
`PLAN` and its sections 9 to 15; the other fields of `final.json`; the other files of
`P/stage1_gpu_design/m0/`; the rule sources (`G/src/rules_*.cpp`, `implied.hpp`,
`alias_*`), `G/src/postsolve.cpp`, `G/src/io.cpp`; `G/check/`, `G/baseline/`, `G/microbench/`
(except the header comment of `state_build_probe.cpp`); the other tools and analysis scripts;
the cuOpt adapter source beyond a search for its includes and seconds; the rule diffs of the
two repair branches.

Not run: no build, no test, no engine, nothing on a node.
