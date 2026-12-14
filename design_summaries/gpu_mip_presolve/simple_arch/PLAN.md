# A simple GPU presolve architecture for LP, MIP, QP, MIQP and SOCP: plan, version 2

Date: 2026-12-14. State: version 2 holds the owner's decisions of 2026-12-14 (section 9) and
what they change (sections 2.1, 4, 6, 7, 8). Nothing is built. The branch for the new core
exists: `gpu-presolve-core`, from upstream main `4ad8fb442`, local, with no commit of its
own. All five choices are decided (section 9; the rule that stands for "adds" is duplicate
columns). Added the same day on the owner's questions: how the rebuild works and what
changes between rebuilds (section 4), one-sided or two-sided rows (section 4.1). The development of the
full presolve is paused at `hybrid/main` `0ec83e611` (hybrid steps 1 to 9).

The owner's request: a simple, maintainable, extendible GPU presolve architecture for MIP,
LP, QP, SOCP and MIQP; a first proof of concept for LP and MIP that represents the use cases
in the most reduced way (one method that adds a variable or a constraint, one that removes
them, one that replaces a variable with another); the implications of changing the problem
dynamically or as a batch at intervals; the auxiliary data to keep; other quirks.

## 1. What the prototype taught us

Figures are from the stored runs; each names its set and machine.

- Speed is there on large models. The nine largest MIPLIB models: 7.4 s hybrid against 61.3 s
  for the CPU engine (2u2g-spr-0420). The 240 benchmark models: 5.6 s against 13.6 s.
- The cost is mostly outside the rule kernels. On the 240 all rule kernels together are 4.8
  times faster on the GPU, the whole call 2.4 times. The rest is the state build, host
  memory work and transfers.
- Small models lose. On the 114 benchmark models below 1e5 nonzeros the hybrid takes about
  five times the CPU engine (2.35 s against 0.44 s in sum, on a loaded node).
- Two engines are the maintenance problem. The prototype has a host engine that applies each
  reduction when it finds it and a device phase that applies findings in bulk. They are about
  25,000 lines with 44,000 lines of tests, and every step needed an equality run on 284 files.
- The order of application changes the result. rd-rplusc-21 kept 10 nonzeros more because the
  device merged two rows before the row rule saw them; lectsched-5-obj ends 5 nonzeros larger
  because a strengthened row no longer merges.
- It is MIP only. The postsolve restores a primal point; there is no dual postsolve (needed
  for LP), no quadratic objective and no cones.
- cuOpt today: PaPILO and PSLP sit behind one interface (apply, undo, crush a solution, a
  dual-postsolve flag, a switch for dual reductions, a call for sub-problems). Both refuse a
  quadratic objective and quadratic constraints, so QP, MIQP and SOCP get no presolve.

## 2. The architecture in three decisions

1. **Rules only detect.** A rule reads a frozen state and writes transactions. It never
   changes the problem.
2. **Every change is one of a small closed set of primitives.** One commit engine owns
   applying them, resolving conflicts, writing the postsolve record, refreshing the auxiliary
   data and deciding what a change does to the quadratic objective and the cones.
3. **One algorithm, two executors.** The algorithm is defined as rounds of "detect on a frozen
   state, then commit". The same source runs as loops on the host and as kernels on the
   device. There is no second, sequential engine.

```
problem_t in ─> problem: A (rows and columns), bounds, sides, cost, types | Q | cones ─> problem_t out
                 │                                              ▲
                 ▼                                              │
        auxiliary data (sizes, activities, locks, keys)         │
                 │                                              │
                 ▼                                              │
        rules: detect on the frozen state ── transactions ──> commit engine ──> postsolve log
                                          ── facts ─────────> fact store (for rules and the solver)
```

What this buys:

- A new rule is a detector plus a list of primitives. It adds no code that changes matrices
  and no postsolve code.
- A new problem class is a feature flag on rows or columns plus one entry per primitive that
  says what the primitive does to the new part, or that it must not touch it. Rules are not
  edited.
- The host run is the reference for the device run by construction, and the path for small
  models and for sub-problems.

### 2.1 Where the core lives (decided 2026-12-14)

The owner's decisions: the problem is cuOpt's `problem_t`, which is on the GPU; the core is
written on cuOpt's device containers behind a thin executor interface; it is a fresh small
core on a branch of its own.

What `problem_t` is (`cpp/src/mip_heuristics/problem/problem.cuh`, read at upstream main
`4ee067ae7`; the one later commit `4ad8fb442` does not touch it):

- It holds on the device what this plan calls the problem: the rows (`offsets`, `variables`,
  `coefficients`), the columns (`reverse_offsets`, `reverse_constraints`,
  `reverse_coefficients`), `variable_bounds` as pairs, `constraint_lower_bounds` and
  `constraint_upper_bounds`, `objective_coefficients`, `objective_offset`, `variable_types`
  and `var_flags` (implied integer).
- Both solve paths build one. LP (`cpp/src/pdlp/solve.cu`): PaPILO or PSLP reduce the user's
  problem through host data, then `problem_t` is built from the reduced problem. MIP
  (`cpp/src/mip_heuristics/solve.cu`): the same order for the reduced problem.
- It has change operations of its own: `insert_variables`, `insert_constraints`,
  `substitute_variables`, `update_variable_bounds`, `remove_given_variables`. They take host
  vectors and rebuild the derived data per call. Its `presolve_data_t` records substitutions
  and fixed variables for a primal postsolve.
- Gaps for later classes: the quadratic objective is three host vectors in it (`Q_offsets`,
  `Q_indices`, `Q_values`), and it has no cone fields. Quadratic and cone problems go through
  `solve_qcqp` from the user's problem. `problem_t` has to grow device fields for both before
  the core can serve those classes. Not needed for the POC.

What follows for the core:

- The call takes a `problem_t` and leaves a reduced `problem_t` plus the postsolve log. No
  host model is built on the way in or out.
- The core works on the arrays through a view. It does not call the host-vector change
  operations per reduction. On exit it leaves the object consistent (sizes, the derived
  tables of the MIP workspace).
- The core is part of libcuopt, in a directory of its own under `cpp/src/presolve/`, since
  `problem_t` is internal. It builds on the node only; the Mac build of the prototype's host
  engine has no counterpart.
- The executor interface is a short list of operations (loop over an index range, transform,
  scan, stable sort by key, compaction, gather and scatter, minimum and maximum reductions).
  The device side is cuOpt's stack (rmm vectors, the handle's stream and thrust policy). The
  host side runs the same functors as loops over host vectors. Floating-point sums are loops
  inside a functor with a fixed order, not library reductions.
- For a small model the host run means copying the arrays of a small `problem_t` to the host
  and back. Whether that or a device run is the default below a size is set by measurement.
- cuOpt's own reductions that change `problem_t` today (BHW, block elimination, indicator
  strengthening, single-lock aggregation, semi-continuous) can move onto the core's
  primitives later. Not in the POC.

## 3. The primitives

| Class | Primitives | Rules that are compositions of them | In the first POC |
|---|---|---|---|
| Value edit (pattern unchanged) | set a bound, a row side, a coefficient, a cost, a column type | bound tightening, coefficient tightening, the implied side of step 9, cuOpt's BHW coefficient reduction | set a bound |
| Removal (pattern shrinks) | remove a row; remove a column with the recipe for its value | singleton, redundant and forcing rows, fixed columns, dual fixing | both |
| Substitution (pattern rewritten) | replace a column by an affine expression taken from an equation; add a multiple of one row to another | doubleton equations, free-column substitution, sparsification, cuOpt's single-lock dual aggregation (x = y) | doubleton case |
| Addition (pattern grows) | add a row; add a column | merged parallel rows and columns, clique merging, cuOpt's indicator strengthening (adds rows), block elimination of binaries (removes columns and rows, adds no-good rows), the semi-continuous reformulation (adds a binary and two rows) | add a row |

Each primitive carries, in one place:

- how it is applied;
- its footprint: the rows and columns it writes, and those it needs unchanged;
- its postsolve record with three functions: restore the primal value, restore the duals,
  and map an original point into the reduced model (cuOpt needs the last for incumbents and
  warm starts);
- a justification tag where the dual side needs one. A bound set by a singleton row is undone
  differently from a bound set by an activity argument;
- the features of rows and columns it may touch (section 6).

## 4. Changing the problem dynamically or as a batch

| | Dynamic: apply each reduction when found | Batch: detect on a frozen state, commit together |
|---|---|---|
| Freshness | every later test sees the change; a chain is followed in one pass | a change is seen one round later; a chain of n links needs up to n rounds without help |
| Parallel detection | needs locks or atomics on the structure; the order of threads decides the result | read-only, so it is parallel and deterministic by construction |
| Storage | rows and columns need spare room or linked lists, kept in step for every change | plain compressed rows and columns that do not change between commits |
| Auxiliary data | updated per change; activities drift numerically | computed again in bulk at a commit, in a fixed order; no drift |
| Conflicts | none: each change is valid when it is made | two findings of one round can contradict each other; they must be resolved |
| Cost of a structural change | proportional to the change | a rebuild proportional to the model, whatever the number of changes |
| Postsolve log | one sequence | layers; the records of one layer are independent, so a layer can be undone in parallel |

**What a layer is.** A layer is the group of postsolve records written by one commit. The
log is the sequence of layers; a layer is stored as one offset into the record array.
Postsolve undoes the layers in reverse order, the last one first. Between layers the order
matters: a column substituted out as x = (b − a·y) / c needs the value of y, so if y was fixed
by a later commit, y must be restored first. Inside a layer no record needs the result of
another, because all were found on the same frozen problem and the commit dropped every
finding that touches a row or column another one writes. The records of one layer can
therefore be undone at the same time on the GPU. A sequential presolve keeps one stack that
is undone record by record; the layer is the batch form of that stack.

The batch is the only definition, with three rates of change:

- **Values**: committed after every rule group. Bound changes of one group merge without a
  conflict (the largest lower and the smallest upper bound win), because every feasibility
  argument made on the same state stays true together.
- **Removals**: an alive flag per row and column, committed with the values. The storage is
  compacted at the next rebuild.
- **Rewrites and additions**: applied at a rebuild, which filters dead entries, appends the
  new ones, sorts and merges duplicates within a row, and builds the column view again.

**The rebuild runs only past a threshold (the owner's decision of 2026-12-14).** What that
needs:

- An accepted rewrite or addition waits in a pending list. Until the rebuild the model that
  rules see is the old one, which is still a valid model: nothing of the change is applied
  early, neither the matrix part nor the bounds and cost that move with it.
- A pending change keeps its footprint claimed. A later finding that needs a claimed row or
  column is dropped and found again after the rebuild. Bounds can still tighten on claimed
  columns, and rows that a pending change would only rewrite can still be removed.
- The rebuild applies all pending changes at once and writes their postsolve records as one
  layer. Commits of values and removals in between write their own layers.
- The rebuild is triggered when the nonzeros claimed by pending changes plus the dead
  nonzeros pass a share of the live matrix, when a round commits nothing while changes are
  pending, and at the end of the call. The share is a parameter; its first value comes from
  the POC's measurements.
- A chain of substitutions still needs one rebuild per halving, since the columns of a
  pending substitution are claimed. On a model where substitutions are all that is left, the
  second trigger makes that a rebuild per round.

What changes between two rebuilds, and what does not:

- In place, at every commit: column bounds, row sides (a fixed column's part moves into the
  sides of its rows), the alive flags of rows and columns, and the derived data of what
  changed. A removed row or column stays in the arrays and is skipped.
- Never between rebuilds: where the nonzeros are. No entry is inserted, moved or deleted,
  so the row starts, the column indices and the column view stay as they are. Coefficient
  values could be edited in place by a later rule; no POC rule does.
- Waiting for the rebuild: everything that inserts or rewrites nonzeros, which is every
  substitution and every addition, together with the bounds and cost that move with it.

The rebuild itself, in order:

1. Drop the entries of dead rows and dead columns.
2. Apply the pending substitutions. For x = (b − a·y) / c an entry a_i on x becomes the
   entry −a_i·a/c on y, and a_i·b/c is taken off both sides of row i. The bounds of x move
   onto y through the equation, the cost of x onto y and the objective offset. The equation
   row and x are marked dead.
3. Append the entries of added rows and added columns. New rows and columns get identifiers
   at the end.
4. Per row, sort the entries by column and merge two entries on the same column (their sum;
   dropped if it is zero). Row starts come from a prefix sum over the new row lengths.
5. Build the column view from the rows.
6. Compute the derived data again for all live rows and columns, clear the pending list and
   the claims, and write the postsolve records of the applied changes as one layer.

Its cost is a few passes over the nonzeros and a sort, the same work as building the two
views at the start, whether one change is pending or a million. Rows and columns keep their
identifiers; renumbering happens once, at output.

### 4.1 One-sided or two-sided rows

Two-sided rows are the better storage, one-sided reasoning is the better logic. The core
keeps both sides per row, as `problem_t` does (an infinite value for a missing side, equal
values for an equation), and every rule treats each side on its own.

- Storage: a two-sided row is one row where two one-sided rows would be a pair of duplicate
  rows with the nonzeros twice. One activity computation serves both sides. The solvers
  after the presolve take a two-sided row as one row.
- Logic: redundancy is tested per side. Each finite side locks each of its columns in one
  direction, and a column locked in one direction only can be fixed at a bound. A side that
  the bounds imply is a lock that holds nothing back.
- The prototype's lesson (hybrid step 9): a two-sided row carried a side the bounds implied,
  no rule dropped it, and dual fixing lost columns. With the rule that sets an implied side
  to infinity supportcase12 lost 38% of its nonzeros, and 20 of the 240 models changed. The
  rows where it mattered were made two-sided by the presolve itself (merged duplicate rows,
  a singleton column folded into the sides).
- So a presolve should never split a two-sided row, and should drop a side the bounds imply.
  In the POC the redundant-row rule tests each side and removes a row when both are implied.
  Dropping one implied side is a value edit ("set a row side") and is left out of the POC:
  it changes formulations, and its solver test from step 9 is still open (AS-605).

The dynamic mode is then not a second engine. It is the same round on the host, restricted to
the rows and columns marked as changed. When the changed set is small a round costs
microseconds, so the long tail of small rounds runs on the host and the hybrid follows from
the size of the changed set instead of from a second code path.

Implications that need a rule in the design:

- **Findings that lean on another row or column do not combine freely.** Two duplicate rows
  each say "remove me, the other one covers me"; applying both is wrong. The footprint solves
  it: a transaction is dropped when a row or column it needs is written by a transaction of
  higher priority. A dropped finding is found again in the next round.
- **Priorities must not follow the index.** With index order a chain of doubleton equations
  resolves one link per round. A hashed priority per round lets a constant share of a chain
  win each round. The prototype needed a special chain rule for this.
- **Dual arguments and additions conflict.** A column fixed because no row holds it back is
  wrong if another transaction of the round adds a row on it. Additions therefore claim their
  columns.
- **The result differs from a sequential presolve.** The order of rule groups in a round is
  part of the specification. Comparisons with HiGHS are by size and by checks, not by
  identical models.
- **More rounds.** Limits on rounds and a progress threshold are needed, as in PaPILO and
  HiGHS, and the changed-set restriction keeps late rounds cheap.

## 5. Data

The problem as rules see it (the only source of truth). For LP and MIP these are the arrays
of cuOpt's `problem_t` (section 2.1); alive flags, feature flags and identifiers are the
core's own:

- the matrix as compressed rows and compressed columns, with a pattern that does not change
  between rebuilds;
- bounds, row sides, cost, objective offset, column types, alive flags;
- optional parts: the quadratic objective (compressed rows, as cuOpt stores it) and the cones
  (cuOpt stores them as blocks of trailing columns);
- feature flags per row and column, derived from the above: integer, binary, in the
  quadratic objective, member or head of a cone, protected by the caller;
- identifiers that are stable for the whole call. New rows and columns get new identifiers at
  the end. Numbering is compacted once, at output, with maps in both directions.

Derived data (can be computed again from the problem at any time):

- per row: live size, minimum and maximum activity as a compensated finite sum plus the
  count of infinite terms, the key for parallel rows;
- per column: live size, up and down locks, the key for parallel columns;
- computed again in bulk at a commit for the changed rows and columns. Incremental updates
  stay on the backlog, as agreed for the prototype.

Change tracking: changed flags per row and column for each kind of change (bounds, sides,
pattern), from which each rule's candidate list is compacted.

Working memory: buffers for transactions and claims, sized once per call from the number of
rows, columns and nonzeros. No allocation inside a round (the prototype's allocation calls
stalled in about one stored build of seventeen).

The postsolve log: layers of typed records with an arena for saved row and column slices,
written by the commit engine with offsets from prefix sums. It stays on the device during the
call and moves to the host once.

The fact store: things a rule proves without changing the model, for other rules and for
the solver. Implied bounds, implied integrality, cliques, implications. For LP, bounds from
activity arguments are facts only, because a tightened bound has no clean dual postsolve.
This is also where formulation strength that is not a smaller model is kept.

Statistics: per rule the candidates, accepted and dropped findings and the time; per phase
the build, transfers, rebuilds, refreshes and output.

## 6. Problem classes

| | LP | MIP | Quadratic objective (QP, MIQP) | Cones (SOCP) |
|---|---|---|---|---|
| Postsolve | primal and dual; a basis only if a simplex or crossover follows | primal; original points must map into the reduced model | as LP, with the gradient in place of the cost | as LP, with cone duals |
| Bounds from rows | singleton rows applied; activity arguments as facts only | applied, rounded for integers | as LP or MIP | not on cone members in version 1 |
| Removing a fixed column | reduced cost restored | allowed | its column of Q moves into the cost and the offset | not for cone members in version 1 |
| Substitution | dual of the equation restored | integrality conditions | not for columns in Q in version 1 (it would rewrite Q with fill) | not for cone members |
| Arguments on the objective (dual fixing, dominated columns) | allowed | allowed, and the call reports that it used them | only for columns outside Q | only for columns outside cones |
| Row rules on linear rows | allowed | allowed | allowed | allowed |

- The table is enforced centrally from the feature flags, not rule by rule.
- The class can change during a call: an MIQP whose quadratic columns are all fixed becomes a
  MIP. Since rules look at flags, they switch on by themselves.
- In version 1 the quadratic and cone parts mostly protect their columns. That already gives
  QP and SOCP every row rule and every rule on their linear columns, which they do not have
  today.
- cuOpt keeps cone members as contiguous trailing columns, so the output step must keep that
  order.
- **The basis.** Presolve itself needs no basis. The entry in the table is about what
  postsolve hands back for an LP. A simplex method or a crossover returns a basis (which
  columns and rows are basic) next to the primal and dual solution. It is a basis of the
  reduced LP. A caller who wants one for the original LP (a vertex solution, a warm start)
  needs postsolve to give every removed row and column a basic or nonbasic status, which is
  one more function in every postsolve record. PDLP and barrier without crossover have no
  basis, and branch and bound works on the reduced model, so neither needs it. The POC and
  version 1 restore the primal and dual solution and no basis. If a vertex of the original
  LP is wanted, crossover can run after postsolve on the original problem from the restored
  point; a basis function per record can be added later without changing the design.

## 7. The first proof of concept (LP and MIP)

One rule per kind of change, each valid for LP and MIP:

| Use case | Rule | What it exercises |
|---|---|---|
| Removes | singleton row (the row becomes a bound; a column whose bounds meet is fixed and removed), and redundant row | merging bound changes, removal flags, the first use of activities, a dual postsolve that needs a justification (LP), rounding (MIP) |
| Replaces a variable | doubleton equation: x = (b − a·y) / c | exclusive transactions, hashed priorities on chains, the rebuild, moving bounds and cost to the other column, integrality conditions (MIP), dual postsolve (LP) |
| Adds | duplicate columns merged through "add the merged column, remove both" (the owner's choice of 2026-12-14) | appending a column with a new identifier, growth, new entries in existing rows (so it waits for a rebuild), a postsolve that splits the added column again |

The duplicate-column rule in the POC:

- Two columns j and k are duplicates when they have entries in the same rows and
  a_k = λ·a_j for one factor λ. The rule adds z = x_j + λ·x_k with the entries of column j
  and removes both. Bounds of z: the sum of the two ranges (swapped for λ < 0).
- LP and continuous columns: merged when the costs have the same factor (c_k = λ·c_j). With
  other costs one column dominates the other, which is a dual argument and not in the POC.
- Integer columns: merged only when z has no holes (λ or 1/λ integer and the range of the
  other column wide enough). Other pairs are left alone.
- Postsolve: x_k takes a value at a bound, x_j the rest, the excess moves back to x_k; in
  the fixed order of the record so that the result is deterministic. Duals: the reduced
  costs are d_j = d_z and d_k = λ·d_z; row duals are unchanged.
- A production presolve would keep column j and widen its bounds (a value edit and one
  removal). The POC adds a new column on purpose, so that the path is the one rules that
  must add a variable will use (the semi-continuous reformulation).
- Detection is the mirror of the prototype's parallel rows on the column view: a key from
  the row pattern and the scaled coefficients, a stable sort, each column compared with the
  first of its bucket.

Duplicate rows (adds a constraint) are not in the POC.

What the POC has to show:

- the host and the device run give the same reduced model on the 284 stored models (hash);
- MIP: the known solutions pass through reduction and postsolve (the existing checker);
- LP: on the relaxations of the same models the postsolved primal and dual solution meets the
  optimality conditions, and the objective equals the one without presolve;
- measured per phase, timing only the presolve call: build, detection, commits, refreshes,
  rebuilds, output, postsolve; the number of rounds; the share of findings dropped by
  conflicts; the model size at which the device run overtakes the host run;
- the four questions the measurements must answer: what a rebuild costs and where its
  threshold should sit; do hashed priorities resolve chains in few rounds; does a call that
  receives the problem on the device and returns it there avoid the host memory work; what
  bit-equal results cost the device run.

What it takes from the prototype: the methods, not the files, since the core is written on
cuOpt's containers. The transpose by radix sort, the parallel-row keys and comparison and the
compensated sums are written again on the executor interface. The same models, the HiGHS
reference tables and the prototype's results stay the reference for reductions and timing.

Steps, each a commit pushed to the fork:

| Step | Content | Estimate (million tokens) |
|---|---|---|
| 1 | The core on `problem_t` with both executors: view, derived data, transactions, commit of values and removals, postsolve log. Rules: singleton rows and redundant rows. Primal postsolve. A driver that reads the models through cuOpt. | 0.6 to 0.9 |
| 2 | Substitution: doubleton equations, the pending list, claims, hashed priorities, the rebuild past the threshold. | 0.6 to 0.9 |
| 3 | Additions: duplicate columns, growth of the arrays, the postsolve that splits an added column, the conditions for integer columns. | 0.5 to 0.7 |
| 4 | LP: the dual postsolve of the three rules, checked by solving relaxations with and without the presolve. | 0.5 to 0.8 |
| 5 | Measurements and report: host against device, the cost of bit-equal results, the time per phase, rounds, dropped findings, the size at which the device overtakes the host. | 0.4 to 0.7 |

State of the steps: step 1 is done (2026-12-14, commits `d5f787f7a`, `cb0f3d244`, `9456baafb`
on `gpu-presolve-core`; results in results/step1/README.md). Step 2 is done (2026-12-14,
commits `fd119791c`, `89c11e862`; results in results/step2/README.md). Step 3 is done (2026-12-14,
commit `1733b99b1`; results in results/step3/README.md). Step 4 is done (2026-12-14, commits
`7f007ee6c`, `38a13bd13`; results in results/step4/README.md). Step 5 is done (2026-12-14,
commits `c8f6c3e00`, `3863f8e09`, `f2cf8be8e`; results in results/step5/README.md). The summary
of the proof of concept is REPORT.md.

What the first two steps add to the plan:

- The threshold of the rebuild decides little on the 240 benchmark models: rebuilding in
  every round, at 5% of the matrix, or only when nothing else moves gives 2.40, 2.31 and
  2.30 s and the same number of nonzeros. Most rebuilds are triggered by a round in which
  nothing else moves.
- Long rows and long columns are the cost. A loop that keeps a fixed order runs one thread
  per row or column, so its time is the time of the longest one (s100: 58 ms per rebuild;
  rd-rplusc-21: 80 ms in the acceptance step). Step 5 has to split the work: minima and
  counts per entry, ordered sums with a block scheme.
- A device call costs at least about 0.5 ms; below about 1e4 nonzeros the host run is
  faster.
- A substitution moves a constant into the sides of its rows, so relative violations are
  not comparable before and after. Checks compare absolute amounts.
- Merging duplicate columns two at a time needs about log2(m) rebuilds for a run of m
  duplicates: step 3 has 332 rebuilds against 152 in step 2 and takes 3.66 s against 2.31 s.
  A record that merges a whole run would need one rebuild.
- Adding a column needed stable indices, growth of the per-column arrays at the rebuild and
  a crush that computes the added columns in order. The rounds did not change.
- The dual postsolve needs the cost and the entries of every column that leaves, and for
  every bound a record sets the number it set. Which record a reduced cost belongs to is an
  exact comparison of those numbers; a test of where the solution sits is wrong for a
  solver's point (bab2). Keeping the dual information costs 2.3% of the device time and as
  many saved entries as the removed columns had.
- Two substitutions into one target are not independent for the duals, so a layer is not
  fully parallel in the dual postsolve: the records of one target have to be grouped.
- No loop may run one thread per row or per column: its time is the time of the longest
  one. Rows and columns are cut into blocks of 64 entries, one thread per block; a row adds
  its block sums in order, on both executors. This took the device run on the 240 models
  from 3.66 s to 1.07 s with bit-equal results. Forbidding fused multiply-add costs 1%.

In sum 2.6 to 4 million tokens. The basis is the prototype's lean path: its hybrid steps cost
0.45 to 0.75 million each and 4.6 million for steps 1 to 7. Every step needs a GPU node; none
is reserved at the time of writing.

Size: a guess of 4,000 to 6,000 lines with tests.

## 8. Other things to consider

- **Where the problem lives.** Decided: on the device, in cuOpt's `problem_t` (section 2.1).
  cuOpt copies the problem to the host for PaPILO or PSLP and back today; the core removes
  both copies. For LP this may be the largest gain.
- **Small models and sub-problems.** Below about 1e5 nonzeros the prototype's device run
  lost to its host engine. Sub-MIPs call a presolve many times on small models. With the
  problem on the device a host run costs two small copies; the default below a size is set
  by measurement (step 5).
- **Equal results on host and device.** The owner's condition of 2026-12-14: bit-equal if it
  is not too expensive; it must not cost the GPU much performance. It needs a fixed order
  for every floating-point sum (one thread per row, entries in order), no fused
  multiply-add, and no atomics on floating-point values. Integer minimum and maximum atomics
  are safe. The prototype was built this way on both sides (`--fmad=false`,
  `-ffp-contract=off`, compensated sums in a fixed order) and passed its equality runs; what
  that cost the GPU was never measured on its own. Where a cost can come from: a product and
  a sum that are not fused, and very long rows, where one thread per row is slower than a
  split sum. A long row can keep equal results with a fixed block scheme that both sides
  follow. The requirement is a switch. Step 5 measures the device time with it on and off on
  the nine largest models and the 240. My proposal for the rule: it stays if it costs less
  than about 5% of the device time on the large models; above that the kernel that causes it
  is freed and the comparison there becomes "same reductions, values within a tolerance".
- **Tolerances are not transitive.** Row a can be parallel to b and b to c within a tolerance
  while a is not parallel to c. Step 8 solved it by comparing every row of a bucket with the
  bucket's first row; the new design keeps that.
- **Guards on substitution.** Limits on fill and on the size of the pivot belong to the
  acceptance of the transaction, as parameters.
- **Memory.** Rows, columns and the sort buffers of a rebuild are three to four times the
  matrix. The largest stored model has 257 million nonzeros.
- **Infeasible and unbounded.** A batch can find several witnesses; the one with the smallest
  index is reported so the status is deterministic.
- **Protected rows and columns.** Callers need a way to keep a row or column untouched
  (callbacks, columns fixed by a sub-problem).
- **Where presolve sits for SOCP.** cuOpt expands quadratic constraints into cones by
  appending rows and columns. Presolve can run before the expansion (quadratic rows protect
  their columns) or after it (cone blocks). Open.
- **Tests.** Properties per primitive (apply then undo restores the solution), equality of
  host and device, and the MIPLIB checks. No fuzz campaigns, as agreed.

## 9. Decisions

The owner's answers of 2026-12-14 (verbatim in HISTORY Entry 121):

| # | Choice | Decision |
|---|---|---|
| 1 | A fresh small core next to the prototype, or a refactor | A fresh small core on a separate branch (`gpu-presolve-core`). |
| 2 | The rule that stands for "adds" in the POC | Duplicate columns, not duplicate rows (the owner, 2026-12-14, HISTORY Entry 122, after the question was put again as below). |
| 3 | Bit-equal results on host and device | Yes if it is not too expensive; the GPU must not lose much performance for it (section 8). |
| 4 | Standalone, or on cuOpt's device containers | On cuOpt's device containers behind a thin executor interface. |
| 5 | Rebuild every round, or past a threshold | Only past the threshold (section 4). |
| | Where the problem lives | cuOpt's `problem_t`, on the GPU (section 2.1). |

Choice 2 again. The owner asked for one method that adds a variable or a constraint. The
prototype never adds anything, so the POC needs one rule that does. Which rule plays that
part:

- **Duplicate rows (adds a constraint).** Two rows that are multiples of each other, such as
  x + y ≤ 4 and 2x + 2y ≥ 2. The rule adds one new row 1 ≤ x + y ≤ 4 and removes the two.
  The same for LP and MIP; the detection exists in the prototype. A production presolve
  would keep one of the two rows and change its sides; the POC adds a new row on purpose, so
  that the path is the one rules that must add will use (clique merging, cuOpt's indicator
  strengthening, the semi-continuous reformulation).
- **Duplicate columns (adds a variable).** Two variables whose columns are multiples of each
  other, such as x and y that appear everywhere as x + 2y. The rule adds one new variable
  z = x + 2y and removes x and y; postsolve splits z again. Integer variables need extra
  conditions.
- **Both.**

My recommendation was duplicate rows. The owner chose duplicate columns (section 7).
