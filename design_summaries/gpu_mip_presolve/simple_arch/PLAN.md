# A simple GPU presolve architecture for LP, MIP, QP, MIQP and SOCP: plan, version 1

Date: 2026-12-14. State: a plan for discussion. Nothing is built. The development of the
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
adapter in ──> problem: A (rows and columns), bounds, sides, cost, types | Q | cones ──> adapter out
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

My recommendation is the batch as the only definition, with three rates of change:

- **Values**: committed after every rule group. Bound changes of one group merge without a
  conflict (the largest lower and the smallest upper bound win), because every feasibility
  argument made on the same state stays true together.
- **Removals**: an alive flag per row and column, committed with the values. The storage is
  compacted later.
- **Rewrites and additions**: collected and applied at a rebuild, which filters dead entries,
  appends the new ones, sorts and merges duplicates within a row, and builds the column view
  again. Whether the rebuild runs in every round that has such changes or only when enough
  have collected is a policy to set from the POC's measurements.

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

The problem as rules see it (the only source of truth):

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

## 7. The first proof of concept (LP and MIP)

One rule per kind of change, each valid for LP and MIP:

| Use case | Rule | What it exercises |
|---|---|---|
| Removes | singleton row (the row becomes a bound; a column whose bounds meet is fixed and removed), and redundant row | merging bound changes, removal flags, the first use of activities, a dual postsolve that needs a justification (LP), rounding (MIP) |
| Replaces a variable | doubleton equation: x = (b − a·y) / c | exclusive transactions, hashed priorities on chains, the rebuild, moving bounds and cost to the other column, integrality conditions (MIP), dual postsolve (LP) |
| Adds | parallel rows merged through "add the merged row, remove both" | appending a row with a new identifier, growth, a postsolve that drops an added row; the detection kernels exist from step 8 |

Parallel columns give the mirror image (adds a variable) from the same detection on the
column view, if we want both kinds of addition in the POC.

What the POC has to show:

- the host and the device run give the same reduced model on the 284 stored models (hash);
- MIP: the known solutions pass through reduction and postsolve (the existing checker);
- LP: on the relaxations of the same models the postsolved primal and dual solution meets the
  optimality conditions, and the objective equals the one without presolve;
- measured per phase, timing only the presolve call: build, detection, commits, refreshes,
  rebuilds, output, postsolve; the number of rounds; the share of findings dropped by
  conflicts; the model size at which the device run overtakes the host run;
- the three questions the measurements must answer: is a rebuild per round affordable or do
  rows need spare room; do hashed priorities resolve chains in few rounds; does a call that
  receives the problem on the device and returns it there avoid the host memory work.

What it reuses from the prototype: the transfer and memory layer, the build kernels
(transpose by radix sort), the parallel-row keys and comparison, the compensated sums, the
check tools, the stored models and the HiGHS reference tables. The prototype stays as it is,
as the reference for reductions and timing.

Size: a guess of 4,000 to 6,000 lines with tests. A token estimate follows when the scope is
agreed.

## 8. Other things to consider

- **Where the problem lives.** cuOpt holds the problem on the device for PDLP and the
  heuristics and copies it to the host for PaPILO or PSLP and back. A presolve that takes and
  returns device arrays removes both copies. For LP this may be the largest gain.
- **Small models and sub-problems.** Below about 1e5 nonzeros the host run must be the
  default. Sub-MIPs call a presolve many times on small models.
- **Equal results on host and device.** It needs a fixed order for every floating-point sum
  (one thread per row, entries in order), no fused multiply-add, and no atomics on
  floating-point values. Integer minimum and maximum atomics are safe.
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

## 9. Decisions for the owner

1. A fresh small core next to the prototype (my recommendation), or a refactor of the
   prototype.
2. The rule that represents "adds": parallel rows (recommended, the kernels exist), parallel
   columns, or both.
3. Bit-equal results on host and device as a requirement (recommended).
4. Standalone as now, or written on cuOpt's own device containers and algorithms so that it
   builds inside cuOpt without an adapter. I recommend a thin executor interface with cuOpt's
   stack behind the device side.
5. The first policy for rebuilds: every round that has rewrites or additions (recommended for
   the POC, then measure), or collected until a threshold.
