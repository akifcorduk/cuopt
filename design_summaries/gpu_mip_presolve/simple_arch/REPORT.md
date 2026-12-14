# A simple GPU presolve core for cuOpt: what the proof of concept shows

Date: 2026-12-14. The plan is PLAN.md (version 2, with the owner's decisions). The code is on
the fork, branch `gpu-presolve-core`, head `f2cf8be8e`, 4,146 lines over upstream main
`4ad8fb442`. The results of each step with their setup are in results/step1 to results/step5.

## 1. In short

- The architecture holds. Rules only detect, one commit and one rebuild apply every change,
  and one source runs on the host and on the GPU. The two runs give the same bits on all 240
  MIPLIB benchmark models, as MIP and as LP, at every step.
- Five rules cover the kinds of change the owner asked for: a bound is set (singleton rows),
  rows and columns are removed (singleton and redundant rows, fixed columns), a variable is
  replaced by another (doubleton equations), a variable is added (duplicate columns become
  one new column).
- The reductions are valid on what was checked: the LP objective with and without the
  presolve is equal on 234 of the 240 and different on none; all 749 known MIP solutions of
  173 models survive; the restored primal and dual LP solutions pass on 239.
- Time for the 240 models: 1.07 s on the GPU against 20.8 s for the one-thread host run of
  the same code. From 1e6 nonzeros the GPU is 60 to 80 times faster; below 1e4 nonzeros the
  host is twice as fast.
- The nine largest MIPLIB models (734 million nonzeros) take 3.3 s on the GPU against 831 s
  on the host, with the same results.
- One design rule made most of that difference: no loop may run one thread per row or per
  column. Cutting rows and columns into blocks took the GPU run from 3.66 s to 1.07 s and
  kept the results bit-equal.
- It is not a presolve to use yet. Five rules remove 21.9% of the nonzeros of the 240
  models; the full prototype removes 33.7%. Nothing is built for QP, MIQP or SOCP, and the
  core is not wired into cuOpt's solve paths.

## 2. What was built

| File (`cpp/src/presolve/core/`) | Lines | What it holds |
|---|---|---|
| `executor.cuh` | 239 | The device and the host executor, and the few operations everything is written in |
| `state.cuh` | 677 | The problem's arrays, alive flags, derived data, claims, records, blocks; load from `problem_t` |
| `rules.cuh` | 375 | Row detection, commit of row findings, commit of fixed columns |
| `doubleton.cuh` | 196 | Doubleton equations: detection, conflicts by hashed priorities, claims |
| `duplicate.cuh` | 213 | Duplicate columns: keys, pairing, comparison, claims |
| `rebuild.cuh` | 519 | The rebuild: applies pending substitutions and merges, rewrites rows, column view, records |
| `store.cuh` | 336 | The output step: renumbering once, arrays back into `problem_t`, log to the host |
| `presolve_core.hpp` | 348 | Options, statistics, the postsolve log with restore (primal, dual) and crush |
| `presolve_core.cu` | 125 | The round loop |
| `cpp/tests/mip/presolve_core_test.cu` | 1,091 | 16 unit tests and the model sweep with its checks |

| Step | Content | Commit |
|---|---|---|
| 1 | Core on `problem_t`, both executors, singleton rows, redundant rows, fixed columns, primal postsolve | `d5f787f7a`, `9456baafb` |
| 2 | Doubleton equations, pending list, claims, hashed priorities, rebuild past a threshold | `fd119791c` |
| 3 | Duplicate columns as an added column; growth of the column arrays | `1733b99b1` |
| 4 | Dual postsolve for LP | `7f007ee6c` |
| 5 | Measurements; rows and columns in blocks | `c8f6c3e00`, `3863f8e09` |

## 3. The three decisions of the plan, against what happened

1. **Rules only detect.** Held. A rule is a detection kernel that tags rows or columns; it
   never writes the matrix. The three rule files are 375, 196 and 213 lines. The limit: a
   rule that needs a new kind of change is not only detection. Substitution and merge each
   have a branch in the rebuild, a record in the log and a case in restore and crush.
2. **A closed set of primitives owned by one commit step.** Held, in two places: values and
   removals are committed after each rule group; rewrites and additions wait in a pending
   list and are applied by the rebuild. Exercised: set a bound, remove a row, remove a
   column with its value, substitute a column, add a column. Not exercised: add a row, set
   a coefficient, add a multiple of a row to another.
3. **One algorithm, two executors.** Held. Both executors are compared byte for byte in
   every unit test and on every model of every sweep. The price is about 1% of the GPU time
   for forbidding fused multiply-add, once the block scheme was in.

## 4. Results on the 240 MIPLIB benchmark models

Node 6u1g-0013 (NVIDIA B200, 32 CPUs). Checks in a build with assertions; times in a release
build with a pooled memory resource and the clock around the presolve call only. The host
executor is one thread and includes its copies of the problem from and to the device.

### Checks at the final commit

| Check | Result |
|---|---|
| Unit tests (16; both executors; four with duals computed by hand) | all pass |
| Host and GPU give the same reduced model, as MIP and as LP | 240 of 240 in both |
| Reported infeasible by the presolve | 0 |
| LP objective with and without the presolve (cuOpt's `solve_lp`, no presolver, 20 s) | equal on 234; 5 not solved in 20 s; 1 solver effect; 0 different |
| ... of the 234, both solver points feasible within 1e-3 per row | 175 (101 of them models the presolve changed) |
| Reduced LP solution restored to the original problem (objective, violations, crush) | passes on 239; 1 skipped |
| Restored row duals and reduced costs no worse than the solver's own point | 239; 1 skipped; 0 fail |
| Known MIP solutions kept in the reduced problem and restored | 749 of 749, on 173 models |

### Reductions

| After step | Nonzeros removed | Rows left | Columns left | Rebuilds | Rounds, at most |
|---|---|---|---|---|---|
| start | | 13,650,131 | 12,341,172 | | |
| 1: three rules | 20.4% | 12,548,429 | 11,810,925 | | 17 |
| 2: + doubleton equations (447,880 substitutions on 75 models) | 21.4% | 11,963,396 | 11,309,042 | 152 | 17 |
| 3: + duplicate columns (331,243 merges on 52 models) | 21.9% | 11,956,198 | 10,972,346 | 332 | 36 |

For scale: on the same 240 models the full prototype (`hybrid/main`) removes 33.7% of the
nonzeros and is at the level of the HiGHS reference. The difference is the rules that are
not in the core: bound propagation, dual fixing, dominated and parallel rows, coefficient
tightening and the others.

### Time

| Sum of the calls over the 240, s | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 |
|---|---|---|---|---|---|
| GPU | 1.48 | 2.31 | 3.66 | 3.66 | 1.07 |
| Host (one thread) | 6.62 | 10.9 | 19.4 | 19.4 | 20.8 |

| Nonzeros of the model | Models | GPU, ms | Host, ms | Host / GPU |
|---|---|---|---|---|
| below 1e4 | 44 | 83 | 44 | 0.53 |
| 1e4 to 1e5 | 70 | 211 | 379 | 1.8 |
| 1e5 to 1e6 | 96 | 557 | 6,854 | 12.3 |
| 1e6 to 1e7 | 28 | 207 | 12,287 | 59.5 |
| above 1e7 | 2 | 15 | 1,227 | 82 |

Where the 1.07 s go: rebuilds 0.51, output step 0.24, doubleton and duplicate detection
0.12, commits 0.10, row detection 0.07, load 0.03.

These times are not comparable with the prototype's 5.57 s for the same 240 models: that was
the full rule set, on other nodes, with the problem coming from and going back to the host.

### The nine largest MIPLIB models

The same build and node, as MIP, read with cuOpt's parallel reader. These are the nine
models the prototype used as its large testbed.

| Model | Nonzeros | Nonzeros left | Rounds | Rebuilds | GPU, s | Host, s |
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

- Host and GPU give the same reduced model on all nine.
- The five rules remove 10.6% of the nonzeros here; most of it is dlr2, where 32.3 million
  duplicate columns are merged and 38.9 million columns become 4.3 million.
- dlr2 takes 1.59 s with 66 rounds and 30 rebuilds; half of that (0.79 s) is the move of
  the log to the host, with its 32.3 million merge records.
- For scale only: the prototype took 7.4 s on these nine models with its full rule set, on
  another node and with the problem coming from the host.

## 5. The owner's questions

### Changing the problem dynamically or as a batch

- The batch with three rates works as planned. Bounds and removals are committed after each
  rule group; substitutions and merges wait and are applied by a rebuild.
- The threshold of the rebuild decides little on these models. Rebuilding in every round, at
  5% of the matrix, or only when nothing else moves gives 2.40, 2.31 and 2.30 s (step 2) and
  the same number of nonzeros per model. Most rebuilds are triggered by a round in which
  nothing else changes.
- Conflicts are cheap. A hashed priority per finding and round resolves them without locks:
  75% of the doubleton findings counted per round are accepted, and a chain needs few
  rebuilds (rail02: 39,088 substitutions in 6).
- What the batch costs:
  - more rounds (at most 36);
  - a run of m duplicate columns merged two at a time needs about log2(m) rebuilds, so step 3
    more than doubled the rebuilds (152 to 332). One record for a whole run would avoid it;
  - a later rule changes what earlier rules leave behind: two older unit tests changed their
    result when duplicate columns came in.
- The dynamic mode as "the same round on the host for a small changed set" is not built.
  The host run today is the same rounds on the whole problem; it wins below 1e4 nonzeros.

### The auxiliary data

What the core keeps next to the problem's own arrays:

- alive flags and, for a removed column, its value;
- derived data per row, computed again for changed rows: the part of removed columns, the
  activity bounds as finite sums plus counts of infinite terms, the number of live entries
  and the last live column;
- change flags per row and column, and one tag per row and column for the findings of the
  current rule group;
- claims: a pending substitution or merge claims its row and columns with a role (leaves,
  target, merge), so that other rules leave them alone while bounds may still tighten;
- the blocks of the rows and of the columns;
- the postsolve log in layers: records of removed rows, removed columns, substitutions and
  merges, sized once except for merges;
- only when duals are asked for: an arena with the entries of every column that left (20%
  of the nonzeros on these models) and, per record, the bound that record set.

What turned out to be needed and was not in the plan: the blocks, the roles of the claims,
the bound each record set (for the duals), and a second column count for added columns.

### Other things that came up

- A comparison that can see an infinite bound needs an explicit finite test.
- A substitution moves a constant into the sides of its rows. A relative violation is then
  not comparable before and after, and a solver that stops on relative residuals sees another
  problem scale (gfd-schedulen180f7d50m30k18).
- Without any presolve PDLP reports an optimum with objective 0 for the brazil3 relaxation,
  at a point that misses a row by 0.82; the true value is 2. Removing the 584 redundant
  rows is enough to get 2.
- In the dual postsolve, which record a reduced cost belongs to has to be an exact
  comparison of stored numbers, not a test of where the solution sits (bab2).
- The postsolve must not recompute a number a kernel stored: it is built with other
  floating-point flags.
- Two substitutions into the same target are not independent for the duals, so a layer is
  not fully parallel there.
- Host work that is linear in rows or columns shows at once: rebuilding the name vectors
  cost 58 ms on a model with 2.9 million rows. The names now move into the log.
- A merged pair of binaries is an integer column with range 0 to 2. Whether the MIP solver
  likes that is a question for the solution-quality tests.

## 6. The questions the proof of concept had to answer

1. **What a rebuild costs and where its threshold should sit.** 1.5 ms on average at the
   final commit (0.51 s for 332 rebuilds on the 240). The threshold hardly matters; the
   number of rebuilds does.
2. **Do hashed priorities resolve chains in few rounds.** Yes: at most 8 rebuilds for one
   model in step 2.
3. **Does a call that takes and returns the problem on the device avoid the host work.**
   Yes. Loading is 0.03 s of the 1.07 s, since the arrays of `problem_t` are moved, not
   copied. No host model is built. What goes to the host is the log.
4. **What bit-equal results cost the GPU.** About 1% for forbidding fused multiply-add.
   The fixed order of sums costs nothing once rows and columns are worked on in blocks;
   before that it cost a factor of 3.4 on the whole run.

## 7. What is not done

- QP, MIQP, SOCP: nothing. `problem_t` holds the quadratic objective in host vectors and has
  no cone fields, so it has to grow first.
- The core is not wired into cuOpt's LP and MIP solve paths. The checks solve a reduced LP
  built from the reduced arrays; the MIP solver has not run on a reduced `problem_t`.
- The rules of the prototype that give most of the reduction.
- The dual postsolve on the device; a basis.
- One record for a whole run of duplicate columns; a rebuild that only rewrites changed rows.
- A size below which the host run is chosen by itself; a host executor with more than one
  thread.
- A problem with a semi-continuous column is left unreduced.
- No solver-quality test on the cluster.
- The build trees are on the node's local disk because the scratch is full; they are lost
  when the reservation ends.

## 8. What could come next

Three directions, in the order I would take them:

1. **Rules.** Port the prototype's remaining cheap rules onto the core as detection kernels:
   bound propagation with activity tightening, dual fixing, parallel rows, coefficient
   tightening, dominated columns. This is where the reduction from 21.9% towards 33.7%
   comes from, and it tests the claim that a new rule is mostly a detection kernel.
2. **Integration.** Add the core to cuOpt's LP and MIP paths behind the presolver setting and
   run the benchmark on the cluster against PaPILO and PSLP. This is the first test of
   whether it helps a solve.
3. **Other problem classes.** Device fields for the quadratic objective and the cones in
   `problem_t`, feature flags in the core, and the table of what each primitive may touch.
