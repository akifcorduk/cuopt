# Presolve core, step 3: results

Date: 2026-12-14. Branch `gpu-presolve-core` on the fork, commit `1733b99b1`, on upstream main
`4ad8fb442`. Plan: ../../PLAN.md, section 7. Steps 1 and 2: ../step1/README.md,
../step2/README.md.

## What step 3 is

The rule that adds: duplicate columns become one new column (the owner's choice).

- Columns j and k are duplicates when they have entries in the same rows, a_k = lambda a_j
  and c_k = lambda c_j. They are replaced by z = x_j + lambda x_k, a new column at the end
  with the entries and the cost of j and the sum of the two ranges as bounds.
- Detection (`duplicate.cuh`): a key per column (row pattern, coefficients relative to the
  first one, cost relative to the first coefficient), a stable sort, neighbours paired inside
  a run of equal keys, each pair compared entry by entry to 1e-9. It needs a pass over all
  columns, so it runs when the other rules have come to rest.
- Integer columns merge only with lambda = 1 or -1; a pair of an integer and a continuous
  column is left alone; a different cost ratio is a dominated column, which is not in the POC.
- An accepted pair claims its two columns. The rebuild gives the new column its index, grows
  every per-column array, renames the entries of j, drops the entries of k and writes a merge
  record with the bounds of both columns.
- Postsolve: z is split again (x_k starts at the bound that leaves x_j the most room, x_j is
  cut to its bounds, x_k takes the rest). Crushing a point of the original problem computes z
  for every added column in the order the columns were added.

## Checks (the 240 benchmark models, node 6u1g-0013, assert build)

| Check | Result |
|---|---|
| Unit tests (12, both executors, byte comparison) | all pass |
| Host and device give the same reduced model, as MIP and as LP | 240 of 240 in both |
| Reported infeasible by the presolve | 0 |
| Merges, as MIP | 331,243 on 52 models (neos-787933: 170,904) |
| Nonzeros, as MIP | 151,286,812 to 118,218,711 (21.9% removed; step 2: 21.4%) |
| Columns, as MIP | 12,341,172 to 10,972,346 (step 2: 11,309,042) |
| Rebuilds | 332 in sum (step 2: 152), at most 15 for one model; at most 36 rounds |
| Known MIP points kept and restored | 749 of 749 on 173 models; 174 of them on the 39 models with merges |
| LP objective with and without the presolve (20 s per solve) | equal on 234 (53 with merges); 5 not solved; 1 solver effect (brazil3); 0 different |
| ... of the 234, both solver points feasible within 1e-3 per row | 175 (33 with merges) |
| Restored LP solution on the original problem | passes on 239; 1 skipped |

## Time (release build, the 240 as MIP, sum of the calls)

| | Step 1 | Step 2 | Step 3 |
|---|---|---|---|
| Device executor, s | 1.48 | 2.31 | 3.66 |
| Host executor (one thread), s | 6.62 | 10.9 | 19.4 |
| Device: detection | 0.556 | 0.603 | 0.787 |
| Device: commits | 0.067 | 0.089 | 0.114 |
| Device: acceptance (doubletons, duplicates) | | 0.110 | 0.458 |
| Device: rebuilds | | 0.622 | 1.392 |
| Device: output step | 0.850 | 0.875 | 0.891 |
| Rebuilds | | 152 | 332 |
| Rounds, sum over the models | 453 | 706 | 1,083 |

Two runs agree within 0.1%.

| Nonzeros of the model | Models | Device, ms | Host, ms | Host / device |
|---|---|---|---|---|
| below 1e4 | 44 | 82 | 41 | 0.50 |
| 1e4 to 1e5 | 70 | 352 | 345 | 0.98 |
| 1e5 to 1e6 | 96 | 1,693 | 6,179 | 3.65 |
| 1e6 to 1e7 | 28 | 1,247 | 11,617 | 9.31 |
| above 1e7 (no merge) | 2 | 281 | 1,298 | 4.62 |

## Findings

- Pairing costs rebuilds. A run of m duplicate columns is merged two at a time, so it needs
  about log2(m) rebuilds, each a full sort of the matrix: 332 rebuilds against 152 in step 2,
  and 0.77 s more rebuild time. Merging a whole run into one column in one record would need
  one rebuild. The log and the postsolve would then hold a variable number of columns per
  record.
- Adding a column works with stable indices and growth at the rebuild; nothing else in the
  rounds had to change. The cost is that every per-column array has to be listed in one
  place (`grow_columns`).
- Long rows again: nw04 (36 rows, 87,482 columns) takes 30 ms per rebuild, and its device
  run (196 ms) is slower than the host run (114 ms).
- The older unit tests had to switch the rule off: on their small models a fixed column or a
  substitution leaves two columns that are duplicates. A new rule changes what earlier
  rules leave behind.
- A merged pair of binaries becomes an integer column with range 0 to 2. Whether a solver
  likes that is a question for the solution-quality tests.

## Files

- `sweep_mip_240_known_points_assert_build.txt`, `sweep_lp_240_check20s_assert_build.txt`:
  the checks, one line per model.
- `sweep_mip_240_release_pool_run{1,2}.txt`: the timed runs.
