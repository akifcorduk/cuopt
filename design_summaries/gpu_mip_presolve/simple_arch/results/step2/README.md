# Presolve core, step 2: results

Date: 2026-12-14. Branch `gpu-presolve-core` on the fork, commits `fd119791c` (the step) and
`89c11e862` (counter, switches, check), on upstream main `4ad8fb442`. Plan: ../../PLAN.md,
sections 4 and 7. Step 1: ../step1/README.md.

## What step 2 is

Doubleton equations c x + a y = b, the first rule that rewrites the matrix.

- Detection (`doubleton.cuh`) finds per row the column x that leaves and the column y it is
  written in: a continuous column before an integer one, then the shorter column. An integer
  column leaves only when a / c and b / c are integers and y is integer. A finding is
  skipped when |a / c| is above 1e3.
- Two findings conflict when the same column would leave twice, or when one lets a column
  leave that the other writes in. Each finding has a hashed priority per round; it is
  accepted when it is the best finding on its leaving column and no better finding wants its
  target to leave.
- An accepted finding changes nothing. It claims its row and its two columns and waits. The
  row rules skip a claimed row, the fixed-column rule a claimed column; bounds can still
  tighten on claimed columns.
- The rebuild (`rebuild.cuh`) applies all pending substitutions at once: bounds and cost move
  onto the targets, every live row is written again, the entries are sorted by row and column
  and merged where they meet, the column view is built, and the records are one layer of the
  log. Rows and columns keep their index.
- The rebuild runs when the nonzeros of the leaving columns plus those of removed rows reach
  a share of the matrix (0.05), when a round changes nothing else, and at the end.

## Setup

As in step 1: node 6u1g-0013 (B200, 32 CPUs), the 240 MIPLIB benchmark models, the checks
in the assert build, the times in the release build with `--rmm_mode=pool` and the clock
around the presolve call.

## Checks (the 240 benchmark models)

| Check | Result |
|---|---|
| Unit tests (10, both executors, byte comparison) | all pass |
| Host and device give the same reduced model, as MIP and as LP | 240 of 240 in both |
| Reported infeasible by the presolve | 0 |
| Substitutions, as MIP | 447,880 on 75 models |
| Nonzeros, as MIP | 151,286,812 to 118,901,469 (21.4% removed; step 1: 20.4%); no model is larger than in step 1 |
| Rebuilds | 152 in sum, at most 8 for one model; at most 17 rounds |
| Findings accepted | 75% of the findings counted per round; the others lost a conflict or waited behind a claim and were found again |
| Known MIP points kept and restored | 749 of 749 on 173 models; 190 of them on the 47 models with substitutions |
| LP objective with and without the presolve (20 s per solve) | equal on 233 (71 with substitutions); 5 not solved; 2 solver effects; 0 different |
| ... of the 233, both solver points feasible within 1e-3 per row | 173 (40 with substitutions) |
| Restored LP solution on the original problem | passes on 239; 1 skipped |

The two solver effects: brazil3 (step 1) and satellites2-40, where the reduced LP is reported
at -30.07 by a point that misses a row by 0.0045 relative. With the solver's tolerance at
1e-8 both solves give -30.0000.

## Time (release build, the 240 as MIP, sum of the calls)

| | Step 1 | Step 2 |
|---|---|---|
| Device executor, s | 1.48 | 2.31 |
| Host executor (one thread), s | 6.62 | 10.9 |
| Device: detection | 0.556 | 0.603 |
| Device: commits | 0.067 | 0.089 |
| Device: doubleton detection and acceptance | | 0.110 |
| Device: rebuilds | | 0.622 |
| Device: output step | 0.850 | 0.875 |
| Rounds, sum over the models | 453 | 706 |

Two runs of step 2 agree within 0.3%. A rebuild takes 4.1 ms on average.

| Nonzeros of the model | Models | Device, ms | Host, ms | Host / device |
|---|---|---|---|---|
| below 1e4 | 44 | 53 | 30 | 0.56 |
| 1e4 to 1e5 | 70 | 182 | 224 | 1.23 |
| 1e5 to 1e6 | 96 | 907 | 3,226 | 3.56 |
| 1e6 to 1e7 | 28 | 893 | 6,255 | 7.01 |
| above 1e7 (no substitution) | 2 | 276 | 1,174 | 4.25 |

## The rebuild threshold

| Threshold (share of the matrix) | Device, s | Rebuilds | Rounds | Nonzeros left |
|---|---|---|---|---|
| 0 (every round that has pending changes) | 2.40 | 171 | 581 | 118,901,469 |
| 0.05 (the default) | 2.31 | 152 | 706 | 118,901,469 |
| 1e9 (only when nothing else moves) | 2.30 | 145 | 782 | 118,901,469 |

- On these models the policy changes the time by 4% and the number of rebuilds by 15%. Most
  rebuilds are triggered by a round in which nothing else moves, so the threshold is rarely
  what decides.
- Every model ends with the same number of nonzeros under the three policies. The reduced
  model itself differs on 8 (threshold 0) and 6 (threshold 1e9) of the 240, since the order
  of substitutions differs.

## Findings

- Long rows and long columns are what costs time. Every loop that keeps a fixed order runs
  one thread per row or per column, and its time is the time of the longest one:
  - s100 (14,733 rows, 364,417 columns, 1.8 million nonzeros): a rebuild takes 58 ms, a
    detection pass 17 ms; the device run takes 230 ms against 251 ms on the host.
  - rd-rplusc-21 (125,899 rows, 622 columns): the acceptance step takes 80 ms in 12 rounds
    and a rebuild 21 ms, both in walks over long columns (622 columns hold 852,384
    nonzeros); the device run takes 168 ms, in step 1 it took 1.2 ms.
  - rail02, with short rows and columns: 39,088 substitutions in 6 rebuilds of 4.3 ms.
  Minima of priorities and counts do not need an order and can run per entry; the ordered
  sums need a split scheme for long rows. This is the main item for step 5.
- A substitution moves a constant into the sides of its rows. A relative violation is then
  not comparable before and after: for gfd-schedulen180f7d50m30k18 as LP the solver's point
  misses a row by 0.0023 relative in the reduced problem and the same point, restored,
  misses the original row by 0.40 relative. The absolute miss is the same. The check
  compares absolute amounts. For a solver that stops on relative residuals this shift is a
  quality question of its own.
- Hashed priorities resolve chains in few rebuilds: rail02 takes 6, neos-5104907-jarama 6
  (53,360 substitutions), radiationm40-10-02 3 (109,200 substitutions).

## Not in step 2

- The slices of the leaving columns that the dual postsolve needs (step 4).
- Additions (step 3).
- No buffer of the rebuild is kept between rebuilds; each allocates its own.

## Files

- `sweep_mip_240_known_points_assert_build.txt`, `sweep_lp_240_check20s_assert_build.txt`:
  the checks, one line per model.
- `sweep_mip_240_release_pool_threshold_{0.05,0.05_b,0,1e9}.txt`: the timed runs.
