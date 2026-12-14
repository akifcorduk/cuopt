# Presolve core, step 1: results

Date: 2026-12-14. Branch `gpu-presolve-core` on the fork, commits `d5f787f7a` (the core),
`cb0f3d244` (test checks) and `9456baafb` (names, timing of the output step), on upstream
main `4ad8fb442`. Plan: ../../PLAN.md, section 7.

## What step 1 is

The core on cuOpt's `problem_t` (`cpp/src/presolve/core/`, 1,256 lines) with a device and a
host executor from one source, three rules (singleton rows become bounds, redundant rows
leave, columns whose bounds meet leave with their value), a postsolve log in layers with a
primal restore, and a test binary (`PRESOLVE_CORE_TEST`) with unit tests and a sweep over a
list of MPS files.

Not in step 1: substitutions, additions, the pending list and the rebuild between rounds
(steps 2 and 3), the dual postsolve (step 4), measurements for a report (step 5).

## Setup of the runs

- Node 6u1g-0013: NVIDIA B200 (183 GB), 32 CPUs. One GPU, pinned by the slot.
- Models: the 240 files in `datasets/mip/miplib2017` (the MIPLIB benchmark set), read by
  cuOpt's MPS reader, each turned into a `problem_t` by its constructor.
- Build for the checks: with assertions (`./compile.sh -a`). The build tree is on the
  node's local disk (`/tmp/gpc/build`), because the scratch has 3.0 GB free.
- The sweep runs the device executor and the host executor on two copies of each model and
  compares a hash over every array the presolve writes into the problem.
- LP check: each model as an LP (category set to LP before `problem_t` is built), solved by
  cuOpt's `solve_lp` with its presolver set to none and a limit of 20 s, once as it is and
  once after the core's presolve. The solution of the reduced LP is restored and measured
  on the original problem.
- Known points: the prototype's stored HiGHS solutions
  (`gpu_presolve_deps/solutions_bench/*.gprssol`, 60 s solves), each checked on the original
  problem, crushed, checked on the reduced problem and restored.

Commands (inside the container, in the build directory):

```
PRESOLVE_CORE_MODEL_LIST=<list> ./tests/internal/PRESOLVE_CORE_TEST --gtest_filter='presolve_core.*'
PRESOLVE_CORE_SOLUTION_DIR=<dir> PRESOLVE_CORE_MODEL_LIST=<list> ./tests/internal/PRESOLVE_CORE_TEST ...
PRESOLVE_CORE_RELAX=1 PRESOLVE_CORE_CHECK_LP=20 PRESOLVE_CORE_MODEL_LIST=<list> ./tests/internal/PRESOLVE_CORE_TEST ...
```

## Results (the 240 benchmark models)

| Check | Result |
|---|---|
| Unit tests (7, both executors, byte comparison) | all pass |
| Host and device give the same reduced model, as MIP | 240 of 240 |
| Host and device give the same reduced model, as LP | 240 of 240 |
| Reported infeasible by the presolve | 0 |
| Nonzeros, as MIP | 151,286,812 to 120,416,665 (20.4% removed), 107 models change |
| Nonzeros, as LP | 151,286,812 to 120,439,310 (20.4% removed); 7 models differ from the MIP run (rounded integer bounds) |
| Rounds | at most 17 |
| Reductions, as MIP | 494,367 singleton rows, 607,335 redundant rows, 530,247 fixed columns, 492,525 bound changes |
| LP objective with and without the presolve | equal on 234; 5 not solved in 20 s; 1 solver effect (brazil3); 0 different |
| ... of the 234, both solver points feasible within 1e-3 per row | 174 (69 of them models the presolve changed) |
| Restored LP solution on the original problem (objective, violation, crush) | passes on 239; 1 skipped (the reduced LP was not solved) |
| Known MIP points kept and restored | 749 of 749 points on 173 models (300 points on the 74 models the presolve changed); 67 models have no stored point |

The five LPs not solved in 20 s: irish-electricity, physiciansched3-3, square41 and square47
(the original hits the limit, the reduced LP is solved) and ns1760995 (both hit it).

## Time (release build)

Setup: the same node and models, as MIP; a release build (`./compile.sh` without `-a`) in
`/tmp/gpc/build_rel`; the test binary with `--rmm_mode=pool`; one run on the first model
before the timed runs; the clock is around the presolve call only, with the stream
synchronised. The host executor is one thread and includes its copies of the problem from
and to the device. Two runs of commit `9456baafb` agree within 2% (run 4 is shown). The
reduced models are the same as in the assert build on all 240 (hash).

These are three rules, not a presolve: the figures say where this design spends time, not how
it compares with HiGHS or with the prototype.

| The 240 models, sum of the calls | Seconds |
|---|---|
| Device executor | 1.48 |
| Host executor (one thread) | 6.62 |
| Device: load | 0.007 |
| Device: detection | 0.556 |
| Device: commits | 0.067 |
| Device: output step | 0.850 |
| ... renumbering and dropping dead entries | 0.571 |
| ... column view (stable sort) | 0.173 |
| ... log and maps to the host | 0.038 |
| ... `problem_t`'s refresh of its derived tables | 0.067 |

| Nonzeros of the model | Models | Device, ms | Host, ms | Host / device |
|---|---|---|---|---|
| below 1e4 | 44 | 33 | 23 | 0.69 |
| 1e4 to 1e5 | 70 | 117 | 137 | 1.17 |
| 1e5 to 1e6 | 96 | 527 | 1,386 | 2.63 |
| 1e6 to 1e7 | 28 | 530 | 3,890 | 7.34 |
| above 1e7 (square41, square47) | 2 | 276 | 1,185 | 4.29 |

- The device run is faster on 166 of the 240 models. Per model it takes at least 0.54 ms
  (median 1.5 ms); the host run at least 0.36 ms (median 4.3 ms).
- Below 1e4 nonzeros the device call costs 0.76 ms on average and the host call 0.53 ms.
- square47 (27.3 million nonzeros, about 450 per row) takes 169 ms: 92 ms in two detection
  passes and 64 ms in the renumbering, which are loops with one thread per row at about 1.7 ns
  per entry. The column view takes 8 ms. A row loop with one thread per row is the slow form
  for long rows; counting and copying can run per entry without changing a result, the
  ordered sums cannot.
- Before commit `9456baafb` the output step rebuilt the name vectors on the host:
  neos-3402454-bohle (2.9 million rows, no reduction) took 58 ms, now 3.7 ms; the sum over
  the 240 was 1.66 s.

Files: `sweep_mip_240_release_pool_run{1,2}.txt` (before `9456baafb`),
`sweep_mip_240_release_pool_run{3,4}.txt` (at `9456baafb`).

## Findings

- A bug found by the first sweep and fixed with a unit test: a column with lower bound minus
  infinity passed the fixed-column test, because "infinity <= tolerance times infinity" is
  true.
- brazil3 as an LP without any presolve: cuOpt reports an optimum with objective 0 at a point
  with absolute primal infeasibility 0.82 (relative 9.9e-5; the norm of the right-hand sides
  is about 8,300). With cuOpt's default presolve the objective is 2.00004; with only the
  core's redundant-row rule (584 rows) it is 2.0001. The stopping rule of PDLP is relative to
  the norm of all sides. Not a presolve error; the sweep marks such a line `lp_equal=solver`.
- 60 of the 234 equal objectives come from solver points that miss a row of their own
  problem by more than 1e-3 (supportcase33: 11.6 relative). For those the equal objective is
  weak evidence.

## Files

- `sweep_mip_240_assert_build.txt`: the first MIP sweep, one line per model.
- `sweep_mip_240_known_points_assert_build.txt`: the MIP sweep with the known points.
- `sweep_lp_240_check20s_assert_build.txt`: the LP sweep with the solve check.

Times in these three files are from the assert build and include cuOpt's representation
checks in the output step. They are not for quoting.
