# Presolve core, step 4: results

Date: 2026-12-14. Branch `gpu-presolve-core` on the fork, commit `7f007ee6c` (the step), on
upstream main `4ad8fb442`. Plan: ../../PLAN.md, section 7. Earlier steps: ../step1, ../step2,
../step3.

## What step 4 is

The dual postsolve for LP: from the primal solution, the row duals and the reduced costs of
the reduced LP to those of the original LP.

- It is an option (`dual_postsolve`, off for MIP). With it the log keeps, for every column
  that leaves (fixed, substituted), its cost and its entries in the rows alive at that moment,
  in an arena that doubles when it is full; for a singleton row the bounds the row gave to
  its column and the column's bounds after the commit; for a substitution the bounds x gave
  to y and the bounds of y after the rebuild.
- `postsolve_t::restore(x, y, d)` undoes the layers in reverse. The convention is a
  minimisation with d = c - A^T y.
  - A removed column gets its reduced cost from its saved cost and entries.
  - A singleton row takes the reduced cost of its column when the bound that the reduced
    cost points at is the bound this row set.
  - A substituted column gets reduced cost 0 through the dual of its equation, unless the
    reduced cost of its target points at a bound that came from the substituted column;
    then the equation's dual clears the target's reduced cost.
  - The two columns of a merge share the reduced cost of the merged column.
- It runs on the host. The device version, layer by layer, is not built.

## Checks

Setup as before: node 6u1g-0013, the 240 MIPLIB benchmark models as LPs, cuOpt's `solve_lp`
with its presolver set to none and 20 s per solve, assert build. The measure is how far a
primal and dual point is from the optimality conditions: the largest miss of d = c - A^T y,
and the complementarity gap (the sum over rows and columns of dual value times distance
from the side or bound the sign of the dual points at). Both are computed for the solver's
point on the reduced LP and for the restored point on the original LP.

| Check | Result |
|---|---|
| Unit tests (16, both executors) | all pass; four have duals computed by hand |
| Restored duals no worse than the solver's own point (identity and gap within 10 times plus 1e-6) | 239 of 240; 1 skipped (reduced LP not solved); 0 fail |
| ... gap equal to the reduced one within 1e-6 relative | 238 of 239 |
| ... models whose log has singleton rows, fixed columns, substitutions or merges | 152 (79 with substitutions, 55 with merges) |
| Largest growth of the gap | cost266-UUE: 2.67e-9 against 2.51e-9 |
| LP objective, restored primal solution, host against device | unchanged from step 3: 234 equal and 0 different; 239 pass; 240 equal |
| MIP sweep with the known points (dual information off) | unchanged: 240 equal on host and device, 749 of 749 points |
| Sign of cuOpt's row duals | the convention above on 238 of 239; on 1 model the duals fit both signs |

## Cost (release build, the 240 as LP, sum of the calls)

| | Dual information off | On |
|---|---|---|
| Device executor, s | 3.670 | 3.755 |
| Host executor, s | 19.8 | 20.3 |
| Entries kept in the arena | 0 | 30,836,272 (20.4% of the original nonzeros) |

The reduced models are the same with and without it (hash on 240). As MIP the time is as
in step 3 (3.66 s).

## Findings

- Which record a reduced cost belongs to must be an exact comparison of stored numbers:
  "this row set the bound of its column in its commit", "this bound of y came from x". My
  first rule asked whether the variable sits at the bound within a tolerance. A solver's
  point is not exactly at its bounds, and on bab2 that rule left reduced costs on the wrong
  side: the complementarity gap was 21.7 for the restored point against 0.98 for the
  solver's own. With the exact rule it is 0.98 for both.
- The stored bounds must be the numbers the kernel computed. The postsolve is compiled into
  another binary with other floating-point flags; recomputing a bound there could differ in
  the last bit and miss an exact comparison.
- Two substitutions into the same target are not independent for the duals: the second
  sees the reduced cost the first left on the target. The host version processes them in
  record order. A device version has to group the records of one target.
- The arena holds as many entries as the removed columns had. For square47 that is 18.8
  million entries, which the output step moves to the host.

## Not in step 4

- A basis (plan, section 6).
- The dual postsolve on the device.
- Duals for the MIP rules that round bounds: a rounded bound belongs to no row.

## Files

- `sweep_lp_240_check20s_dual_assert_build.txt`: the LP sweep with the dual check.
- `sweep_mip_240_known_points_assert_build.txt`: the MIP sweep at this commit.
- `sweep_240_release_pool_{lp_dual0,lp_dual1,mip}.txt`: the timed runs.
