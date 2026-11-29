# Numerical defects of the Stage 1 engine: catalogue (2026-11-28, 23:20 CET)

Every model on which a review, a campaign or a check of 2026-11-27/28 showed that the engine
returns a result outside its tolerance (feasibility tolerance 1e-6), or loses an optimum or a
feasible value, or reports a wrong status. It is the input of the repair work for this class.
"Engine" below is the project branch `feat/gpu-presolve` at `897d43eb0` (the switches, simple
probing, the repaired parallel rows) unless an entry says otherwise. Since 2026-11-29 the branch
also has the skew limit of A6 and the oracle allowances of C (`9ef0e3e90`); on every other
entry the two engines agree. Nothing here was found on
a real instance: the 240 benchmark instances and the testbed pass the structure and crush check
with their stored points.

Model files: `models/` beside this file (copies of scratch files), or a path inside a commit.
Reports: `../stage1c_reports/`. History: `../HISTORY.md`, Entries 52, 54, 55, 58, 62, 64.

## The contract the repair is designed to (decided under amendment A14 of DESIGN.md)

The engine answers for the model within its tolerances, not for the last bit of each double.
A result is wrong when no reading of the model within the feasibility tolerance gives it.
"Infeasible" means beyond the tolerance (rules.hpp (a)). A coefficient that is only rounding of
what entered it is zero, and nothing may be fixed, bounded or implied on it. A postsolved point
of a feasible point of the reduced model violates no row and no bound of the model by more than
the tolerance, measured in the units of that row or bound.

## A. What a substitution leaves (the cause behind the lost optimum of the node campaign)

| Id | Model | What happens | Where it is |
|---|---|---|---|
| A1 | two_stage_b: x0 - 49 x1 = 0; x0 - x2 = 0; (-1 - 2^-17) x0 + 49 x1 + 2^-17 x2 - 2 x3 + 2 x4 = -2; x0, x2 integer in [-3, 0], cost 1 on x0 | The coefficients of x0 cancel in the model; the second substitution leaves -2^-53; the cancellation test compares with the last two terms only; a forcing row fixes x0 = 0. Optimum -3, engine 0. Default options, all engines since M1. | commit `28f44bbc6`: `gpu_presolve/results/stage1c/attack_extreme_seeds/part3/models/two_stage_b.txt` |
| A2 | decimal_c: x0 - x1 = 0; x0 - x2 = 0; -1.00001 x0 + x1 + 0.00001 x2 - 2 x3 + 2 x4 = -2 | As doubles the coefficients of x0 sum to -6.55e-17, as written to 0. Optimum -3 as written, engine 0. | same directory, `decimal_c.txt` |
| A3 | a_sub68: x0 + x1 = 3; x0 + (1 + 68 * 2^-53) x1 + 0.002 t <= 3.39999996; x1 integer in [-1e7, 1e7], t integer in [0, 300] | The coefficient -7.5e-15 is dropped as cancelled (rules_doubleton.cpp, tol.cancellation); over the range of the column it is 3.8e-5 in the units of t: t <= 199 where the model allows 200. | `.../attack_extreme_seeds/part2/models/a_sub68.txt` |
| A4 | reg1: 3 x0 - 2 x1 = -1; -3 x0 + 2 (1 + 2^-38) x1 + 2^-8 x2 = 1; x1 binary, x2 integer in [-1, 0] | The substitution leaves 7.28e-12 x1 + 2^-8 x2 = 5.55e-17; bound propagation makes x1 >= 7.6e-6 into x1 >= 1. Optimum -1, engine 4 only with the subtraction limit of commit `de07247da` (not merged); it is the reduced form of campaign seed 20000211590. | `.../attack_extreme_seeds/part5/models/reg1.txt` |
| A5 | campaign with skewed rows (generator options --skew, --skew-singletons of commit `28f44bbc6`) | 328 of 43.2 million results are wrong in exact arithmetic for the model the presolve got: 204 "infeasible" for a model with a point, 32 lost optima, all but one with the doubleton equations as the first wrong step; 82 at default options. Seeds 20000361780, 9000001738 with exact traces. Measured again on 2026-11-29 (review of the switch table, 13.5 million release models with the skew options at the default options): 2,620 oracle failures, 68 of them wrong for the model the presolve got. `parallel_drift_share` 0 adds 19 wrong results on the same seeds (the rows that the parallel rows then leave go to the doubleton equations; model reg1 loses its optimum), which is why 0 is not in the option draw; the same 19 fail at the defaults when the parallel rows are off, which option variants 4 and 5 do on some seeds. | `.../attack_extreme_seeds/part5/`; `gpu_presolve/results/stage1c/campaign/s1c_switch_table_attack/skew.*.txt` |
| A6 | the lost optimum of the node campaign: profile huge_parallel, seed 1000213883241, --columns | A bound moved outward by the error bound of an activity that holds a term of 9e19; a strengthened coefficient 4/3 + 3.7e-12; two rows parallel within tol.zero merged into an equation; a kept coefficient 5.55e-12; a forcing row. Optimum -10, engine -8. The path is closed by `3b535f870` (limit parallel_skew_units = 64; on the project branch since `9ef0e3e90`, 2026-11-29); the cause is A1 to A4. | `models/triage/`, report `m2/triage_extreme_seeds.json` |
| A7 | a_side60, a_sub60 | A pair of parallel rows skewed by 60 units, below the limit: an integer bound of 402,653,184 becomes 402,653,183 (a_side60); a subtraction leaves t <= 199 for 200 (a_sub60). The exposure is units * 2^-53 * an integer bound above 1e-6 next to a small coefficient. | `.../attack_extreme_seeds/part2/models/` |

## B. A tolerance taken in the wrong units, or twice

| Id | Model | What happens | Where it is |
|---|---|---|---|
| B1 | alias bound transfer: r in [-1, 1], c1 in [5e-3, 1], c2 in [-1, 0]; 1e4 r - c1 = 0; r - c2 = 0 (infeasible in exact terms by 5e-7) | The transfer of bounds to the root tests a crossing in the units of the root; with the large row second the result is reduced_to_empty with a row violation of 0.005. | `models/plan_check/t_alias.cpp` |
| B2 | integer singleton row: 1e4 x >= 20000.004, x integer in [0, 10] | The bound 2.0000004 is rounded to 2 (tolerance in column units) and the row is deleted: row violation 0.004; the exact answer is 3. Generated models reach it only with the tool option `--probing-wide` (coefficients and sides of 1e7; no part of a campaign, AS-399): at the default options 174 oracle failures in 13.5 million models, 133 of them wrong by an exact judgement (review of the switch table, 2026-11-29: `gpu_presolve/results/stage1c/campaign/s1c_switch_table_attack/wide.defaults.txt`; mostly an infeasible model returned with an optimum). Whether all 133 are this entry is not shown. | `models/plan_check/t_int.cpp` |
| B3 | parallel rows: x + y <= 5; 1e6 x + 1e6 y >= 5e6 + 0.4 | The crossing is tested in the units of the kept row: reduced_to_empty with a row violation of 0.4. Repaired by the parallel-row repair (`ff6af6000`, in the engine): the larger row is kept, a merge takes at most 0.9 of the tolerance. Kept here as the pattern. | `models/plan_check/t_alias.cpp` |
| B4 | chain model of the switches review: x + 1000 y + w = 500; y + 0.5 z + 0.5 v = 1; y in [1.5e-7, 1], x in [-501, 499.99985] | The band of the implied-bound test (about 2e-7) times the growth limit of the free singleton column (1000): the only reduced point postsolves to x = 500, 1.5e-4 above its bound. No check sees it. | `models/switches_review/band_chain.txt`, register AS-353 |
| B5 | doubleton substitution into a row with sides of 5e10 and 9e10 | With the larger parallel row kept, a pair that the parallel rows now leave is taken by the doubleton substitution, which reports two models infeasible that have a point within half the tolerance. | report `m2/attack_parallel_rows.json`, wrong_results item 8; `models/parallel_rows/dbl_*.txt` |
| B6 | stack_c: 2 p + x1 + x2 = 2 and 2 p + x1 + x2 >= 2 + 8e-7; x1 in [0, 1 - 9.5e-7] | The parallel rows close the pair (8e-7), simple probing takes the kept row with its gap (9.5e-7): a point 1.75e-6 off. A guard for this path alone is on branch `review-stage1c-m2-merged` (`fe29e2b87`, option probing_kept_row_gaps), not merged. The default share of 0.9 has the class for crossings up to 0.9 of the tolerance; `parallel_tolerance_share` 0.95 has it up to 0.95 (models share_stack_91 to 94: 1.87e-6 off where the default leaves the pair, 9.2e-7 off), which is why 0.95 is not in the option draw. | commit `fcf572dae`: `gpu_presolve/results/bench240/s1c_m2_merged_attack/models/stack_c.txt`; `gpu_presolve/results/stage1c/campaign/s1c_switch_table_attack/models/` |
| B7 | stack_a: the same without costs on x1, x2 | Every engine since M1 is off by 1.75e-6: the closing of two parallel rows plus the tolerance a later rule (tightening of the side, the zero-cost singleton column) takes on the kept row. | same directory |
| B8 | both_800068: 8 x1 >= 2.4e-6; -4.5 x0 + 1.5 x1 + x4 = 0; x0, x1 binary, x4 in [2e-7, 3] | The rounding of an integer bound of a singleton row plus the gap of simple probing: a row 2.4e-6 off. New with simple probing. | same directory |
| B9 | edge_5475757 and five tiny models of the merge attack's exact judge | Points off by 1.0e-6 to 2.55e-6 with all rules on; one traced to the base engine without simple probing. | `models/parallel_rows/edge_5475757.txt`; report `m2/attack_merge.json` |
| B10 | campaign seed 163040003575 (profile parallel_scale, --switches --probing --singletons, variant 5) | A doubleton alias with the offset -26/3 leaves a side of -1.78e-9 in a row of scale 1,000,003 while the row rules are off: "infeasible" for an optimal model. Two more seeds of the pattern (2026-11-29): 171201584049 (profile parallel_scale, --switches --columns, variant 9: the alias x0 = -(2/3) x3 - 17/3 leaves the row 1.776e-9 <= -999999 x6, which is 999999 * 2^-49 where the exact row has 0; here the row rules are on and the presolve ends after one round; with two rounds or the default options the model reduces to empty and passes; it fails the same way without --switches), and 7000069906455 from the node campaign `m2c1` (variant 5, 1 failure in 3.0 billion models; alias offset 26/3, scale 1,000,003; its triage is `stage1c_reports/m2/triage_m2c1_seed.json` when it is back). | report `m2/attack_merge.json`; `gpu_presolve/results/stage1c/campaign/s1c_switch_table_mac/seed_171201584049/` |
| B11 | scale_range_2p36: 2^26 p + 2^-10 x + 2^-26 y1 + 2^-29 y2 = 2^25, x in [-(2^35 - 2^-18), 2^35 - 2^-16] | Only with the option `alias_scale_limit` above about 1e10 (default 1e6; the option draw goes up to 1e8): the scale of a probing alias is the range of its column, one rounded difference of two bounds, and no other test bounds it (the size test of the offset bounds a bound times a coefficient). The range rounds up by 2^-18 and the alias puts x 3.8e-6 below its lower bound; 1.2e-4 with bounds of 2^40. The option has no range in `choices_in_range`. With `--probing-wide` the value inf adds 8 wrong results in 13.5 million generated models (seed 330000026116: optimum 9,999,983 becomes -26). | test `switch_table_alias_scale_without_a_limit`; `gpu_presolve/results/stage1c/campaign/s1c_switch_table_attack/models/scale_range_2p36`, `scale_range_2p41` |

## C. The engine inside its rule, the checker finer than the rule (repaired in the oracle by `d11c511b2`, on the project branch since `9ef0e3e90`; engine remedies named)

| Id | What | Engine remedy that would make the allowance unnecessary |
|---|---|---|
| C1 | An optimum off by 1.1e-9 to 2.2e-9: a bound moved outward by the error bound of an activity that counts the column's own huge term (1e19 to 1e22), times a cost. 8 seeds of the first node campaign, 5 of the second. | Sum the rest of the row again when the column's own term is the largest of the activity (taken 0 times on the 257 dump files; makes the seeds exact; removes the source of A6's 25,000 units). |
| C2 | A reduced objective offset next to 1e19 to 1e22 that one double cannot hold: a crushed point has a higher objective. 11 seeds of the first campaign, 6 of the second, and two generated models of the attack on the structure-check triage (seeds 5300006477578 and 5300002070458, forcing columns forced on, option variant 8: offsets -4e20 - 13 and -2e20 - 12; judged in rational arithmetic, `models/huge_knob/`). The state holds the offset exactly as a compensated pair; the loss is in handing it over as one double. | Return the low part of the state's compensated offset with the result. |

## D. Closed as a defect of the check; one question on the undo stays (2026-11-29)

| Id | What |
|---|---|
| D1 | Two results of the option campaign that only the structure check failed, both with singleton_cols_early (default off): seeds 2000233967891 (profile parallel) and 2000296343710 (profile open_ends), --columns. Triage and an independent attack agree (reports `m2/triage_early_phase.json`, `m2/attack_early_phase.json`): false alarms of the check, and the same alarm exists at the default options (1 in 100.8 million generated models with forcing columns forced on). Row tightening divides an integer row by 3 while entries of fixed columns are still in it; the side less the stored fixed terms is -2^-54 or -2^-53 where the exact row has 0; an integer forcing column is saved with that row; the undo reads the saved row as stored and gives floor(-2^-54 + band) = -1, the check's second computation sums the composed row and gives 0. Both values are feasible with the same objective. The check is repaired (`f45394ad4` on the project branch: the value of the undo stands when it is the value of the rule on the saved rows to the last bit and lies in the window of the rounding of both computations). No engine change. |
| D2 | What stays, for the repair work and the owner: at such a residue side the undo of an integer forcing column stops one unit before the largest value its row allows. Feasible, same objective, also at the default options (15,773 of 100.8 million generated models with forcing columns forced on have such a record; the 240 have none among 112 integer forcing records). The clean places for a change: round the saved side of an integral row with the feasibility tolerance when the row is saved, or store the size of the fixed terms with the row and let it enter the band. Either changes postsolved points and stacks, no reduced model. It is the same root as class A: a residue of the engine's own arithmetic read as exact. |

## What is known about cost

- The limit of 64 units on skewed pairs (A6), the guard of B6 and the strict slack of simple
  probing change no instance of the 240 benchmark dumps and the 17 local dumps.
- On the 240 and the 17 local dumps no row taken by simple probing has a gap (25,771 and 5,216
  rows), and the guards of the singleton-column rules refuse nothing.
- The parallel-row repair costs 9 merges on rocII-5-11 (3 rows, 15 nonzeros).
- No dump file has a finite bound of 1e15 or more; two have one of 1e12 or more (mas74, mas76).
