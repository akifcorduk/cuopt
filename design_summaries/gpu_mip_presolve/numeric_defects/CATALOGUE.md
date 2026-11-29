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
| A8 | the lost optimum of node campaign `m2c1`: profile binary, seed 7000272996995, --columns (variant 5). Row 0: 4 x0 + 4 x1 - 4 x3 <= 0; row 1: -x1 - 4 x2 + 3 x3 + 4 x4 = -2; x0, x1, x2, x4 binary; x3 continuous in (-inf, 3e19]; cost 2 x0 - x1 + 4 x2. Smallest form: `min3` (2 rows, 3 columns) | Optimum 3, engine 4. Needs the row rules off (option variants 4 and 5) or a work budget of 0 for them; at the default options it passes in all 240 row and column orders. The chain: the bound 3e19 of x3 becomes 1, and the maximum activity of row 1 keeps max_term 9e19 for a term the sum no longer holds; bound propagation, the one reader that does not sum a row again before its test, moves x3 >= 2/3 outward by the error bound of that stale term (4.07e-12); coefficient strengthening puts it into the coefficient 4/3 + 1.63e-11; the doubleton substitution x3 = x1/3 + 2/3 leaves 1.6271650693511219e-11 x1 <= 1.6271428648906294e-11, two doubles 2^-52 apart where the exact row has equal numbers; bound propagation reads x1 <= 0.99998635 and rounds it in column units to x1 <= 0. The point is cut by a bound implied from a difference that is rounding only. The source is A6's and the reader A4's; no parallel rows take part, so the skew limit does not act. The exact judge calls the result "tol" (the lost point has slack 0 on row 0, so the model with row 0 moved inward by any amount has the optimum 4); in the exact and in the relaxed reading the optimum is lost. The structure check does not see it. Closed on prototypes by the high-precision map in the coefficient and in the side shift together (M2 of the repair; each alone fails); M1 does not close it (F12 does not fire: the column's own term is 3, the 9e19 is history). **M2 does not close the class**: with 7 in place of 4 in the inequality the difference comes from the rounding of coefficient strengthening, which M4 books (33 of 59 models of a 2 by 2 family stay wrong after M2; one, a = 8.8 with m = 8, stays wrong on every prototype). Without a huge bound the models are right today only by tol.cancellation, which M2 retires. A second generated model: seed 4410019694754 of the checker's own search (-5 for -7). Rate: 1 in 1.5 billion (node); 0 in 40 million with the flags of the run, and 0 in 40 million with the row rules off on every seed (Mac). | `models/a8_m2c1/` (triage and verify: models, traces, sweeps); report `stage1c_reports/m2/triage_m2c1_columns_seeds.json` |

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
| B10 | campaign seed 163040003575 (profile parallel_scale, --switches --probing --singletons, variant 5) | A doubleton alias with the offset -26/3 leaves a side of -1.78e-9 in a row of scale 1,000,003 while the row rules are off: "infeasible" for an optimal model. Two more seeds of the pattern (2026-11-29): 171201584049 (profile parallel_scale, --switches --columns, variant 9: the alias x0 = -(2/3) x3 - 17/3 leaves the row 1.776e-9 <= -999999 x6, which is 999999 * 2^-49 where the exact row has 0; here the row rules are on and the presolve ends after one round; with two rounds or the default options the model reduces to empty and passes; it fails the same way without --switches), and 7000069906455 from the node campaign `m2c1` (variant 5; alias offset 26/3, scale 1,000,003). Triage of that seed with an independent check (`stage1c_reports/m2/triage_m2c1_seed.json`, files in `models/b10_m2c1/`): the same mechanism. The alias x1 = fl(-11/3) x4 + fl(26/3) has an offset 2^-49/3 below 26/3; the side shift writes -14000042 + 2^-29 into the row of factor 1,000,003; propagation empties the row and, the row rules being off, the row 0 >= 2^-29 stays. The residue is the row factor times 2^-49: 1.86e-9 here, 1/537 of the tolerance, beyond the 1e-9 the oracle allows; a solver at 1e-6 accepts the reduced model and gets the optimum. It needs the row rules off (variant 5) and the equation with side 26 before the one with side 27 (12 of 24 row orders); at the default options it passes. **At the default options the same model with a row factor from 7e8 on is reported infeasible** (the residue passes 1e-6; the chain of B5; the generator stops at 2^20, so no campaign draws it). With the row rules off and the factor 1e9 the minimal model ends with a reduced row 0 >= 1 (row tightening rounds a side of 1e9 + 1.79e-6 up by a whole unit; not traced). Three ways into the class: the offset of the alias (this seed, 163040003575, 9100027299655), its scale (8200053763836), a child fixed at the rounded image of a fixed root (8200038275735, `alias_apply.hpp` 222-226; fails at its own campaign options). What closes it, measured on prototypes: the side shift with the low part of the offset (the exact prototype's bit 128, milestone M2 of the repair design) closes the offset path; the empty-row rule at extraction whatever the switches are (M6) closes the seeds whose residue row is empty; both together pass all four campaign-option failures; neither alone does, and the child at a fixed root's image needs the high-precision map in that branch as well. Rate at campaign options in profile parallel_scale: 1 in 100 million (node), 1 in 30 million and 0 in 36 million (two Mac samples). Seed 7000268437029 of the same campaign (variant 9) is the sub-form of 171201584049 (triage and check, `stage1c_reports/m2/triage_m2c1_columns_seeds.json`, files `models/b10_m2c1_columns/`): every family on, the presolve ended after one round; alias x0 = -(1/3) x5 + 37/3, residue side -1000003 * 2^-49; it fails for half of the column orders and for every row order, and it passes when no rebuild lies between the phases (the fixed term then still sits in the side and the residue is lost in one rounding). At the default options the model is reported infeasible from a row factor of 562,949,954 on. At such factors no double point meets the row within 1e-6 in its units: with the repaired shift the engine ends reduced_to_empty and the campaign's oracle then fails the postsolved point, so the status there is a question of the verdict policy (M5), not of M2. One more seed of the pattern at the plain campaign options: 5550001336895 (1 in 30 million, Mac). Four more seeds of the pattern from node campaign `m2c2` (2026-11-29, profile parallel_scale): 7100015400985 (plain, variant 5; needs the parallel rows off besides the row rules), 7100127812169 (--singletons, variant 9; needs max_cascade_passes 1 besides max_rounds 1), 7100541412075 and 7100548915655 (--columns, variant 5). An attempt to refute the class for them failed: in each, one doubleton alias with a non-integer offset (28/3, 25/3, 29/3, -26/3) leaves a side of exactly factor * 2^-49, no second defect stands behind the residue (the bounds of 1e20 and -3e19 of two of the models take no part), and all four pass at the default options. One size is new: on the model of 7100548915655 the third way (a child fixed at the rounded image of a fixed root) leaves 2 * factor * 2^-49. Seen and not traced by the checker of B13: at the **default options** the doubleton map gives optimum errors of about 1.4e-9 on integer data with sides of 7e6 to 2.4e7 (8 of 70,544 and 2 of 70,404 attack models; `models/m2c2/verify/models/v_side_default_doubleton_E22_1527.txt`: 1.0000000014083064 for 1); they pass with the doubleton equations off. M2 of the repair takes this model as a test and runs that attack family. | report `m2/attack_merge.json`; `gpu_presolve/results/stage1c/campaign/s1c_switch_table_mac/seed_171201584049/`; `models/m2c2/b10_check/`, report `m2/triage_m2c2_seeds.json` |
| B11 | scale_range_2p36: 2^26 p + 2^-10 x + 2^-26 y1 + 2^-29 y2 = 2^25, x in [-(2^35 - 2^-18), 2^35 - 2^-16] | Only with the option `alias_scale_limit` above about 1e10 (default 1e6; the option draw goes up to 1e8): the scale of a probing alias is the range of its column, one rounded difference of two bounds, and no other test bounds it (the size test of the offset bounds a bound times a coefficient). The range rounds up by 2^-18 and the alias puts x 3.8e-6 below its lower bound; 1.2e-4 with bounds of 2^40. The option has no range in `choices_in_range`. With `--probing-wide` the value inf adds 8 wrong results in 13.5 million generated models (seed 330000026116: optimum 9,999,983 becomes -26). | test `switch_table_alias_scale_without_a_limit`; `gpu_presolve/results/stage1c/campaign/s1c_switch_table_attack/models/scale_range_2p36`, `scale_range_2p41` |
| B12 | x0 = -3e19 with cost 3; x1 integer >= -3e19 with cost -3; y binary; x3 = 2 with cost -5; one row x1 + 3e19 y <= -3e19 | **At the default options**, found by the review of S0 of the repair (2026-11-29); also on `897d43eb0`. The singleton row of an integer column moves the bound outward by 4 rounding units of its size (`bound_rounding_units`, `rules_rows.cpp` singleton_row), which at 3e19 are three doubles (12288); the floor cuts nothing where every double is an integer; the row is deleted and dual fixing takes the column there. Result: reduced_to_empty with a point 12288 beyond the row and the optimum -36874 for -10 (wrong in 8 of 10 option sets). The campaign's oracle fails it; 5.4 billion campaign models did not draw it (the generator has no integer column with a bound of 3e19 in a row with a binary of that coefficient). No dump file has a finite bound of 1e15 or more. Decided under A14: a defect to repair in M1 of the repair (the row stays when the rounding of its term exceeds a share of the tolerance, F3 of the design); a hand repair of that form turns its test green together with B2 and B8. | pending test `numeric_B2_singleton_row_integer_bound_of_3e19` (M1); `gpu_presolve/tools/numeric/models/tests/B2_singleton_row_bound_3e19.txt` |
| B13 | min_3col: r0 = 524288 * (-3 x0 + 2 x1 - 3 x2 = -24), r1 = 999999 * (3 x0 - 2 x1 = 24), x0 free, x1 integer in [0, 2], x2 integer in [-1, 0] (campaign `m2c2` seed 7100182910335, profile parallel_scale, --singletons --switches, variant 5). At the **default options**: T: 2 x0 + 2 x1 + 0.999 x2 + 0.999 x3 = 2e7; E: 3 x0 + 3 x1 = 3e7; x0 free, x1 integer in [0, 1], x2, x3 integer in [-1, 1] | The parallel rows subtract an equation from a row whose core is an exact multiple of it (rules.hpp (e); `rules_parallel_rows.cpp` subtract). The core entries go, rightly. The side is shifted by fl(f) * rhs with the factor f = target.first / equation.first as one rounded double, so where the exact side is 0 the row keeps -(fl(f) - f) * rhs: -1.21e-9 on the seed. No alias takes part; it is 0 when f is a double, and at most 2^-53 * abs(f * rhs), below 1.11e-8, because the step is refused for sizes above 1e8. It fails in every row and column order. **What the residue does.** (1) Returned as it is while nothing rounds the row (the row rules off; max_rounds 1; a work budget of 0): the reduced model is infeasible in exact terms and beyond the oracle's 1e-9; that is the campaign seed. (2) **At the default options, every family on:** row tightening scales the kept row by up to 1000 to make its coefficients integral and rounds the side with 1e-6 in the scaled row, so a residue above 1e-6 / scale moves an integer side by a whole unit: the presolve reports **infeasible for a feasible model** (the second model above, 2 rows and 4 columns; from sides of 1.82e7 / 2.73e7 on; exact judge WRONG; confirmed by me on the tip build) or **loses an optimum** (`v_default_min_lost`: 0 for -1). (3) At the default options on all-integer data the singleton columns take the kept row as a pivot row before the row rules see it: an optimum of -2.0000000025724418 for -2, which the campaign's oracle fails (`v_default_obj_A2_13885`). In an attack family built for it 657 + 196 of 70,678 models are wrong at the defaults, 0 with an exact shift. The campaign did not draw the default-option forms: `--singletons` scales the singleton coefficients with the row, which keeps residue / coefficient below 4e-15. Rate at the failing options of the seed: 0 in 80 million and 0 in 30 million models; the residue itself is common (72,000 nonzero sides per 6 million models), all below 1e-9 but in pairs such as 524288 with 999999. No rule of the repair design and none of its prototypes covers the factor of a subtraction (4.10 books the drift of the cores, which is 0 here; F9 is the alias batch). **Repair, decided under A14 (HISTORY Entry 84), step M1c:** the shift is computed from the exact quotient, product first (rhs * target.first / equation.first with the remainder, carried as a pair): the kept side is the exact side rounded once on 14,675 of 14,675 sides, every model above turns right, the 873 catalogue and 462 critics results and 6 million generated models are unchanged. Rejected on measurement: the factor as a pair (leaves residues up to 4e-25), zero by rounding (leaves every residue whose exact side is not 0, and most default-option failures), the empty-row rule at extraction with or without singleton rows (does not touch the default-option failures and turns seven judged results from exact to WRONG). | report `../stage1c_reports/m2/triage_m2c2_seeds.json`; `models/m2c2/triage/` (chain in rationals `exact_trace.py`, hand patch `proto/hand.diff`), `models/m2c2/verify/` (the default-option models `models/v_default_*.txt`, the attack `vattack.py`, the formula check `vformula.py`); results `gpu_presolve/results/stage1c/campaign/s1c_sw_m2c2/` |
| B14 | H_b4_a3_up: an integer column with a bound of 2^53 + 2 and a coefficient of 1e5 in a singleton row (family H of the review of M1 of the repair, 2026-11-29) | With `singleton_rounding` = row (M1 of the repair) the singleton row stays next to its bound, because its term cannot be rounded within 0.1 of the tolerance. Row tightening then scales the kept row and rounds the scaled side by one double: 1e5 x <= 9.007199254740994e20 becomes x <= 9007199254740996, 137856 off in the units of the row. The base, which deletes the row, is 337856 off. 8 results of the family at the default options. The rounding of a scaled side is F11 of the repair design: milestone M4. | branch `numeric-m1m3`: `gpu_presolve/results/numeric/m1/review/models/H_b4_a3_up.txt` |
| B15 | B4_band_chain_2p26: 2^-9 x + y + w = 2^26 + 1/2; y + 0.5 z + 0.5 v = 2^26 + 1; y >= 2^26 + 2^-24; x <= 256 - 2^-15. UB1_band_chain_behind_an_alias: c = -2^23 p with c in [-2^20, 0]; 2^-9 p + y + w = 1 + 2^-12 + 2^-50; y + 2^-14 z + 2^-14 v = 1 + 2^-13; y >= 1 + 2^-50 | **At the default options, in the base and with the band of rounding alike** (review of M3 of the repair, 2026-11-29). The band of rounding of an implied bound (eight rounding units of the bound, which are four units in the last place at a power of two) times the growth of the chain (512) and, in the second model, the scale of an alias behind the column (2^23). Exact optimum -1; the engines return -2 with x = 256, which is 3.05e-5 above its bound, and with c 3.8e-6 beyond its bound. The first chain is within the tolerance up to a bound of 2^21 (9.5e-7) and WRONG from 2^23 on (2.9e-6). One unit in the last place gives 2.2e-6 at a growth of 1000 and a scale of 1e7, so no band above zero closes the class; what limits the product is not designed. Section 2.1 of the repair design ("a bound is never relaxed beyond its own rounding") does not hold for a column that is restored as a difference of larger terms. Two pending tests, labelled M4 by the reviewer; the label is a proposal. | branch `numeric-m1m3`: `gpu_presolve/tools/numeric/models/tests/B4_band_chain_2p26.txt`, `UB1_band_chain_behind_an_alias.txt` |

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

## Updates from milestones M1 and M3 of the repair and from their merge (2026-11-29)

Branch `numeric-m1m3` (`15ae1c320`, local; base `2f83cdca4`); the five reports of the
workflow are `../stage1c_reports/numeric/m1_m3_workflow.json`; every figure with its set is
in `gpu_presolve/results/numeric/m1m3/README.txt` on that branch. Model files named here
are on that branch until it is merged. "The band" is the switch `implied_band` of M3; its
default is held at today's position (decision in `design/REPAIR_DESIGN.md`, Additions).

- **The catalogue under the judge** (873 results; measured by the merge): base 517 exact,
  206 tol, 150 WRONG; all four switches in the new position 629, 136, 108. At the default
  options 44, 23, 16 against 58, 14, 11. M1 alone: 628, 128, 117. Two results go from
  exact to WRONG, both of M1: A6 lost_head and lost_head_b with the row rules off.
- **Closed by M1** (each by a test that a named wrong engine fails): B2, B8, B12, X3, the
  A5 seeds 20000361780 and 9000001738, A6 lost_head, probe2, and 12 of the 13 seeds of C1.
  The 13th C1 seed stays 2.2e-9 off; it is the stale largest term of step M1b. B12 has a
  mirror with a lower bound (`gpu_presolve/tools/numeric/models/tests/B2_singleton_row_lower_bound_3e19.txt`:
  optimum -10, -36874 with `singleton_rounding` at column).
- **B2, at exactly the tolerance** (review of M1; the base has the same edge): 1e6 x >=
  2000000.0000010002 with x integer in [0, 10] gives x >= 2 and leaves the row 1.00024e-6
  off (`gpu_presolve/results/numeric/m1/review/models/S_a10_at_up_low_in.txt`). The slack
  feas / |a| is taken from the rounded quotient, so the take is the tolerance plus up to two
  rounding units of the term. Not repaired; a point for M4 (the account subtracts the
  error).
- **B4** is closed by the band of rounding only while bound times growth times alias scale
  stays below about 1e9: see B15. At the default options B4 stays as it is while the band is
  held.
- **B10, one more form** (M1's new position, the row rules off): A6 lost_head and
  lost_head_b end with a row without an entry, 1.9539925233402755e-14 <= 0 <= the same,
  next to the right objective offset -10. The judge reads the reduced model exactly and
  calls it WRONG. Pending tests for M6 (the empty-row rule at extraction).
- **A4, new model, only with the band at rounding** (review of M3, gprs_fuzz --skew
  --columns, profile parallel_equations, seed 7701400149608;
  `gpu_presolve/tools/numeric/models/tests/A4_skew_columns_7701400149608.txt`): 2 x0 - 3 x2
  + 3 x3 + x4 = -1 next to 2 (1 + 2^-36) x0 - 3 x2 = -1, binaries x0, x3, x4, x2 <= 1; exact
  optimum -16/3. The base gives -16/3; with the band at rounding the engine gives -4 at the
  default options (M3 alone and M1 with M3), and an infeasible reduced model with the row
  rules off. The mechanism (a residue side of -2^-54 read as exact once the free singleton
  column no longer takes the row) is read from the row and the off-family results, not
  traced step by step. `judge.py` calls the point "tol" (its witness reading); the campaign's
  oracle and its exact judge call the optimum lost. Pending test for M2.
- **A5, with the band at rounding** (the merge, 3,000,015 models per flag set, seeds from
  9200000000000). Oracle failures base | M1 | M3 | merged: --skew 115 | 92 | 127 | 101;
  --skew-singletons 1,181 | 806 | 1,186 | 810; --skew-kept 77 | 54 | 78 | 55; --probing-wide
  50 | 4 | 50 | 4; --skew --columns 201 | 154 | 314 | 236. Wrong by the exact judgement:
  --skew 2 | 0 | 4 | 0; --skew-singletons 34 | 5 | 35 | 6; --skew-kept 11 | 3 | 11 | 3;
  --probing-wide 46 | 0 | 46 | 0; --skew --columns 8 | 0 | 17 | 0. 97 seeds fail on the merged
  engine and not in the base (9, 4, 1, 0, 83); all of them fail on M3 alone and none on M1
  alone. One is wrong by the exact judgement and right in the base: --skew-singletons,
  profile huge_parallel, seed 9200500011310. The base and M1 alone give the optimum -608,
  M3 alone reports "infeasible", the merged engine returns a reduced model with -605:
  `column_crossing` = row_judges turns the crossing into a written bound, so a wrong verdict
  that a solver sees became a lost optimum that it does not see
  (`gpu_presolve/tools/numeric/models/tests/A5_skew_huge_parallel_9200500011310.txt`,
  pending for M2). The model of seed 4300500178824 (huge_equations) is wrong with the band
  at rounding when the row rules or bound propagation are off, and right in the base and on
  M1 alone (two pending tests for M2). The review of M3 on its own seeds (from
  7701400000000): --skew --columns wrong by the exact judgement 12 | 20 in 3,000,000 models,
  base | M3.
- **The alias transfer rounds in column units at the default options** (class S1 of the
  repair design; review of M1, planted seed 3002 model 17464,
  `gpu_presolve/results/numeric/m1/review/models/m_3002_17464.txt`): the bound x0 <= -3e-10
  of a deleted row with the coefficient 1000 goes through the doubleton alias x0 = 3e-7 - x3
  to the integer root and is rounded in the units of the column. The base says "infeasible",
  which is wrong (a point within 9e-7 exists); M1 returns reduced_to_empty with a row
  3.003e-4 off, and the structure check is not silent. A test for the verified transfer of
  M2.
- **Verdicts** (M5, not built). With M1 a wrong "infeasible" at the default options appears
  about once in 240,000 plain planted models (once in 100,000 on the S0 seeds): the model is
  infeasible in exact terms, has a point with every row within 1e-6 and every bound exact,
  and the base handed on a reduced model. Traced on two models (review seed 3009 model 4873,
  seed 23 model 14097): M1 gives the bound the singleton row asks for, and the integer
  rounding of bound propagation in column units (`propagation_rounding` = column, kept by
  decision 5) then empties the box; with that bound written into the model the base reports
  the same. 12 of 13 such results on the reviewer's seeds are "hard" in the judge's reading;
  the implementer's report called them soft, which its own tables do not support.

## Updates from step M1c of the repair (2026-11-29)

Branch `review-numeric-m1c` (`418f61c5a`, on the fork; the implementer's tip `43a45e3db`
plus seven commits of its attacker; base `d2e49ffc3`, the engine of `2f83cdca4`). The three
reports (implementer, attacker, independent merge check) are
`../stage1c_reports/numeric/m1c.json`; the tables are under
`gpu_presolve/results/numeric/m1c/` and `.../m1c/review/` on that branch, model files
under `gpu_presolve/tools/numeric/models/tests/`. All figures are the reports' own
measurements on the Mac (read by me, not rerun), unless a line says otherwise.

- **B13 is repaired at the default options** by the option `subtraction_shift` (exact |
  factor; default exact; today's engine is `factor`, pinned value
  `subtraction_shift_factor`). In the exact position the sides of the target move by
  rhs * target.first / equation.first, carried as a pair of doubles into each finite side
  with one rounding. Where that quotient is a double the kept side is the exact side
  rounded once (proven); elsewhere the pair is within 2^-104 (1 + 2^-50) of the quotient
  (with a pair right-hand side within 2^-103). The 13 B13 models of the implementer, 148
  results: factor 57 exact / 48 tol / 43 WRONG, exact 145 / 3 / 0; the 3 tol are with the
  parallel rows off and belong to B10. The 873 stored results of the catalogue do not
  change in either position. The catalogue run is 98 models and 1,041 results on the
  review tip (`results/numeric/m1c/review/judge/catalogue_exact.tsv`).
- **B13, the form with a fixed column in both rows** (found by the attacker; model
  `B13_fixed_column_default_decimal`: T: 2 x0 + 2 x1 + 0.999 x2 + 0.999 x3 + 2 x4 = 4e7;
  E: 3 x0 + 3 x1 + 3 x4 = 6e7; x4 fixed at 0.1): the implementer's exact position read
  the right-hand side of the equation less its fixed terms as one double (3.0e-9 off) and
  reported "infeasible" at the default options for a model with the optimum 0, in 240 of
  240 row and column orders; the rounded factor is right on it. On 4,000 such models
  (`review/tools/scan_fixcore.py`) the default options report infeasible on 1,672 with
  `43a45e3db`, 2,075 with factor, 0 with the review tip. Repaired in the review: the
  right-hand side is read as a pair.
- **B13, the form with a merged equation** (model `B13_merged_equation_fixed_term`,
  optimum -2): the attacker's first repair (the pair for every equation) was wrong on 9 of
  3,000,000 free-singleton models, three at the default options (seed 8101200036792:
  "infeasible" for the optimum -6). Dual fixing fixes singleton columns of an inequality,
  the merge with a parallel equation writes the image of the side plus the fixed terms
  into one double (6.1e-9 off), and the pair keeps that rounding where the one double
  rounds it away. The rule on the review tip: **the pair is read only where `row_version`
  of the equation is 0** (a row as the model gave it), the one double elsewhere. Open on
  it: `absorb_fixed_terms` and the rebuild write a side without raising `row_version`
  (the merge check read this in the code and built no model); an equation that another
  rule only scaled or shifted gets the one double. Both are tasks of the integration of
  the step, which also gives the rule its switch.
- **The reader is one defect with many sources** (attacker). Row tightening rounds a side
  with 1e-6 in a row scaled by up to 1000, so any residue above 1e-9 in a row with
  coefficients such as 0.999 becomes "infeasible" or a lost unit. Sources seen at the
  default options: the factor (repaired by the step), the right-hand side as one double
  (repaired in the review), the alias (B10), the value of a fixed column (N1), a fixed
  term in a large side (N3), the target's fixed term (N4), the data's own rounding (N5).
  Milestone M4 owns the reader.

New classes of the step, each with a model file and a test (pending tests name the
milestone):

| Id | Model | What happens | Status |
|---|---|---|---|
| N1 | `N1_fixed_value_then_tightening`: -35 x0 = 62999986; -30 x0 + 0.999 x1 + 0.999 x2 = 53999988, x0 free, x1, x2 integer in [-1, 1] | A singleton equation fixes its column at a rounded quotient (`rules_rows.cpp` 93, 96); the term leaves the other row with that rounding; row tightening reads it. "Infeasible" at the default options for a feasible model, in both positions and in the base. | M4; pending test numeric_fixed_value_then_row_tightening |
| N2 | `N2_pivot_offset`: 3 x + 6 y + 6 w = 99999999 with the objective x + 2 y + 2 w - 33333333 | The pivot of a free singleton column moves the cost into the row with q = cost / a as one double (`rules_singleton_cols.cpp` 265, 300): reduced optimum -1.85e-9 where 0 is exact, at the default options, also in the base. An inexact offset, no infeasibility. | M2 (decided under A14: the same residue as the alias offset, and M2 builds the pair for it); pending test numeric_offset_of_a_free_singleton_column_is_the_exact_one |
| N3 | `N3_fixed_term_then_subtraction` (with a rebuild after every phase) and `N3_default_seed_8101200088282` (gprs_fuzz --free-singletons, profile binary; 9 columns, 4 rows; at the default options) | A rebuild moves the term of a fixed column into a side while the side is large (17640660: 5.4e-9 off); the exact shift takes the large part away and leaves -0.5009999946 for -0.501; row tightening rounds the scaled side by a unit. Optimum 0 for -3 with exact; factor returns -2.9999999998972666 because its own residue has the other sign. **The one class where the new default is worse than today's.** | M4; two pending tests |
| N4 | `N4_fixed_term_of_the_target`: T: 28 x0 + 28 x1 + 1.251 x2 + 1.251 x3 + 28 x4 = 4501700; E: 82 x0 + 82 x1 + 82 x4 = 13183550; x4 fixed at 1000000.1 | After the exact shift the target holds the side 28 * 1000000.1 next to its entry 28 x4; the product is no double and its rounding (1.4e-9) is the side when the term leaves. Wrong at the default options in both positions and in the base; no shift repairs it. Of 4,000 models with large fixed values (`scan_fixlarge.py`): 426 infeasible on the review tip, 1,329 with `43a45e3db`, 1,813 with factor; of the 426, 167 this rounding, 247 through the doubleton equations, 12 through a rebuild. | M4; pending test |
| N5 | `N5_rounded_target_side`: E: 3 x0 + 3 x1 = 30000002; T: 2 x0 + 2 x1 + 0.999 x2 + 0.999 x3 = 20000001.333333332 (the nearest double of 2/3 of the side of E) | The model holds within 1.24e-9 by its own data; the exact shift keeps -1.24e-9, which is what the row has; row tightening reads it in the row scaled by 1000: "infeasible". On this model WRONG at the default options **only in the new position** (the merge check: 8 of 10 option sets); factor is right by the sign of its own rounding and wrong on the neighbour 30000001. Of 6,000 such models (`scan_rounded.py`): 2,180 infeasible with exact, 2,526 with factor; 887 only with exact, 1,233 only with factor. | M4; pending test numeric_rounded_target_side_then_row_tightening |

- **B10 at the default options** (new model `B10_default_alias_then_tightening`: 7 x0 +
  3 x1 = 70000001; 14 x0 + 6 x1 + 0.999 x2 + 0.999 x3 = 140000002): the alias offset
  times 14 stays in the side, then row tightening: "infeasible" for a feasible model, also
  in the base. M2; pending test numeric_B10_alias_side_then_row_tightening.
- **The new generator flag `--free-singletons`** of gprs_fuzz draws the B13 structure
  (singleton columns whose coefficients are not scaled with the row, non-dyadic ratios,
  sides up to 1e8); seeds without the flag do not change. On 3,000,000 models (review
  seeds from 8101200000000; reproduced by the merge check): 72,692 oracle failures with
  factor, 8,989 with exact; 63,814 fail only with factor, **111 only with exact** (32 at
  the option variants 0 to 2); at the default engine options 21,019 and 1,703. The exact
  judge calls none of the exact-only seeds WRONG (attacker: 312 tol, 9 exact of 321
  judged; the optimum is off by 1 to 3 where the lost point lies on a side). Of the 8,989
  that remain, 6,174 pass with the doubleton equations off (B10, M2). The flag draws no
  column with equal bounds in both rows of a pair and no target side that is a rounded
  multiple, so it sees neither the fixed-column form nor N5.
- **Not traced**: (1) gprs_fuzz --free-singletons profile default, seed 6200800082702:
  optimum -24 for -26 at the default options in both positions and in the base; exact
  with propagation off or with the parallel rows off. (2) Seeds 6200800009771 (no single
  family switch removes it; judged sample of its class 14 WRONG, 46 tol) and
  6200800012720 (passes with row tightening off). (3) The structure check fails in its
  part postsolve on 77 to 265 results per 3,000,000 free-singleton models, about equal in
  both positions, all on models the oracle cannot decide (seed 6200800031798: the judge
  calls the result exact, it still fails with the parallel rows off and passes with the
  doubleton equations or the singleton columns off): engine or check is open. (4) One
  structure failure in part kept_rows with --free-singletons --columns and one in part
  objective with --skew-kept (merge check, own seeds; the same in the base). (5)
  `--probing-wide`: 48 oracle failures and 27 structure failures on 3,000,000 models,
  identical in the base and in both positions (older than the step).

## Updates from the check of the merge of M1 and M3 and of the band hold (2026-11-29)

Branch `review-numeric-m1m3-hold` (`642c95c71`); reports
`../stage1c_reports/numeric/m1m3_hold.json`; tables and models under
`gpu_presolve/results/numeric/m1m3_hold_review/` on that branch. Figures are the
verifier's own measurements on its own seeds (read by me).

- **A5 at the default options with `column_crossing` = `row_judges` (M1's default)**:
  gprs_fuzz `--skew --columns` profile dense, seeds 5500800142434 (5/3 for 4/3) and
  5500800029457 (9 for 26/3); `--skew-singletons` seed 5500500189686 in the profiles
  huge_equations and huge_parallel (one model, 14 for 10). The base reports "infeasible"
  for these models, which is wrong too; the hold tip returns reduced_to_empty with the
  higher optimum, so a failure that every solver sees becomes one that none sees. With the
  doubleton equations off the result is exact; neither position of the band, nor
  `singleton_rounding`, nor `rest_error` changes it. The doubleton rule alone leaves a
  residue row whose exact side is 0 (2.9e-11 x0 - 2 x2 + 3 x3 = 1.1e-16 in the first
  model); with bound propagation on top one crossing is taken and the integer column is
  fixed one unit off. Models `A5_skew_dense_5500800142434.txt` and
  `A5_skew_huge_equations_5500500189686.txt`; four pending tests for M2 in
  `tests/test_numeric_crossing_residue.cpp`. Accepted and listed (repair design, decision
  (d) of the check).
- **A5 with the band at rounding, fresh seeds**: 3 lost optima in 3,000,015
  `--skew --columns` models that the base and the hold tip get right (seed 5500800058686
  in the profiles default and equations, one model, 7/3 for -2/3; dense 5500800112592,
  -11 for -37/3), and 86 seeds that fail only with the pin. Stored, not traced, no tests.
- **Wrong by the exact judgement on the verifier's seeds** (2,065 failing seeds of seven
  flag sets, 33,000,165 models in eleven sets): 155 in the base, 9 on the hold tip, none
  wrong on the hold tip and right in the base. Of the 9, 8 are lost optima and 1 a wrong
  "infeasible"; 4 of the 8 are a wrong "infeasible" in the base. The merge's figures
  "wrong by the exact judgement" include such moves of kind.
- **The verdict class on planted models**: 3 of 1,200,000 results (seeds 9101 to 9104)
  are right in the base and wrong on the hold tip, none at the default options, all with
  bound propagation off, all "infeasible" for a model that is infeasible in exact terms
  and has a point when relaxed by 1e-6. Two traced: seed 9104 model 1956 (after dual
  fixing the singleton row 10000 x2 <= 9999999.9991 gives x2 <= 999 with the slack
  1e-6 / 10000, where the base rounds to 1000 in column units) and seed 9102 model 23182
  (row tightening scales a row by 1000 and rounds its side to 20004; the singleton row
  -1000000 x1 >= 1 then gives x1 <= -1, where the base gives x1 <= 0).
- **`judge.py` reads a lost optimum as "tol"** when the engine's point lies within the
  tolerance, also for the default-option models above; the catalogue run, the planted
  campaign and `unit_tests.py` do not see the class. Only gprs_fuzz with the exact judge
  does.

## What is known about cost

- The limit of 64 units on skewed pairs (A6), the guard of B6 and the strict slack of simple
  probing change no instance of the 240 benchmark dumps and the 17 local dumps.
- On the 240 and the 17 local dumps no row taken by simple probing has a gap (25,771 and 5,216
  rows), and the guards of the singleton-column rules refuse nothing.
- The parallel-row repair costs 9 merges on rocII-5-11 (3 rows, 15 nonzeros).
- No dump file has a finite bound of 1e15 or more; two have one of 1e12 or more (mas74, mas76).
