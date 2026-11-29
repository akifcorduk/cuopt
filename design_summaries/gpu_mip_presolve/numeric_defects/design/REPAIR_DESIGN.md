# Repair of the numerical defects of the Stage 1 engine: "rows take, columns do not"

Synthesis of the design round of 2026-11-28/29 (workflow `wf_bec50fd1-609`: inventory, reproduction, three designs, three critics, one synthesis; read-only on the project). Machine-readable parts beside this file: `final.json`, `designs.json`, `critiques.json`, `inventory.json`, `repro.json`; scripts, models and prototype patches of the round under `material/`. The engine the round read is `897d43eb0`; the branch tip differs from it in the skew limit of the parallel rows, the oracle allowances and the repaired structure check.

## Decisions of 2026-11-29 (decided under amendment A14 of DESIGN.md; the owner has not seen them)

1. The repair is built to this design.
2. Order: S0, then M1 and M3, then M2, now, on the host engine and before milestone M1 of the GPU plan. These four add no state. M4 (the row account: two values and one byte per row that are history) is not built now: it enters the GPU plan as an amendment and is built with the plan's state milestone. M6 goes with M4, M7 at the end.
3. M5 (who says "infeasible", kept contradictions) is not built and not decided: today's verdict in row units stays. It changes what the presolve reports to the solver; it is the owner's decision (decisions 1 and 2 of the synthesis below).
4. A2 across two batches: the exact reading of the doubles is accepted (decision 3 of the synthesis).
5. `propagation_rounding` stays at `column`, today's position (decision 4).
6. Every new switch keeps today's position in the code through its milestone gate, because the gate G1 is an identity run in that position. Whether an old position that is not valid is retired is decided before the device port, not now. This replaces the synthesis's decision 6 for the time being.
7. The oracle allowance `offset_rounding` is removed in S0, when the result returns the offset as a pair. The allowance `slack_in_objective` is removed in M1 if the seeds of class C1 pass without it.
8. D2 (the undo of an integer forcing column at a residue side) waits for M6, as the synthesis proposes.

Reversal of 1 and 2: every milestone is a set of switches whose other position is today's engine.

## Summary of the synthesis

ONE DESIGN: "rows take, columns do not". The frame is the exact design's reading of columns and coefficients, with the tolerance left in the rounds as today but taken only by row rules out of one account per row (the ledger's row account without its column accounts and without its closing policy), and with the stateless repairs of the units design merged first. Per row two values and one byte; per column nothing for the repair itself.

WHY THIS FRAME. The validity critique ranks the exact reading first. I reran its models: S1, S1c, S1r, S1r2, UB1, BCH6, XL1, LD1, LD2 are wrong in ledger or units and right in the exact prototype. The exact design's cost and its failures come from its other half (strict takes on rows, final pass, verdict rule as built), not from its column rules: measured by me, the exact prototype with only crossings cut, band of rounding and double-double maps (GPRS_EXACT=200) gives the engine's hash on 240 of 240 benchmark dumps and 17 of 17 local dumps, 0 oracle failures and 0 changed second presolves in 3,000,000 random models. With the verdict rule (1279) it has 39 oracle failures in the same 3,000,000 (confirms the cost critique's fatal defect).

WHAT I CHECKED MYSELF (Mac, at most 2 jobs; work files /private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_design/synthesis, README.txt there). (1) The validity critique's model batches, the chain model of the GPU critique and the ledger's zone model: all reproduce. (2) The stateless parts alone on the 83 catalogue models (873 results, exact judge): engine 174 wrong (20 at defaults); units switches 1+4+512: 127 (13); exact mask 201: 85 (11). (3) 10,000 planted models of the validity critique's generator: points off by more than 1e-6: engine 161, units 1+4+512: 6, exact mask 201: 2. (4) One repair that no design had: the transfer of bounds through an alias verified by the undo formula, built in a scratch copy of 897d43eb0. It closes S1, S1c, S1r, S1r2 and S4 (S4 was wrong in all three prototypes), changes 1 hash and no size on the 257 dumps, and adds no failure in 2 x 3,000,000 random models. Two first forms of its integer slack failed 6 of 3,000,000 models each.

WHAT IS NOT DONE. The combined design is not built: every figure is of a part. No node, no device, no timing by me, no --skew campaign, no HiGHS run. The verdict class (a model within the tolerance called infeasible after exact steps) is not closed by an account; the design stops asserting and hands the contradiction on, which is the owner's first decision.

## The design

```
ROWS TAKE, COLUMNS DO NOT. One repair of the numerical defects of the gprs Stage 1 engine (synthesis, 2026-11-29)

Symbols: feas = tol.feasibility = 1e-6; u = 2^-53. Paths are relative to gpu_presolve/, line numbers are those of the git archive of 897d43eb0. M = measured by me in this step. R = read from the named step. "The 240" are the local benchmark dumps, "the 17" the local dumps, both on the Mac.

1. THE RULE (one page)

R1 Three amounts are told apart. Rounding: what one double operation lost. Noise: what the stored sides and entries of a row differ by, either way, from what the row stands for; it is booked. Tolerance: a decision that leaves a row of the model violated at points the reduced model admits; it is taken.

R2 Rows take. A tolerance is taken only on a row, by a rule that owns the row, in the units of that row, out of what the row has left. Every row carries row_left (starts at feas) and row_err (starts at 0), both in the row's current units. A reduction that leaves the row violated by g > 0 at admitted points needs g + e + row_err <= row_left, e being the error bound of the activity it read. A reduction with g <= 0 takes nothing and always passes. No rule takes a tolerance in another way. tol.feasibility is read only by the account functions and the start step; a test over the source enforces it.

R3 Columns do not. Nothing is taken in the units of a column. (a) An integer bound from a row is rounded with a slack in the units of that row. (b) A candidate that crosses the opposite bound by more than that bound's own rounding (4u of the larger) is never closed and never a verdict in column units: the column goes to the opposite bound, which is a weaker valid bound, the source row stays, and the row rules decide it in the row's units. (c) A bound moved through an alias is verified with the formula the undo uses; an integer root is rounded with the rounding of its candidate only; a map whose transferred box crosses is not applied, and no map below it is. (d) The band of the implied-bound test is the bound's own rounding, 8u|bound|.

R4 Noise is read. Every rounded write of a side or a coefficient adds its size to row_err. Every test on a row uses its activity error plus row_err. Every bound derived from a row moves outward by row_err / |a|. A write that would lift row_err above noise_share (0.1) of row_left is not made.

R5 Coefficients. A coefficient written by a substitution is one sum over all terms of the step, with maps in double-double, rounded once. It is zero when the sum is exactly zero. It is rounding of what entered it when |sum| <= u times the summed sizes of its terms: then it is dropped and |sum| times the reach of its column is booked as noise; if that cannot be booked the entry stays, the row is marked dirty, and no rule reads a dirty row. Any larger sum is a real coefficient and stays, whatever its size. tol.cancellation retires.

R6 Verdict. "Infeasible" is said only by a test that can know it for the model: the start step, and a row that no reduction changed over bounds as given. Any other contradiction stays in the reduced model as the row that shows it, also when the row is empty, and the result counts it. (Policy; today's row-unit verdict is the other position.)

R7 Report. The result carries row_left and row_err of the reduced rows (they are also an input of a second call), the kept contradictions, the low part of the objective offset, and the largest factors by which a reduced point's deviation is multiplied in the undo.

2. WHY IT HOLDS

2.1 A bound of a column is never relaxed beyond its own rounding, and 4u|b| times any coefficient is rounding of that row's term. So a row that left the model is violated at a postsolved point by its own takes and noise only, which the account keeps at or below feas. No account for bounds is needed.
2.2 A row that stays after a take is read exactly afterwards. A substitution or a pivot through it holds exactly in the undo. A merge and a subtraction hand the account on (4.9, 4.10). scale_row scales both values.
2.3 The list of takers is the inventory's TAKES table, not the list of models (section 6), and R2's source test keeps a new rule from taking outside the account.

3. DATA

3.1 State (include/gprs/state.hpp, state_t): row_left, row_err (one double per row), row_flags (one byte per row: dirty), col_flags (one byte per column: lower_given, upper_given, cleared at the first tightening; only for R6). They replace parallel_rows_t::work_t::carried (src/rules_parallel_rows.cpp:480-493, 829). They enter state_hash (src/hash.cpp:140-177) in the new position only. 17 bytes per row, 1 per column.
3.2 Alias batch: alias_map_t gets scale_lo and offset_lo for the batch only. The alias record and src/postsolve.cpp:464 do not change: the undo keeps the rounded map, and F6 verifies against exactly that formula.
3.3 result_t: row_left, row_err of the reduced rows; contradictions (count, worst gap, row); objective_offset_low; bound_gain_max, alias_scale_max, growth_max; limited. options_t: the switches, and row_left / row_err as optional input.
3.4 No record changes. Optional (D2): the saved row of a forcing column stores row_err.

4. ARITHMETIC (value functions, one order)

F1 avail(r) = row_left[r] - row_err[r].
F2 take(r, g, e): g <= 0 passes. Else g + e <= avail(r); a row that stays gets row_left -= g + e.
F3 Integer slack of a singleton row (the row leaves): max(4u|b|, min(feas, (avail(r) - e) / |a|)). The row leaves with the bound only when 4u|a b| <= noise_share * row_left; else it stays. Charged: |a| times what the written bound is looser than the candidate.
F4 Propagation (the row stays): candidate outward by candidate_slack plus row_err / |a|; guard activity error + row_err <= activity_error_share * feas * |a|; integer slack by the switch propagation_rounding.
F5 Crossing: c = unrounded candidate minus opposite bound. c <= 4u max(|.|): fixed as today. Else, in the caller: |a| c beyond the row's tolerance is the row's matter (R6); within it the column goes to the opposite bound and the row is listed for the row rules. The caller deletes its source only after the bound function reported "written".
F6 Transfer of a child bound b to the root: r = (b - offset) / scale from the double-double map, rounded to nearest. Verify with the undo's arithmetic: fl(scale * r + offset) keeps b. If not, r moves inward by 4u max(|b|, |offset|) / |scale|, doubled up to three times; if the move exceeds inward_cap (0.01 feas in child units) the map is refused. Integer root: k = ceil or floor of r with the slack 4u max(|b|, |offset|) / |scale| + 4u|r| (per bound, the operands of that candidate), then the image of k must keep b within 4u|b|, else k moves one step inward.
F7 Transfer pass per root, maps in ascending key, before any row is deleted: the running box of the root is cut by each verified box; a map whose box misses the running box by more than 4u is refused with every map below it in the tree.
F8 Coefficient cell (row, root): terms = the old entry and a_k * scale_k for the children of the root in the row, ascending column index; v = their double-double sum, T = the sum of their sizes. v = 0: deleted. |v| <= zero_units * u * T (zero_units 1): dropped if row_err + |v| * reach stays within noise_share * row_left, else kept and dirty. Costs follow the same rule; what a dropped cost can move the objective by is summed into the result.
F9 Side shift of a row in a step: side' = side - sum a_k * offset_k in the same fold, one rounding per side; row_err += the computed rounding (the two_sum residual) plus the tail. A map is refused when its prefix in any row of its column, every earlier map counted whether applied or not, would lift row_err above noise_share * row_left (the rule of AM-6). Before the account exists (milestone M2) the flat form is used: offset_fits of src/rules_simple_probing.cpp:113-159 for both columns of an edge.
F10 Band: implied_tolerance = 2 * bound_rounding(bound) (src/implied.hpp:37-40); the candidate is moved outward by candidate_slack before the comparison, as today (src/rules_singleton_cols.cpp:220, 227).
F11 Row tightening, in the scaled row: drift (noise) and the first side rounding (take) share avail(r) times the factor. scale_row with factor f: row_left *= |f|, row_err = row_err * |f| + rounding of the scaled sides.
F12 Rest of a row without the own term: when the column's own term is the largest of the activity and the error bound exceeds the rounding of the candidate, the rest is summed by itself (one masked lane fold).

5. WHAT EACH FAMILY CHANGES

(a) Row rules, src/rules_rows.cpp. empty_row (53-70): deleted by F2; a constant beyond the sides that cannot be taken leaves the row; no verdict from an account that ran out. visit_row (173-214): errors plus row_err; redundancy (197-204) by F2; the verdict at 193 goes through R6. singleton_row (72-135): F3; the closure of 106-112 for any |a|, as a take in row units; delete_row (119) moves behind the bound writes; line 115 is no verdict. forcing_row (141-171) and src/forcing.hpp:75-83: an activity beyond the side is a take; both tests use error + row_err.
(b) Bound propagation, src/rules_propagation.cpp propagate_entry (84-152), src/implied.hpp:82-114: F4, F5, F12. make_explicit (225-278) through the same bound function.
(c) Row tightening, src/rules_tightening.cpp: integral_factor (111-146) returns its drift; round_side (156-166) takes the shared slack of F11 in place of feas at 161; strengthen_row (260-312) takes nothing and books the rounding of its new side and coefficient.
(d) Doubleton equations and aliases. src/rules_doubleton.cpp run (64-122): an edge is collected only if the equation's side lies inside its activity range within rounding (else it is a row for the row rules) and F9's size test passes. src/alias_forest.cpp read_edge (41-70), freeze (184-208): maps in double-double; integer edges read row avail (src/integral.hpp:42-64, 81-88). src/alias_apply.hpp: transfer_bounds (83-121) by F6; apply_aliases (192-234) runs F7 first and deletes rows of accepted maps only (today 201-204 deletes first); substitute (136-180) by F8 and F9 in place of the test at 160 and 173; a child of a fixed root is fixed at its image only when the image keeps its bounds within 4u, else its map is refused and its row is a singleton row (today 222-226 moves it into its bounds).
(e) Parallel rows, src/rules_parallel_rows.cpp: merge (521-608), subtract (668-780) and run read and write row_left and row_err where they used carried (1107-1108, 1120-1122, 1159-1163). 4.9 Merge of removed p into kept q: row_left[q] = min(row_left[q], row_left[p] - used). 4.10 Subtraction: the equation takes over, the target keeps only the rounding share, the drift goes into row_err of the target, as today. Drift and image rounding are noise, so every later reader moves outward by them. parallel_skew_units of the tip stays.
(f) Dual fixing, src/rules_dual_fixing.cpp:38-58: no change. A dirty row is not read, and F12 keeps bounds outward by rounding only.
(g) Simple probing, src/rules_simple_probing.cpp probe (173-252): the larger gap of the two conditional rows is a take (after 221-224); collect (296-366) skips dirty rows. The guard of fe29e2b87 is not needed.
(h) Singleton columns, src/rules_singleton_cols.cpp: implied_free (212-232) with F10; the integer pivot (356-364) reads avail; the new sides of the zero-cost rule (465-494) book their rounding.
Start step, src/presolve.cpp:137-170: a closed crossing of sides is a take on that row. Bounds of the model keep their own tolerance in their own units.
Extraction, src/state_storage.cpp:100-119, 480-482, src/presolve.cpp:520-529: a fixed term whose rounding the row cannot book stays as a fixed column of the reduced model; the empty-row rule runs whatever the switches are; rows with a kept contradiction are returned; the offset is returned as two doubles (397, 513).
Driver: a refusal by an account that would pass with a fresh account sets limited (the precise form: compare with the outcome at row_left = feas, row_err = 0).
Undo: unchanged.

6. THE TAKERS, FROM THE INVENTORY

T1 start-step sides: F2. T2 start-step bounds: own units, unchanged. T3 tighten_lower / tighten_upper: no tolerance left in it. T4 empty row, T6 redundant row, T8 forcing row, T18 probing gaps: F2. T5 infeasible row: R6. T7 singleton row: F3. T9, T10 propagation: F4, F5. T11 integral scaling: F11. T12 strengthening: noise only. T13 integer alias edge, T20 integer pivot: avail of the row. T14 alias transfer: F6, F7. T15, T16, T17 parallel rows: state arrays, drift as noise. T19 band: F10. T21 readable side: replaced by F9 in every writer, the doubleton rule and the row rules included. T22, T24: unchanged. T23 undo: unchanged. Drops D1 to D3: F8. D4, D5: row_err. D6: F11. D7: T13. D8: F3.

7. BATCH FORM AND THE GPU PLAN

Per new cell: who writes, how units of one step combine, what FIND reads.
- row_err: written by the fold of the row in a substitution step (the same ordered fold as the side shift, K2), or by the one unit that owns the row (tightening, merge, scale). FIND reads the value of the step start. It is one more sum for the table of AM-13.
- row_left: written only by the unit that owns the row in the step (a row rule visits a row once; a merge claims both rows). No atomic.
- row_flags, col_flags: stores of a constant (AM-16 form).
- F3, F4, F10: per candidate from values of the step start; this is the source-dependent slack AM-2 asks for.
- F5 replaces the exception of AM-1 (the verdict in column units for propagation) and the tolerance of AM-3: one crossing rule for every source.
- F6, F7: the ordered fold over the maps of one root that the plan has; the refusal mark goes down the tree level by level. AM-4 changes: the maps below a refused map are not applied (M: the chain model a - 1e4 r = 0, r - c = 0, 1e4 c - d = 0 fails the structure check in every prototype; R: 119 of 27,000,000 random results in the units step). The refused rows are found again in the next round, where the edge test of (d) separates them without any stored mark.
- F8: one sum and one test per cell; no map is refused for one cell (keep and mark dirty), so the substitution stays one pass.
What gets harder: the two arrays are history; they go into the step hash, into the dumps of M0, and across a re-entry (AM-37); every later rule that writes a side or takes a tolerance has to call the same two functions.

8. TESTS, JUDGE, CAMPAIGN (common gates of every milestone)

G1 Switches in today's position: reduced-model hash equal on 240 of 240 and 17 of 17; all unit tests pass in both builds.
G2 New position: on the 240 no status changes, fixed points 234 of 240, every hash that differs is listed with the counter that explains it, the sum of reduced nonzeros is at most today's plus 100, and the geometric mean of HiGHS ladder reference over engine nonzeros stays at or above 1.0020 (today 1.00207 over 237 instances, R: cost critique). On the 17: sizes equal to today's, fixed points 17 of 17.
G3 The planted-class campaign under the exact judge (the generator of the validity critique, moved into tools/, with the knobs below), at least 1,000,000 models at default options and with every family off in turn: no point off by more than feas from a family the milestone touches; no model that today's engine gets right turns wrong; every guard counter of the milestone fired at least 100 times; every wrong engine of the milestone is caught by a named unit test and by the campaign.
G4 gprs_fuzz of the tip, 3,000,000 models per flag set (none, --columns, --singletons, --probing --switches, --skew, --skew-singletons, --skew-kept): no new oracle failure, 0 structure failures, 0 second presolves that change a fixed point with the accounts passed back in, findings per family at least 99% of today's unless a counter explains the rest, reported per profile.
G5 Time on the node, three alternating passes, per size class: at most 1.02 of the build before the milestone, propagation at most 1.03; all milestones together at most 1.05 of today's engine. A row with empty accounts takes today's path after one test per row visit.
Knobs: (k1) singleton and propagation rows with |a| from 1e-7 to 1e7 and sides at an integer plus d, d or |a| d from 0.1 to 3 feas; (k2) a singleton or redundant row with |a| up to 1e6, then an alias (scale 1e-3 to 1e7, offset up to 1e8) to an integer or continuous root, or a chain of free singleton columns; (k3) coefficients that cancel through doubleton equations and a third row to k rounding units, k from 0 to 4096, in one and in two stages, in one and in two batches, and decimals; (k4) several takers on one row; (k5) sides, offsets and fixed terms from 1e8 to 1e12; (k6) the --skew options of the tip; (k7) gaps spread over several rows, bounds from rows with small coefficients, contradictions inside alias trees; (k8) bounds of 1e19 to 1e22 with costs.
Judge: the exact rational judge of the reproduction step with two additions: it reads reduced rows within the reported row_err, and it reports a kept contradiction as its own outcome, not as "exact".

9. WHAT I DID AND DID NOT DO

Done (M): reran the validity critique's models, the chain model and the zone model; ran the catalogue judge, 10,000 planted models, the 240 and the 17 and 3,000,000 random models on switch sets of the existing prototypes that hold only the stateless parts; built F6 in a scratch copy and ran it on the same sets. Not done: the combined design is not built; nothing on a node or a device; no timing; no --skew campaign; no HiGHS run; the unit tests were not run on the scratch copy; the claims of the critiques on time, on the ledger's random-model losses and on the units design's fixed-point flags are read, not rerun.
```

## Per defect

| Id | Closed | How | Test |
|---|---|---|---|
| A1 | yes | F8 with double-double maps: the first stage leaves -2^-17 exactly, the second gives 0. Measured by me on the exact prototype with only the stateless bits (GPRS_EXACT=201): optimum -3 in all 10 option sets (engine: wrong in 9). Milestone M2. | numeric_A1_two_stage_b: reduced optimum -3 at defaults and with each family off; fails today with 0. |
| A2 | partly | In one batch the sum -6.55e-17 is within u times the summed terms and is dropped (F8): -3, the value as written; the judge calls that 'within tolerance' because the doubles read exactly give 0. With the two substitutions in two batches the engine gives the exact reading of the doubles (0). Which sentence of the contract wins there is the owner's decision. | numeric_A2_decimal_c_one_batch: -3; numeric_A2_two_batches documents the value the owner chooses. |
| A3 | yes | Second path (parallel rows off): the coefficient 68 * 2^-53 is real and is kept (F8); measured on the exact prototype. First path (defaults): the drift of the subtraction is noise in row_err of the target, and the singleton row moves the bound of t outward by row_err / /a/ before it rounds; the ledger step measured -10200 with that outward move (read). Milestones M2 and M4. | numeric_A3_a_sub68: -10200 at defaults and with parallel_rows off; fails today with -10199. |
| A4 | yes | Double-double maps and the booked side rounding: measured by me at GPRS_EXACT=201, exact in all option sets (engine: 4 for -1 with the parallel rows off). The guard of F4 (activity error + row_err <= 0.1 feas /a/) refuses the candidate over 7.3e-12 as a second line (units step, read). M2, M4. | numeric_A4_reg1_parallel_off: -1; fails today with 4. |
| A5 | partly | Seeds 20000361780 and 9000001738: exact with the double-double fold (measured, mask 201). Seed 20000017657: closed by the crossing in row units (F5); measured by me with the units switch 4 alone. Seed 20000211590 with parallel rows off: by the outward move (read, ledger). Not run by anyone: the --skew campaign with 328 wrong of 43.2 million; it is the gate of M2. | numeric_A5_seed_20000361780 (4/3), _9000001738 at its seed options (-8), _20000017657 (11): none may report infeasible; then the --skew campaign. |
| A6 | yes | The source of the chain goes with F12 (rest without the own term): measured by me with the units switch 512 alone, lost_head -8 becomes -10. The merge of rows that are parallel only within tol.zero books its drift in row_err, and the forcing test reads it (M4). Open inside it: the stateless alias part alone makes lost_head_b wrong (-8, measured at mask 201), so M2 is gated on lost_head_b staying right behind M1. | numeric_A6_lost_head and _lost_head_b: -10; lost_head fails today with -8. |
| A7 | partly | a_sub60 as A3 (read: ledger -10200). a_side60 by design: the side taken in the merge carries 2.6e-9 in row_err and the reader of t moves outward by row_err / /a/ = 2.7e-6. No prototype shows it: the ledger prototype stays at -402653183, the units prototype refuses the merge, the exact prototype refuses the pair. If the outward move does not reach it, the fallback is to leave the pair. | numeric_A7_a_side60: -402653184; numeric_A7_a_sub60: -10200; both fail today by one unit. |
| B1 | partly | No wrong point in either order: the edge whose transferred box crosses is no alias (F7), the row stays and is judged in its units. Large row first: the forcing take of 5e-7 ends the model. Large row second: the kept row is 5e-3 beyond its side; today's row-unit verdict says infeasible (measured at mask 201) until the verdict rule R6 (M5) hands the row on. The result depends on the row order. | numeric_B1_alias_both_orders: no postsolved point off by more than 1e-6 in either order; second order fails today with 0.005. |
| B2 | yes | F3: the slack of a singleton row is min(feas, avail / /a/). Measured by me with the units switches 1+4+512 and at mask 201: 3 on both models with 1e4 (engine 2 with a row 0.004 off). M1. | numeric_B2_int_singleton_1e4: optimum 3; fails today with 2. |
| B3 | yes | Already repaired (ff6af6000). Unchanged; its carried data moves into the state arrays. | The existing tests of the parallel-row repair, run with row_account on. |
| B4 | yes | F10: the band is the bound's own rounding. Measured at mask 201: no bound violation (engine 1.5e-4). M3. | numeric_B4_band_chain: no bound off by more than 1e-6; fails today with 1.5e-4. |
| B5 | yes | dbl_3461_two: exact with the double-double fold (measured, mask 201). dbl_35265: the size test of F9 refuses a shift into sides of 5e10 to 9e10; the ledger step measured both right with that gate and wrong without it (read). M2. | numeric_B5_dbl_3461_two: -0.1 and not infeasible; numeric_B5_dbl_35265: no status infeasible; both fail today. |
| B6 | yes | One account per row: the closing of the pair leaves row_left = 2e-7, the probing gap of 9.5e-7 is refused (F2). Ledger and units steps measured 8e-7 for 1.75e-6 (read; verdicts rerun by the validity critique). M4. | numeric_B6_stack_c: no point off by more than 1e-6; fails today with 1.75e-6. |
| B7 | yes | As B6: side rounding of row tightening, redundancy, the zero-cost path and probing read the same row_left. M4. | numeric_B7_stack_a: no point off by more than 1e-6, also with simple_probing off; fails today with 1.75e-6. |
| B8 | yes | F3 gives x1 >= 1 from 8 x1 >= 2.4e-6. Measured by me (units 1+4+512, mask 201): -7 exact. M1. | numeric_B8_both_800068: -7; fails today with -11.9999996. |
| B9 | partly | edge_5475757: the shifts book their rounding in row_err, so the stored crossing 9.9999999985e-7 can no longer be taken; the empty row stays and is counted (by design, not measured in this form). Tiny model of seed 830892 with three and four families: the integer root is rounded with rounding only (F6); the units step measured the map refused (read). At defaults its status 'infeasible' stays until M5. | numeric_B9_edge_5475757: status reduced with the empty row kept; numeric_B9_tiny_830892: no point off by more than 1e-6 with three families; both fail today. |
| B10 | yes | The side -1.78e-9 is within the booked row_err; the empty-row rule runs at extraction whatever the switches are and deletes the row; the judge reads reduced rows within the reported row_err. M4 and M6. Not built by anyone. | numeric_B10_seed_163040003575 at its seed options: reduced model optimal with 4; fails today (reduced model infeasible). |
| C1 | partly | F12 removes the source: the units step has 12 of 13 seeds exact with the unrepaired oracle (read); my run of the catalogue with the switch alone agrees on the listed seeds. Seed 1000427998608 at its own options stays 2.2e-9 off, not traced. | The 13 seeds with the oracle of 897d43eb0 (no allowance); 12 pass after M1. |
| C2 | yes | The result returns the low part of the state's compensated offset (src/state_storage.cpp:397, 513). All three designs propose it, none built it. It needs no other part and goes first (S0). | The 17 seeds and the two models of models/huge_knob with the oracle of 897d43eb0 reading the pair; all fail today. |
| D1 | yes | Closed as a defect of the check (f45394ad4). No engine change in this design. | The existing tests of the repaired check. |
| D2 | no | The saved row of an integer forcing column would store its row_err and the undo's band would include it. It changes postsolved points and stacks, no reduced model. Left to the owner (M6, optional). | A record with a residue side of -2^-54: the undo gives the largest value the row allows. |
| S1 (validity critique: bound of a deleted row, then an integer root) | yes | F6. Measured by me in the scratch copy: S1, S1c, S1r, S1r2 wrong at GPRS_SYN=0 (row off by 0.004, 0.004, 0.002, 1.4e-6), exact at GPRS_SYN=3. | numeric_S1_gain_then_int_root: optimum 3; fails today with 2. |
| S4 (validity critique: transfer rounding next to an offset) | yes | F6, the image of the root's bound under the undo formula keeps the child's bound. Measured by me: row off by 1.39e-3 in the engine and in all three prototypes, 0 in the scratch copy. | numeric_S4_transfer_rounding and a scan of 200 offsets: no row off by more than 1e-6. |
| UB1, XL1 (L1), BCH6, band_bound (band next to a gain or in a chain) | yes | F10. My rerun: engine and units wrong on UB1 (bound 0.006) and XL1 (row 0.0015), engine, ledger and units wrong on BCH6 (1.14e-6); the exact prototype is right on all, and its band alone changes no hash on the 257. | One unit test per model; each fails today. |
| X2 (L3) and X3 (L4) | yes | X2: side rounding and drift share avail (F11); ledger and units steps measured 51 for 50 (rerun by me: exact). X3: F5; my rerun: engine infeasible, the others 5e-7 off. | numeric_X2_tightening_shared: 51; numeric_X3_propagation_crossing: not infeasible; both fail today. |
| LD1, LD2 (a real coefficient of a few rounding units dropped) | yes | F8 keeps every sum above u times its terms. My rerun: engine 1.55e-6 and 1.09e-6 off, ledger 3.11e-6 and 2.18e-6, exact prototype exact with the model fully reduced, units leaves the model unchanged. | numeric_LD1, numeric_LD2: exact optimum and no row off by more than 1e-6; fail today. |
| chain model (GPU critique: a tolerance inside an alias tree) | yes | F7 refuses the subtree and the edge test keeps the crossing edge out of the next forest; the forcing take on the kept row then ends the model with one row 5e-7 off. By design; the units step measured the subtree rule on 36,000,000 random results (read). | numeric_subtree_chain in 11 option sets: structure check silent; fails today in 2 sets. |
| kept_off_A_40, kept_off_A_958 (fixed term out of a side of 5.8e11) | no | Wrong in every prototype in every option set (rerun by me). The extraction guard of M6 keeps the fixed column in the reduced model. Design only. | Both models: no row off by more than 1e-6; fail today with 1.77e-5 and 9.36e-5. |
| VD1, VS1, side_off_5923523 (a model within the tolerance called infeasible) | partly | With R6 the engine no longer says infeasible; it returns the row and its gap. The solver then decides on a row that is beyond 1e-6. A proof for changed rows needs an account of what a tolerant reading can still move each bound by, which this design does not have. | No status infeasible on these models; the reduced model holds the contradicting row and the result counts it. |

## Milestones

### S0 Base, judge, offset pair

Rebase on the branch tip (20f600536 when I read it; 897d43eb0 is an ancestor; the engine differs in rules_parallel_rows.cpp +35, presolve.hpp, rules.hpp). The exact judge of the reproduction step and the planted-class generator move into tests/ and tools/ with the knobs k1 to k8 and one counter per guard. Every catalogue model and the new models (S1, S1c, S1r, S4, UB1, BCH6, L1, X2, X3, LD1, LD2, the chain, VS1, VD1, T4, the zone model) become unit tests with their exact expected value. The switches go into options_t, tools/option_flags.hpp and draw_switches, never into the environment. result_t gets objective_offset_low (closes C2), contradictions and limited.

**Gate.** Every new test fails on today's engine for the reason the catalogue names. The C2 seeds pass the oracle of 897d43eb0 with the offset pair. G1. The planted-class campaign reproduces today's rates (measured by me on 10,000 models: 161 points off, 766 hard verdicts).

### M1 Columns exact, no state

singleton_rounding = row (F3 without the account: min(feas, feas / |a|)); column_crossing = row_judges (F5; delete_row behind the bound writes; no verdict in column units for any source); rest_error = rest_only (F12). propagation_rounding stays at column. Closes B2, B8, X3, three A5 seeds, A6 lost_head, probe2, 12 of 13 C1 seeds.

**Gate.** G1 to G5. Expected from parts: no hash change on the 257 (read: units step, all switches, sizes equal); catalogue at defaults 20 wrong to 13 and over all option sets 174 to 127 (measured by me, units switches 1+4+512); planted models 161 points off to 6 per 10,000 and no more hard verdicts than today (669 against 766, measured). Wrong engines: slack in column units; closure in column units; source deleted before the bound is written; rest error with the own term.

### M2 The alias batch

Edge test at collection; maps in double-double; the transfer pass F6 and F7 before any row is deleted, with the subtree rule; substitution in the fold form F8 and F9 with the flat size test and the dirty byte; the child of a fixed root is not moved into its bounds. AM-4 of the plan is amended. Closes A1, A2 in one batch, A3 second path, A4, the other A5 seeds, B1 as a wrong point, B5, S1, S4, the chain, LD1, LD2, two_stage_a.

**Gate.** G1 to G5. The --skew campaign of the tip in both positions: none of the 328 wrong results of 43.2 million with the doubleton equations as first step. lost_head_b stays right (it turns wrong with the stateless alias part alone, measured at mask 201). Expected from parts: transfer verification 1 hash (rocI-4-11, equal sizes) and none on the 17; fold and band 0 hashes (both measured by me). Doubleton findings per profile; profiles with sides above 1e8 may lose them (read: -13.8% over all profiles for the flat gate in the ledger prototype). Wrong engines: integer-root slack 0; one slack from both child bounds (each failed 6 of 3,000,000 random models here); maps below a refused map applied; zero test against the last two terms; a map without its low part.

### M3 The band

implied_band = rounding (F10). Closes B4, band_bound, L1, UB1, BCH6.

**Gate.** G1 to G5. Expected: 0 hashes on the 257 and singleton-column findings not below today's on random models (measured by me inside mask 200: 117,702 against 117,675). Guard counter band_refused fired by knob k2. Wrong engine: the band with the tolerance share.

### M4 The row account

row_left, row_err and row_flags in the state and in the hash, returned and accepted as input; carried of the parallel rows removed; every taker of section 6 through take(); every writer books noise; readers move outward by row_err / |a|; F9 replaces the flat size test; the precise limited flag; the source test of R2. Closes B6, B7, X2, T4, B9 edge, A3 first path, A7, and B10 with M6.

**Gate.** G1 to G5. On the 257: 0 refusals by the account (read: ledger and units steps), fixed points 234 of 240 and 17 of 17 (the units prototype lost 50 and 6 with coarse flags), value-only hash changes listed (13 | 1 in the ledger step, 3 | 0 in the units step). Knob k4 fires take_refused. a_side60 gives -402653184 or the pair is left. Sweep: every noise charge times 100 changes no size on the 257 (read for the ledger prototype: true at 100, not at 1e4). Wrong engines: a taker that does not pay (four of them); a zero take that is refused; scale_row without the rescaling; noise not booked in a shift; outward move with the wrong sign; a verdict from an account that ran out.

### M5 Verdict and kept contradictions (policy, owner)

verdict = proven (R6 with col_flags and row_version); start_crossing up to 2 feas at the midpoint; the cuOpt adapter is told about kept contradictions. Closes the status part of B1, B5 dbl_35265, B9 tiny, side_off_5923523, VD1, VS1.

**Gate.** G1 to G5. On the planted models: 0 statuses 'infeasible' for a model that has a point with every row within feas; the count of reduced models handed on with a contradiction is reported next to today's (measured today: 15 per 10,000). No model that is infeasible in exact terms comes back without the contradicting row (the exact prototype lost them: 39 oracle failures in 3,000,000 random models, measured). The status instances of the testbed are run.

### M6 Extraction and undo

Fixed columns stay when their term cannot leave a side; the empty-row rule at extraction whatever the switches are; reduced_sides stays at stored; optional: the saved row of a forcing column stores row_err (D2). Closes kept_off_A_40, kept_off_A_958, B10.

**Gate.** G1 to G5. On the 257 no fixed term stays (read: counter 0 in the ledger step). Knob k5 fires the guard.

### M7 Node campaign and the end of the switches

The two node campaigns of 5.4 billion models repeated with the tip's oracle, the knobs k1 to k8 and every switch in both positions; the 240, the 31 and the status instances on the node with times; the end test over solution quality for the switches that change a reduced model on a real instance.

**Gate.** 0 wrong results under the exact judge on the sampled small models; no new oracle or structure failure; time within G5 on the node; each switch either decided by the end test or retired by the owner's rule for switches the end test cannot see.

## Switches

| Option | Default | Other | What |
|---|---|---|---|
| singleton_rounding | row | column (today) | Slack of the integer bound of a singleton row: min(feas, avail / /a/) with the row leaving only when it can pay, or feas in column units. M1. |
| propagation_rounding | column (today) | row | Slack of an integer candidate of propagation while the row stays: feas, or min(feas, feas / /a/). Row gives a stronger model on rocII-5-11 (-125 nonzeros, measured at mask 201) at a margin of 4.2e-16 (read). Owner's decision. |
| column_crossing | row_judges | column_tolerance (today) | A candidate that crosses the opposite bound: the column goes to that bound and the source row decides in its units, or closing and verdict in column units (src/rules_bounds.cpp:22-26, 40-44). M1. |
| rest_error | rest_only | with_own_term (today) | Error bound of an activity less one term: summed over the rest when the own term is the largest, or counting the own term. M1. |
| alias_transfer | verified | plain (today) | Edge test, transfer pass before deletion, verification by the undo formula, integer root with rounding only, subtree refusal; or src/alias_apply.hpp:83-121 and 201-226 as they are. With inward_cap (0.01 feas). M2. |
| alias_arithmetic | fold | plain (today) | Double-double maps, one sum per cell, zero by rounding with zero_units (1), dirty rows; or plain maps with tol.cancellation against the last two terms (src/alias_apply.hpp:160, 173). M2. |
| alias_size_test | on | off (today for the doubleton rule) | A shift whose rounding the row cannot hold refuses the map: flat (sizes up to feas / tol.side_error) in M2, by the account (F9) from M4. |
| implied_band | rounding | tolerance_share (today) | Band of the implied-bound test: 8u/bound/, or 2 (4u/bound/ + 0.1 feas) (src/implied.hpp:37-40). M3. |
| row_account | on | off (today) | row_left and row_err in the state for every family, or the carried data private to the parallel rows. With take_share (1.0; 0 gives the 'take nothing' engine for comparisons) and noise_share (0.1). M4. |
| tightening_share | shared | separate (today) | Side rounding and drift of row tightening share one slack, or feas and 0.1 feas side by side. M4. |
| verdict | owner decides; recommended proven | row_units (today) | Infeasible only from the start step and from an unchanged row over bounds as given, other contradictions kept and counted; or the row-unit verdict on any row. With verdict_reading = relaxed / hard for the margin of the unchanged row. M5. |
| start_crossing | midpoint | tolerance (today) | Crossed sides of a model row between feas and 2 feas are closed at the midpoint as a take, or are infeasible above feas. M5. |
| extraction_guard | on | off (today) | A fixed term that a side cannot hold stays as a fixed column; the empty-row rule runs at extraction whatever the switches are. M6. |
| offset_low | returned | dropped (today) | The low part of the compensated objective offset in the result. S0. |
| reduced_sides | stored | widened | Reduced rows as stored with row_err reported, or sides moved outward by row_err (read: 3,339 equations of the 240 become ranges in the ledger prototype). |
| saved_row_band | plain (today) | with_err | The undo of an integer forcing column reads the saved side as stored, or within the row_err stored with it (D2). Owner's decision. |
| parallel_skew_units (exists at the tip) | 64 | off | Limit on skewed parallel pairs. It stays; with row_account on, the drift below the limit is booked and read. |
| parallel_tolerance_share, parallel_side_share, parallel_drift_share, pivot_growth_limit (exist) | today's values | today's other positions | Keep their meaning; the shares are shares of row_left. |

## Cost, as measured on parts

```
Every figure names its set and its source. No figure is of the combined design; it is not built.

REDUCTIONS, the 240 benchmark dumps | the 17 local dumps (engine at 897d43eb0: 10,430,429 rows, 9,389,683 columns, 100,393,441 nonzeros | 6,360,038 nonzeros).
- Column rules and substitution of M2 and M3 (crossings cut with cut maps, band of rounding, double-double maps with zero by rounding; exact prototype, GPRS_EXACT=200), measured by me: hash equal to the engine on 240 of 240 | 17 of 17. Two sums differ from the plain sum.
- The same plus integer bounds in row units for propagation as well (mask 201), measured by me: 1 hash, rocII-5-11 -25 rows, -11 columns, -125 nonzeros | 0. This is the position propagation_rounding = row, not the default.
- Transfer verification F6 (scratch copy of the engine), measured by me: switch off equals the engine on all 257; on: 1 hash (rocI-4-11, equal sizes) | 0; no status change; fixed points 234 of 240 | 17 of 17. Counters: 768,603 | 57,057 transfers; 143,929 | 5,342 finite bounds to a continuous root, of which the image misses the child's bound in 2 | 1 (at most 2 rounding units); 1,294,721 | 103,719 bounds to an integer root, the tolerance slack decides none.
- Integer singleton rows whose own rounding is above 0.1 feas in row units (the rows F3 would leave): 0 | 0, measured by me.
- M1 in the units prototype (all 11 switches): sizes equal on the 257, 3 hashes differ in values (read: units step, confirmed by the cost critique).
- M4 in the prototypes: the ledger's accounts refuse nothing on the 257 and the 17 momentum1 rows with gaps up to 1e-6 stay deleted (read); the units budget costs nothing once a zero take always passes (its first form cost 193,883 nonzeros; read).
- Against HiGHS: the geometric mean of ladder reference over engine nonzeros is 1.00207 over 237 instances for the engine and for every prototype (read: cost critique). None of the parts above moves a size, so none moves it.
These sets hold almost no event of the class (read: reproduction step), so equal sizes there say little about models that do.

CATALOGUE, 83 models, 873 results, exact judge, measured by me. Wrong over all option sets (at defaults): engine 174 (20); units rest error alone 167 (18); units crossing in row units alone 160 (18); units 1+4+512 (M1): 127 (13); with the transfer switch: 114 (12); exact mask 201 (M2 + M3 + strict integer rounding): 85 (11); transfer verification alone: 174 (20), it closes models outside the catalogue. Full prototypes for comparison (rerun by the validity critique): ledger 28 (2), exact 1279: 31 (3), units 48 (4).

PLANTED CLASS, 10,000 models of the validity critique's generator (seed 11), default options, exact judge, measured by me. Points off by more than 1e-6 / 'infeasible' for a model with every row within 1e-6: engine 161 / 766; exact mask 200: 145 / 1,027; exact mask 201: 2 / 1,897; units 1+4+512: 6 / 669; units all: 4 / 643; ledger: 3 / 436; ledger with closings by account: 4 / 451; exact 1279: 3 / 1,158. The verdict column is what M5 is for.

RANDOM MODELS of the 897 generator, 3,000,000 per run, measured by me. Engine: 0 oracle failures, 0 structure failures, doubleton findings 199,765. Exact mask 200: 0 oracle failures, 3 structure failures (not traced), 0 of 625,118 second presolves changed, doubleton 199,814, parallel rows 534,604 against 534,603. Exact mask 201: 0, 3, 959 changed. Exact 1279: 39, 77, 1,109 changed. Transfer verification on: 0 failures without flag and 1 with --columns (the engine's known seed 7302593), findings equal to the engine's.
Read, not rerun: the ledger's proposed defaults lose 27% of the doubleton findings and 25% of the fixed points on this generator (closing at rounding size, freeze, flat gate); the units prototype loses under 1% of the findings and 4% to 6% of the fixed-point flags. This design takes neither the freeze nor the closing at rounding size; it keeps the size test, whose share of that loss was 13.8%.

TIME. Not measured by me. Read (cost critique, the 240, minimum of three passes, one process): ledger 1.115, units 1.16, exact 1.27 strict of the engine's 7.95 s, with propagation at 1.33 to 1.44. The parts taken here put on the propagation path one load per row visit and one division where row_err is not zero; under 1% of the rows carry an account (read). The gate is 1.02 per milestone and 1.05 in all, on the node.

MEMORY. 17 bytes per row, 1 byte per column, 16 bytes per alias map inside a batch. Recomputed from the design.

TESTS TO REWRITE. Not counted for this design. Read (GPU critique): 9 of 558 unit tests fail in the units prototype, 25 in the ledger, 57 to 67 in the exact prototype; 5 to 18 of 159 wrong engines lose their text anchor.
```

## Decisions the synthesis puts to the owner

- 1. What 'infeasible' means and who says it. Facts: the contract has two sentences that disagree on a model that is infeasible in exact terms and has a point within 1e-6. Today's engine says infeasible for 766 of 10,000 planted models that have a point with every row within 1e-6 (measured); no prototype is below 436. Recommendation: verdict = proven (start step, unchanged row over bounds as given), every other contradiction returned as a kept row with its gap. It costs no reduction on a feasible model.
- 2. What cuOpt does with a kept contradiction. Facts: the reduced model then holds a row that is beyond 1e-6; a solver at 1e-6 will call it infeasible unless its bound tolerance absorbs the gap. Recommendation: pass it to the solver and log the count and the worst gap; no threshold in the adapter.
- 3. A2: does a coefficient that cancels as written but not as doubles count as zero across two batches? Facts: in one batch the design gives -3 (as written), across two batches 0 (the doubles read exactly); making both -3 needs a remembered mass per row and refuses maps on real data (LD1 to LD3 stay unreduced in the units prototype). Recommendation: accept the exact reading across batches.
- 4. propagation_rounding: column (today) or row. Facts: row gives -125 nonzeros on rocII-5-11 and nothing else on the 257 (measured); the 22 candidates are 4.2e-16 inside 1e-6 in row units and HiGHS takes none of them (read). Recommendation: stay at column; first run the crush check with the stored MIPLIB points of rocII-5-11 and supportcase33 under the row position.
- 5. The guarantee. Facts: with row_err counted inside every take the bound is 1e-6; a flat share of 0.9 costs 10 rows on momentum1 (read). Recommendation: take_share 1.0 with row_err counted.
- 6. Switches the end test cannot see. Facts: every part measured here gives equal reduced models on the 257 except propagation_rounding; an end test over solution quality compares equal models. Recommendation: such a switch is decided by the planted-class campaign under the exact judge and its old position is retired at its milestone gate.
- 7. The accounts as part of the interface. Facts: row_left and row_err cannot be derived from the reduced model; without them a second presolve or a later phase takes the tolerance again and the fixed-point check fails (959 of 625,144 in the exact prototype's row rounding, measured). Recommendation: return them and accept them as input; bind every later rule to the two account functions.
- 8. D2, the undo of an integer forcing column at a residue side. Facts: feasible, same objective, 15,773 of 100.8 million generated models, none on the 240 (catalogue). Recommendation: store row_err with the saved row and let it enter the band, in M6.
- 9. Solver-tolerance points. Facts: a reduced point 1e-6 off a bound can be 0.01 off a model row after the undo (rerun on L1); only a value per bound would limit it. Recommendation: report the largest factor, limit nothing now.
- 10. Order of work against the GPU plan. Facts: S0 to M3 add no state and can go in before the plan's M1; M4 adds two arrays and one byte per row that the plan must hash, dump and hand across phases; AM-1, AM-3 and AM-4 change. Recommendation: S0 to M3 now, M4 together with the plan's state milestone.

## Defects of the three designs that the synthesis takes care of

- Validity, ledger and units: the integer root of a transfer is rounded in column units next to a bound that stands for a row. Rerun: S1 row off by 0.004 in engine, ledger and units. Taken: F6.
- Validity, all three: the rounding of a transferred bound next to an offset times the coefficient of a deleted row (S4). Rerun: 1.39e-3 in every binary. Taken: F6, built and measured.
- Validity, ledger: noise without a cap and a drop rule that feeds on it. Rerun: LD1, LD2. Taken: F8.
- Validity, ledger: F15 is no proof; the zone gives a verdict. Rerun: VD1, VS1, the zone model. Taken: R6; an empty account never gives a verdict.
- Validity, exact: the verdict rule loses kept contradictions; the closure rests on parts that are not built; the final pass stacks (X2 is 1.04e-6 off again at mask 1535, rerun). Taken: no final pass; callers keep their source; R6 only with its gate.
- Validity, exact: the prototype says infeasible more often than the engine. Rerun: T2 and T3 infeasible; 1,158 hard verdicts against 766 on 10,000 planted models. Taken: takes stay in the rounds.
- Validity, units: bound units are written by singleton rows only and read by the band only; the band is divided and never paid. Rerun: UB1 0.006, XL1 0.0015, BCH6 1.14e-6. Taken: F10 in place of both.
- Validity, units: the integer alias edge does not read the shared budget (T4). Taken: T13 and T20 read avail of the row.
- Validity, minor: a strengthened row written one unit in the last place inward. Not rerun. Taken: the rounding of the new side is booked in row_err and the judge reads within it.
- Validity: derive the takers from the inventory, and gate every milestone on a campaign under the exact judge. Taken: section 6 and gate G3.
- Cost, exact, fatal: wrong results on random models with the verdict rule. Rerun: 39 oracle failures and 77 structure failures in 3,000,000.
- Cost, exact: false fixed-point flags. Rerun: 0 at mask 200, 959 at mask 201. Taken: the accounts are an input of a second call and a refusal by an account reports limited.
- Cost, ledger: the proposed defaults lose a quarter of the doubleton reductions on random models; the cheap position is unsafe through the zone. First read (two critiques and the designer's file agree), second rerun. Taken: no freeze, closings by account, the size test stays and is sized by what the row can pay.
- Cost, all three: time on the propagation path was under-reported. Read. Taken: one test per row visit for a clean row, and gate G5.
- Cost, units: 50 of 240 and 6 of 17 fixed-point flags lost by coarse flags. Read. Taken: the precise flag is part of M4 and its gate.
- Cost: the only real-instance change (rocII-5-11) hangs on 4.2e-16. Read. Taken: propagation_rounding stays at column until the owner decides.
- GPU, all: a tolerance taken at one level of an alias tree is multiplied by the rows below. Rerun: the chain model fails the structure check in engine, ledger and units (2 sets) and in the exact prototype (10 of 11 sets). Taken: subtree refusal and the edge test; AM-4 amended.
- GPU, all: no design was stated as batch steps. Taken: section 7 gives writer, combine rule and FIND read per new cell; the alias rules are stated once in the fold form.
- GPU, all: the base moved and the --skew campaign was run on no prototype. Checked: the tip is 20f600536. Taken: S0 and the gate of M2.
- GPU, ledger: A1 is closed by the order of substitutions and by the floor in the batch form. Read, not rerun. Taken: the fold form with double-double maps, which closes A1 without an account (measured).
- GPU, ledger: its own guards are never reached by the generator; the judge comes last; the milestones depend on each other. Read. Taken: counters with a 'fired' gate, the judge first, stateless milestones first.
- GPU, exact: the central refusal needs two folds; the final pass is a process global. Taken: neither is in the design.
- GPU, units: refusals depend on the order of the roots; family data stays outside the state; no rule for a new family. Taken: the prefix rule of AM-6 for F9, carried moves into the state, and R2 is the sentence a new rule signs.
- GPU, all: the switches are read from the environment in every prototype. Taken: options_t and draw_switches in S0.

## Open after this design

- The verdict class. A model that has a point with every row within 1e-6 can become a reduced model whose one row is beyond 1e-6, because exact steps put the gaps of several rows into one (VS1) or because a bound came from a row with a small coefficient (VD1). R6 stops the engine from saying infeasible; the solver then does. A proof for changed rows needs a value per bound for what a tolerant reading can still move it by. Not designed.
- Reduced points that are only within the solver's tolerance. Rerun: the optimum of the relaxed reduced model of L1 postsolves 0.01 off a model row. The contract speaks of feasible points only. The design reports the largest factor and limits nothing.
- A2 with the two substitutions in two batches: the engine gives the exact reading of the doubles (0), not the value as written (-3).
- B1 depends on the row order: one order ends empty with 5e-7, the other hands on a row that is 5e-3 beyond its side.
- A7 a_side60 is closed by design only; no prototype shows the outward move reaching it.
- A6: the stateless alias part alone turns lost_head_b wrong (measured at mask 201). It is expected to stay right behind the rest-error switch and the booked merge drift; that combination is not measured.
- The A5 class as a whole: the --skew campaign (328 wrong of 43.2 million) was run on no prototype and not by me.
- C1 seed 1000427998608 at its own options: 2.2e-9 off after the remedy, not traced.
- D2: the undo of an integer forcing column at a residue side stops one unit early. Feasible, same objective. Optional in M6.
- Sides above 1e8: such rows stay exact and take nothing; kept_off_A_40 and kept_off_A_958 are closed only by the extraction guard, which nobody built.
- The activity error is an estimate, not a proven bound (src/state_storage.cpp:682-696). R2 is only as strict as it. It stays until the plan's fold gives the bound.
- The exact prototype at mask 200 has 3 structure failures in 3,000,000 random models (engine 0). Not traced. The design's rule that a caller keeps its source until the bound is written is the suspected repair, not a shown one.
- Every later rule (the nine column rules, Stage 2) has to book noise and take through the account. That work is not counted.
- Time, unit tests to rewrite and wrong-engine anchors of the combined design are not measured.

## Rejected, with the reason

- Column accounts (col_owed, col_gain of the ledger; bound units and band_growth of the units design). The exact column rules need none, and every model that needed them passes on the exact prototype (rerun by me). They are history per column, and the validity critique found six uncharged paths in a few hours. The largest factor is reported as a number, not kept as state.
- Closing only at rounding size with frozen rows as the default (ledger). Read: -27% doubleton findings, -15% parallel-row findings, -25% fixed points on random models. Closings stay takes of a row rule in row units.
- The ledger's proof F15, its zone verdict and its absolute drop floor. F15 calls VD1 and VS1 infeasible (rerun); the zone calls a feasible model infeasible at the defaults (rerun: seed 24 #2600, right with GPRS_LEDGER_ZONE=1). An account that ran out never gives a verdict.
- The ledger's drop rule F3 that lets what a row is off by pay for a further drop. Rerun: LD1 is 3.11e-6 off, worse than the engine (1.55e-6). A drop is rounding of the summed terms or nothing.
- Integer cells for the accounts (ledger). Noise is summed in the ordered fold of the row, which the plan already has; the take is written by the one unit that owns the row.
- Strict takes in the rounds with one final pass (exact design). Read: stricter than HiGHS in five rules, 1.27 to 1.38 in time, a new driver phase, and the pass returns momentum1 only at the full tolerance. Measured by me: its row-unit rounding by the row's rounding changes 959 of 625,144 second presolves.
- The exact design's verdict rule as built. Measured: 39 oracle failures in 3,000,000 random models; the bound functions return 'no change' after the caller deleted its source.
- The alias record with low parts and a changed undo (exact design). 15 files read the record. The low parts stay in the batch; the transfer is verified against the undo as it is.
- Refusing a map for a rounding sum (exact design: two folds and a stop of the root). The entry is kept and the row marked dirty: one pass.
- Parallel rows within 4 rounding units (exact design). Read: -12.5% parallel-row findings on random models. The drift is booked and read instead.
- Cancellation against the mass of the row with a refused map, and unit(row) from the integer columns that are in the row today (units design). Rerun: LD1 to LD3 stay unreduced, A3 keeps 2 rows and 3 columns, and UC3 (an integer reader behind a continuous alias) loses the optimum.
- The group rule that picks one root value for all maps, and the restart loop of plan_group (units design). The result depends on the order of the roots; it is not a step.
- The flat limit de07247da on subtractions (already rejected) and the guard fe29e2b87 for probing on a kept row (the row account makes it one case of F2). The skew limit 3b535f870 stays as a limit; it is not the repair.
- Redundancy with no allowance. Read: +1,302,048 nonzeros on the 240 (ratio 1.019), +66,413 on the 17.
- A side rounded relative to the side alone. Read: lectsched-5-obj is then reported infeasible.
- A share of 0.9 on every take. Read: 10 rows of momentum1 stay. The guarantee is kept by counting row_err inside the take.
- Sides of the reduced rows widened by default. Read: 3,339 equations of the 240 become ranges.
- Two first forms of my own integer-root slack in F6 (no slack; one slack from the larger of both child bounds). Each failed 6 of 3,000,000 random models.

## What the synthesis is unsure of

- The combined design is not built. Each figure is of a part in one of four code bases (engine, three prototypes, my scratch copy). Parts can interact: the stateless alias part alone turns lost_head_b wrong.
- My measurements of the stateless parts use the prototypes' switch sets as stand-ins: exact mask 200 and 201 for M2 and M3, units switches 1+4+512 for M1. They are not the design's exact rules. Mask 201 rounds propagation in row units, which the design does not do by default; the exact prototype cuts a crossing where the design moves the column to the opposite bound.
- F6 is built only in the form 'verify and move inward'. The edge test at collection, the subtree refusal, inward_cap and the refusal of a map are not in the scratch copy. The unit tests were not run on it.
- The claim that no account for bounds is needed rests on my argument in section 2 and on the exact prototype passing the validity critique's models. A campaign with knob k2 has to show it. The band still accepts the candidate's own slack, which for rows with terms near 1e20 is not rounding of the bound.
- The 3 structure failures of the exact prototype at mask 200 are not traced. I assume the cause is a caller that deletes its source before a cut bound; if it is something else, M1 or M2 carries it.
- That the changed second presolves at mask 201 come from the slack reading the row's booked rounding is my inference from mask 200 against 201; not traced.
- The verdicts exact, tol and WRONG are those of the reproduction step's judge with its witness reading. I used it as it is.
- The planted campaign is 10,000 models of one seed at default options. Its rates compare binaries; they are not rates for real instances.
- zero_units = 1, noise_share = 0.1, inward_cap = 0.01 feas and the 4u and 8u constants are choices. None is proven. The ledger's sweep (every noise charge times 100 changes nothing on the 257) is read, for its formulas, not for mine.
- The line numbers are those of the archive of 897d43eb0 as the inventory gives them; I checked the ones in alias_apply.hpp, rules_bounds.cpp, rules_rows.cpp, forcing.hpp, implied.hpp, the merge and the custody lines of rules_parallel_rows.cpp and postsolve.cpp:464, not all of them.
- Time, the ledger's and units' random-model losses, the fixed-point flags of the units prototype, the HiGHS ladder figure and the rocII margin are read from the critiques, not rerun.
- The branch tip read 20f600536 in this step, two commits past the tip the critiques name. I ran only reading git commands.

## Additions from triage after the design round (2026-11-29, for the milestone that is named)

- **M2 (alias batch), from the triage of campaign seed 7000069906455** (`../../stage1c_reports/m2/triage_m2c1_seed.json`, files in `../models/b10_m2c1/`):
  the "Per defect" table gives M4 and M6 for B10. Measured on the exact prototype: the side
  shift with the low part of the offset (F9 with the high-precision maps) removes the cause on
  the offset path, so M2 closes most of B10 and has to carry its tests. Three points for M2:
  (1) the branch that fixes a child at the image of a fixed root (`alias_apply.hpp` 222-226)
  must use the high-precision map as well; the exact prototype left it and seed 8200038275735
  stays open there; (2) a correctly rounded coefficient of the root can still leave a residue
  (seed 8200053763836 passes at bit 128 only by sign and size): the test must hold the exact
  side, not the oracle's verdict; (3) at the default options the minimal model with a row
  factor from 7e8 on is reported infeasible today; with the exact shift the side is 0 and the
  engine ends reduced_to_empty, but from a factor of about 5.6e8 no double point meets that row
  within 1e-6 in its units and the campaign's oracle fails the postsolved point. M2's test is
  the exact side of the reduced row; the status at such factors belongs to M5 (corrected
  after the triage of seed 7000268437029).
  Test models: the seeds 7000069906455, 163040003575, 8200038275735, 9100027299655,
  8200053763836, 171201584049, and `models/b10_m2c1/triage/models/m2c1_minimal.txt` with the
  factors 1,000,003 and 1e9, in the row orders that fail.
- **M6 (extraction)**: the empty-row rule at extraction closes the seeds whose residue row has
  no entry and not B10's own seed (its rows keep an integer column); M6 does not replace M2.
- **Not placed yet**: with the row rules off and a row factor of 1e9, row tightening rounds a
  side of 1e9 + 1.79e-6 of an integer row up by a whole unit (reduced row 0 >= 1). To trace
  before M1 of the repair closes.
- **M2, from the review of the option draw**: model scale_range_2p36 (catalogue B11: the
  scale of a probing alias is the rounded range of its column) as a test of the edge test.

- **M1b, new, from the triage of the lost optimum of campaign `m2c1`** (seed 7000272996995,
  catalogue A8; `../../stage1c_reports/m2/triage_m2c1_columns_seeds.json`, files in
  `../models/a8_m2c1/`): the design does not cover one source. The error bound of an activity
  counts max_term, and max_term can be the term of a bound that has since moved (3e19 became
  1): the sum no longer holds the term, the error bound still does. Bound propagation is the
  one reader that does not sum a row again before its test, so it moves a bound outward by a
  stale error; F12 does not fire, because the column's own term is not the largest. The
  "Per defect" line for A6 ("the source of the chain goes with F12") does not hold for this
  path. Repair to build after M1 and M3 are integrated and before M2: a side whose largest
  term has left the sum is summed again before a rule takes a candidate from it (the form the
  row rules have at rules_rows.cpp:178), behind a switch whose other position is today's. A
  one-line sketch of it closes the seed model, min3, min3_a7 and the checker's second model,
  and not bound2 (the bound given in the model), which needs M2 or M4. Its cost is not
  measured; gate G5 decides. Under the GPU plan's recomputed activities a stale term cannot
  exist, so this is a repair of today's incremental form.
- **M2, from the same triage**: the high-precision map has to act in the coefficient and in
  the side shift together (each alone leaves the seed wrong). M2 retires tol.cancellation;
  without a huge bound the models of this family are right today only by that test
  (`../models/a8_m2c1/verify/models/seed_U1.txt` fails with tol.cancellation at 1e-17): M2's
  gate runs the family (`_fam.txt`, `min3.txt`, `seed_U1.txt`) with the row rules off and
  with a work budget of 0 for them. M2 does not close the class: the rounding of coefficient
  strengthening (model `min3_a7.txt`, 33 of 59 models of the 2 by 2 family) is M4's; the model
  a = 8.8, m = 8 stayed wrong on every prototype and is M4's by the design text only.
- **For every milestone**: "the row rules off" is not the only way to a state the row rules
  would have cleaned: a work budget of 0 for them, and max_rounds = 1, do the same with the
  family on. Tests of residue rows run in all three settings.

- **M1c, new, from the triage of campaign `m2c2`** (seed 7100182910335, catalogue B13;
  `../../stage1c_reports/m2/triage_m2c2_seeds.json`, files in `../models/m2c2/`): the design
  covers no rounding of the *factor* of a row subtraction. Section 4.10 books the drift of the
  two cores (exactly 0 here) and F9 the residual of the alias batch's side shift; the parallel
  rows shift the side of the target by fl(target.first / equation.first) * rhs, and where the
  exact side is 0 the row keeps the rounding of that one double times rhs (up to 1.11e-8).
  **This is a defect at the default options** (the independent check, confirmed on the tip):
  row tightening scales the kept row by up to 1000 and rounds its side with 1e-6 in the scaled
  row, so the presolve reports "infeasible" for a feasible model of 2 rows and 4 columns, or
  loses an optimum; the singleton columns use the kept row as a pivot before the row rules see
  it. So it goes first: it is built now, beside the attack on M1, from the project head, and
  is merged after M1 and M3.
  Repair: the shift from the exact quotient, product first (rhs * target.first /
  equation.first, the product read without rounding, the quotient with its remainder, carried
  as a pair into the side), behind a switch whose other position is today's rounded factor
  (working name `subtraction_shift` = `exact` | `factor`). The hand patch is
  `../models/m2c2/triage/proto/hand.diff`, candidate A (GPRS_SUB=1). Not to build: the factor
  as a pair (not exact), zero by rounding (hides a real side, leaves most default failures),
  the empty-row rule at extraction as a repair of this (M6 keeps it for the alias residues).
  Tests: the exact side of the kept row, not the oracle's verdict (the model with the row
  factors 3 and 7 leaves -4.0e-15, which the oracle passes); the seed and min_3col in the five
  settings that return the row (variant 5; row rules and tightening off; only the parallel
  rows; max_rounds 1; budgets of 0), in every row and column order; a target whose side is one
  off the consistent value (the kept side must be the exact difference rounded once, not 0);
  the four default-option models `v_default_min_decimal`, `v_default_min_dyadic`,
  `v_default_min_lost`, `v_default_obj_A2_13885` and the two continuous ones of the triage.
  The campaign generator cannot draw the default-option forms (`--singletons` scales the
  singleton coefficients with the row): M1c adds a generator flag for singleton columns whose
  coefficients are not scaled with the row, on rows with a non-dyadic ratio and sides up to
  1e8, so that the node campaigns see this class.
- **M4 (F11), from the same check**: bit 16 of the exact prototype (row tightening and the
  integer ratios by rounding only) alone turns the four default-option models right. It is the
  second half of the chain: a verdict taken with 1e-6 in the units of the *scaled* row. M1c
  removes the source; M4 still has to make row tightening read what the row has left in its own
  units, and its gate takes the four models with the switch of M1c in today's position.
- **M2, from the same check**: the doubleton map gives optimum errors of about 1.4e-9 at the
  default options on integer data with sides of 7e6 to 2.4e7 (model
  `../models/m2c2/verify/models/v_side_default_doubleton_E22_1527.txt`; not traced). M2 takes
  the model as a test and runs the checker's attack families (`../models/m2c2/verify/vattack.py`)
  at the default options; whether row tightening amplifies an alias residue in the same way is
  to be answered there.

- **Decisions at the merge of M1 and M3** (2026-11-29, 16:33 CET; decided under amendment A14
  of DESIGN.md; the owner has not seen them). Reports `../../stage1c_reports/numeric/m1_m3_workflow.json`,
  branch `numeric-m1m3` (`15ae1c320`). G1 and G2 hold for both milestones and for the merge.
  G3 misses its clause "no result that the base gets right turns wrong" (398 of 10,000,000
  planted results, 41 of 1,000,000 models at the default options: 47 of M1, 351 of M3) and
  G4 misses "no seed fails that passes in the base" for M3 alone (97 seeds in 27,000,135
  random models, all of M3; one lost optimum by the exact judgement).
  (a) **M1's three switches take the new position as the default.** Its missed clause is
  accepted: G4 holds for it on 37 flag sets of its review; of its planted results that turn
  wrong, the points are off by 1.008e-6 to 1.907e-6 on the seeds of the review of M1 (one
  of the stored knob baseline by 7.08e-3 on a row whose side is 2.6e14); in the triage
  tables of the merge they are 9 results without a knob (two by 1.2e-6, seven by 9e-4: seed
  303 model 10510 in seven option sets, the default options among them) and 143 with the
  knobs (1.03e-6 to 2.6e-5, 25 of them above 2e-6); of the 9, 8 are of the kind "hidden" and
  1 is "lost" (1.2e-6, with bound propagation off; `results/numeric/m1m3/README.txt` and
  `m1m3_hold_review/README.txt` on the project branch) (this sentence was corrected twice:
  after the check of the merge, which recounted the tables, and after register round 5,
  which found the one "lost"); these are on
  models for which the base's "infeasible" did not
  come from the row that the point misses (144 of 144 tested), and the verdicts are on
  models that are infeasible in exact terms; against that the models with a point off at the
  default options fall from 8,285 to 331 in 500,000 planted models (M1 alone; 16,595 to 569
  in 1,000,000 on the merged engine). The two catalogue results that turn WRONG are with the
  row rules off and are M6's.
  (b) **The default of `implied_band` stays at `tolerance_share`, today's position, until M2
  is merged and the band's G3 and G4 are run again.** Reason: with the band at rounding the
  engine has results that are wrong by the exact judgement and right in the base, among them
  lost optima that no solver sees (catalogue A4 and A5, the two new models), and the new
  oracle failures would sit in every campaign of the next steps. The band adds no reduction
  on the 257 real instances in either position. The new position stays reachable
  (`--implied-band rounding`, pinned value `implied_band_rounding`); the tests of M3 pin it.
  (c) **The rule from here on:** a switch's default moves when its milestone adds, against
  the base, no result that is wrong by the exact judgement in the campaign's flag sets,
  `--skew --columns` among them; results of the verdict class and results at the edge of the
  tolerance whose class has a later milestone are listed and accepted one by one.
  Reversal: the default of each switch is one line; (b) is undone by setting it to rounding.
- **M2, from the merge and the two reviews**: M2 owns these tests, each with the band pinned
  to rounding where the catalogue says so: `A4_skew_columns_7701400149608`,
  `A5_skew_huge_parallel_9200500011310`, the two option sets of
  `A5_skew_huge_equations_4300500178824`, and the planted model `m_3002_17464` (the alias
  transfer in column units at the default options, 3.003e-4 off). The three A5 tests that M1
  enabled (seeds 20000361780, its seed form, 9000001738) pass through the crossing rule and
  no longer guard the fold; the residue of the substitution is still in the engine, so M2
  writes new tests on the residue itself. M2's gate reads the oracle of gprs_fuzz and the
  exact judge for lost optima, because `judge.py` calls them "tol"; its G4 includes
  `--skew --columns`. After M2: the band's G3 and G4 again, and decision (b) above.
- **M4, from the two reviews**: (1) the band of rounding times the growth of a chain and the
  scale of an alias (catalogue B15; no band above zero closes it); (2) the 18 knob models
  with two takes on one row, 1.008e-6 to 1.907e-6 (`results/numeric/m1/planted/knobs_40000_regressed.txt`
  on the branch); (3) a row scaled by 1000 whose tolerance is not scaled (review seed 3009
  model 13688 with bound propagation off) and the kept row whose scaled side is rounded
  (catalogue B14); (4) the slack of the integer singleton row at exactly the tolerance
  (1.00024e-6): check that the account's subtraction covers the rounding of the quotient;
  (5) the pending tests numeric_A3_a_sub68, its off_parallel_rows form and numeric_A7_a_sub60
  pass with the slack feas / |a| also below a coefficient of 1, so they are one unit short
  of the row-unit reading of a small coefficient, not only of the outward move.
- **M1b, from the review of M1**: on 60 million models over all profiles only the 13th C1
  seed needs the oracle's allowance `slack_in_objective`; after M1b repeat that run and the
  huge profiles and remove the allowance.
- **For every milestone, from the two reviews**: (1) a wrong engine that takes a rule away
  on both sides does not show that both sides are tested; write one-sided wrong engines for
  every rule with a lower and an upper branch (four of eight found a gap in M1). (2) For the
  clause "no result that the base gets right turns wrong" use
  `results/numeric/m1/review/tools/regressed_triage.py`: "lost" is a regression of the
  milestone, "hidden" a defect the base covered with another verdict. (3) For the skew sets
  read the exact judgement, not the oracle count. (4) The structure check cannot tell the
  two positions of the band apart (its box test uses 1e-5 relative); whether it should judge
  the box of a defined column with the band the engine used is open. (5) The guard counters
  exist in two forms (the struct of M1 printed as line NS, the named counter of M3 printed as
  line GC); a later milestone picks one. (6) Not traced: the segmentation fault of the test
  program on the wrong engine m1_rest_max_as_min, and the abort of the wrong engines
  m_propcut and m_bound_sparse, which the base has as well.
- **Decisions at the return of step M1c** (2026-11-29, 20:22 CET; decided under amendment
  A14 of DESIGN.md; the owner has not seen them). Reports
  `../../stage1c_reports/numeric/m1c.json` (implementer, attacker, independent merge check),
  branch `review-numeric-m1c` (`418f61c5a`, on the fork). Catalogue: section "Updates from
  step M1c".
  (a) **M1c is done as an engine step at the attacker's tip, not at the implementer's**
  (`43a45e3db` reports "infeasible" at the default options on a model with a fixed column in
  both rows; repaired in the review). The exactness statement: the kept side is the exact
  side rounded once where the quotient rhs * target.first / equation.first is a double; the
  pair is within 2^-104 (1 + 2^-50) of the quotient elsewhere, within 2^-103 with a pair
  right-hand side; that the pair equals every finite binary quotient is measured (2,814,805
  cases), not proven.
  (b) **The default of `subtraction_shift` is `exact`.** By rule (c) of the merge of M1 and
  M3: on twelve flag sets of 3,000,000 models the step adds no failing seed against the
  base (G1 to G3 hold; G3 changes 1 of 10,000,000 planted results, from WRONG to exact). On
  the step's own flag set `--free-singletons` 63,814 of 3,000,000 models fail only in
  today's position and 111 only in the new one (32 at the option variants 0 to 2); none of
  the exact-only seeds is WRONG by the exact judge. Accepted and listed: those 111 (class
  N3, optimum off by 1 to 3) and the model `N5_rounded_target_side` ("infeasible" at the
  default options only in the new position; in its family of 6,000 the new position has
  2,180 such results, today's 2,526). Both have the reader of M4 as their cause. The weak
  point of this reading: the judge calls a lost optimum "tol" when the lost point lies on a
  side, so "not WRONG" does not say that no optimum is lost; the verdict policy (M5) is the
  owner's. Reversal: one default line.
  (c) **The rule "the right-hand side is a pair where `row_version` of the equation is 0"
  gets a switch at the integration** (`subtraction_rhs`: unchanged_pair | single | pair; the
  two other positions are the implementer's engine and the attacker's first repair, each
  wrong on a model at the default options, so both are pinned values only). The rule makes a
  result depend on whether the presolve has touched the equation; without it one of two
  models is wrong at the default options. The integration also builds the two models the
  reports left open (a row whose fixed terms were absorbed without a new `row_version`; an
  equation that another rule only scaled or shifted).
  (d) **N2, the pivot offset of a free singleton column, goes to M2**: it is the residue of
  the alias offset (a cost times a rounded quotient into the objective), and M2 builds the
  pair for that.
  (e) The integration runs as an implement and verify workflow on the tip of the band hold
  (`ac40d4a39`), before that tip's own verifier has ended; if the verifier adds commits they
  are merged in afterwards.
- **M4, from step M1c**: (1) pending tests with their models: N1
  (numeric_fixed_value_then_row_tightening), N3 (numeric_fixed_term_in_a_side_then_subtraction
  and its form at the default options), N4 (numeric_fixed_term_of_the_target_at_a_subtraction),
  N5 (numeric_rounded_target_side_then_row_tightening). All fail for one reason: row
  tightening reads a residue of 1e-9 to 1e-8 in a row scaled by up to 1000. (2) Gates:
  `results/numeric/m1c/review/tools/scan_rounded.py` (today 2,180 of 6,000 infeasible at the
  default options), `scan_fixlarge.py` (426 of 4,000), `scan_fixcore.py` (0 of 4,000); the
  exact-only seeds of `results/numeric/m1c/free_singletons/only_exact_fails.judged.tsv` (97)
  and of the review (111) go to 0; 2,393 of the remaining free-singleton failures pass with
  the row rules off. (3) The merge of two parallel rows with a fixed term in the kept row
  rounds the kept side (`image_of`: fixed = dd_value(kept_fixed)), and the subtraction relies
  on reading that side less the fixed terms as one double: if M4 changes how sides with
  fixed terms are written or booked, test numeric_B13_merged_equation_with_a_fixed_term and
  the `row_version` test in subtract() are looked at together. (4) Row tightening's
  scale_row(row, scale / divisor) is a rounded quotient on sides as well.
- **M2, from step M1c**: the default-option model `B10_default_alias_then_tightening` and its
  pending test; `state_t::shift_row_sides(row, dd_t)` and `shifted_side(side, dd_t)` take
  a * rhs / c as a pair the same way; N2 (decision (d)); measures: 6,174 of the 8,989
  remaining free-singleton failures pass with the doubleton equations off, 38 WRONG and 6
  tol of 52,787 attack models (`vattack.py`, seed 4711; `review/judge/attack_families.txt`),
  the 3 tol results of the B13 models with the parallel rows off. After M2 and after M4:
  gprs_fuzz --free-singletons again on the seeds from 6200800000000 and from 8101200000000.
- **M1b's brief, from step M1c** (tool items): trace the structure-check failures in part
  postsolve with `--free-singletons` (`results/numeric/m1c/tools/structure_bisect.sh`; seed
  6200800031798) before a node campaign runs that kind as a gate, until then the node
  campaign counts them against the stored count; let the generator flag draw a column with
  equal bounds in both rows of a pair and a target side that is a rounded multiple; trace the
  seeds 6200800082702, 6200800009771 and 6200800012720.
- **For every milestone, from step M1c**: (1) a wrong engine that drops the split into
  mantissas and exponents passed all 840 tests: arithmetic on pairs needs an edge test with
  coefficients near 2^998 and 2^-1010. (2) Three tests of the step pass for another reason
  than the one they name (at subnormal sizes the rounded factor gives the same sides); a
  test of a repair is shown to fail with the repair removed. (3) Counts of tests that a
  wrong engine fails depend on the test count of the commit they were made on; the table
  names its commit. (4) An attacker's own repair is attacked too: the first repair of the
  review was wrong and only its own campaign showed it.
- **Decisions at the check of the merge and of the band hold** (2026-11-29, 20:40 CET;
  decided under amendment A14 of DESIGN.md; the owner has not seen them). Reports
  `../../stage1c_reports/numeric/m1m3_hold.json` (the hold; its verifier). Verdict of the
  verifier: mergeable at `642c95c71` on `review-numeric-m1m3-hold` (the hold tip `ac40d4a39`
  plus corrections of `tools/numeric/campaign.py` and five tests; no file of src/ or
  include/). On its own seeds: G1 and G2 hold; G4 has no seed that fails on the hold tip and
  passes in the base in 33,000,165 random models of eleven flag sets (oracle failures 1,974
  in the base, 1,402 on the hold tip; wrong by the exact judgement 155 and 9); G3 has 3 of
  1,200,000 planted results right in the base and wrong on the hold tip, none at the default
  options, all verdicts on models that are infeasible in exact terms. The hold tip equals M1
  alone, and with the band pinned to rounding it equals the merged engine; with the pin the
  reason for the hold is reproduced on fresh seeds (3 lost optima in 3,000,015
  `--skew --columns` models that the base gets right).
  (d) **`column_crossing` stays at `row_judges`.** The verifier found 4 seeds in 6,000,030
  skewed random models on which the base reports a wrong "infeasible" and the hold tip
  returns a lost optimum (5/3 for 4/3, 9 for 26/3, 14 for 10; the crossing rule of M1 on a
  residue row of the alias batch whose exact side is 0; the band has no part in it). Both
  engines are wrong on them, so rule (c) does not count them; the kind changes from a
  failure every solver sees to one that none sees. Accepted and listed, with M2 as the
  milestone (four pending tests). Reasons: on the same seeds the results wrong by the exact
  judgement fall from 155 to 9 with the three switches of M1 together (the share of
  `column_crossing` alone was not measured); the six counters of M1 are 0 on all 257 real
  instances, so no real instance is touched either way; a returned point with a worse
  objective is the smaller failure in the owner's end measure (a wrong "infeasible" is a run
  without a solution); and what holding the switch would cost was not measured. Reversal:
  one default line (`--column-crossing column-tolerance`).
  (e) **Rule (c) is amended**: the table of exact judgements of a gate prints the moves of
  kind. A result that is wrong in both engines and moves from a wrong verdict to a lost
  optimum is listed with its milestone; it does not hold a default by itself.
- **M2, from the check of the merge and of the hold**: M2 owns four more pending tests
  (`tests/test_numeric_crossing_residue.cpp`; models `A5_skew_dense_5500800142434` and
  `A5_skew_huge_equations_5500500189686`, each at the default options and with
  `column_crossing` = `column_tolerance`). M2's gate reads lost optima on the tip from the
  exact judge whatever the base gives. Open design question for M2: whether the crossing in
  bound propagation under `row_judges` gives the column the integer that leaves the row
  least violated, as the singleton row does, and not the bound that was written first
  (`src/rules_propagation.cpp` 60-75 and 183-201; read from the code, not traced).
- **For every milestone, from the same check**: (1) the flags of a new switch get a line in
  the test switch_flags_of_the_repair_set_the_position_they_name (a flag parser that set
  nothing passed all 846 tests); the integration of M1c adds `--subtraction-shift` and
  `--subtraction-rhs` there. (2) A merge of two branches that each repaired the same thing
  can keep both names: `tools/numeric/campaign.py total` now prints an undecided probe under
  either stored name; the stored tables of m1m3 and m1m3_hold lack that line for planted
  seeds 321 and 324 and were not regenerated. (3) The test
  numeric_A5_skew_open_ends_4300500047988_rounding passes in every position and on every
  wrong engine: it holds a case and tests no switch; M2 drops it or gives it a model that
  needs the band. (4) `lower_end_implied` (`src/rules_singleton_cols.cpp` 199-213) can sum
  a row once more without spending budget or counting rest_sums (M1's code; with the band
  of rounding once more per refusal); for M1b, which touches the rest sums.
