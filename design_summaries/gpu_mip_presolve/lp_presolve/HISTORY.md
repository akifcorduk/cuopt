# GPU LP presolve: history log

This log belongs to the LP presolve that replaces PSLP in cuOpt's LP solve path. The work
started on 2026-12-14 in a fork of the presolve-core session, on its own slot and branch, so
it has its own log. The log of the presolve core and of the MIP presolve is `../HISTORY.md`.

## Entry 1 — 2026-12-14 — A GPU LP presolve in the LP solve path, measured against PSLP on 19 LPfeas models

### User message (verbatim)

> based on the work we did on mip presolve. i want to create a complete LP presolve as quickly
> as possible that performs better than pslp on mittleman LPfeas problems on cuopt in terms of
> solve times.
> https://github.com/dance858/PSLP
> try to work on a separate slot than the other agent not to interfere GPUs. so basically
> replace pslp with a gpu presolve (you don't have to do 1:1 copy, get inspired by recent
> papers and highs). make sure it is high performance and overheads are mostly eliminated. i
> am afk, so just do it. i will come back in 3 hours to check on it and i can answer your
> questions then.

### Where the work is

- Branch `gpu-lp-presolve` on the fork, four commits on top of the presolve core
  `38a13bd134f35d6336a64129ba9690e4e526fa90`:
  `ec69df4c063d27a8566453f72976809e79c52c4e` (LP path, dual fixing, slack columns),
  `03c6cd839820a9999d730ddb0f59b281403d7a93` (fold, parallel rows, forcing rows, free
  singleton columns), `e4de528b8a3c9c30d21c208791ecacff12c0b0a8` (implied free penalty
  columns, second parallel-rows pass, bounded forcing duals),
  `be7324741697ee5b473b71613c08957dbbb27ac8` (empty reduced problem, forcing chains without
  duals, fixes of the end-to-end check).
- Worktree `cuopt-wt/lp-presolve`, slot b, node viking-prod-217 (one NVIDIA H200, 28 CPU
  threads). Release build tree `/tmp/lpp/build` on the node's local disk; the benchmark
  scripts and logs are in `/tmp/lpp` and are lost with the reservation.
- The presolve-core session (slot a, branch `gpu-presolve-core`) was not touched.

### What was built

1. LP solve path (`cpp/src/pdlp/solve.cu`): presolver kind `CUOPT_PRESOLVE_GPU` (3),
   `--presolve 3` in `cuopt_cli`. The default presolver is still PSLP. The problem goes in on
   the device and the reduced problem comes out on the device (`presolve_lp`), the solution is
   undone by `undo_lp`. The second LP path in `solve.cu` (from the MPS model) is not wired.
2. Stages of `presolve_lp`, in this order:
   - LP folding (`lp_fold.cuh`): colour refinement on the device. A round hashes every entry
     with the class of its column, sums the hashes per row as a difference of prefix sums, and
     numbers the rows by (old class, sum); the same for columns. The result is checked: sides,
     bounds and costs exactly against the first member of each class, the matrix part with a
     second, independent 64-bit hash. Taken when rows plus columns shrink by 1%.
   - Parallel rows (`lp_rows.cuh`): rows grouped by a hash of their columns and of their
     entries divided by the first entry, compared entry by entry with the group's first row;
     the kept row takes the tightest sides. Run before the rules and again on what the rules
     leave.
   - The presolve core's rules, with these additions made here: columns fixed by the
     objective (dual fixing), slack columns (no cost, or in an equation, or with a cost in an
     inequality when the bound in the way is infinite or implied by the row), forcing rows.
3. Postsolve on the host: primal values, row duals and reduced costs. Fold: a column takes the
   value of its class, duals and reduced costs are shared evenly. Parallel rows: the dual of a
   kept row goes to the row the active side came from, divided by the ratio. Forcing rows:
   the smallest dual of the right sign that leaves no column of the row with a reduced cost
   pointing away from its bound, up to a limit (see the findings).
4. Tests: 22 unit tests on small models with hand-computed primal and dual values (each on
   the device and on the host, compared byte by byte); the sweep test got an end-to-end check
   of the LP path (`PRESOLVE_CORE_LP_PATH=1`): presolve, solve of the reduced LP, undo, and
   the undone solution measured on the original problem.

### How it was measured

- Instance set: the 19 of Mittelmann's 49 LPfeas models that are on the dev scratch (12 from
  `datasets/linear_programming`, 7 MIPLIB ones solved as `--relaxation`). The other 30 need a
  download. Machine: slot b, viking-prod-217, one NVIDIA H200, release build.
- Mode: the one of `benchmarks/linear_programming/utils/benchmark_lp_mittelmann.sh`, i.e.
  `CUDA_MODULE_LOADING=EAGER` and the default method (PDLP, barrier and dual simplex race),
  tolerance 1e-4; `cuopt_cli --relaxation --presolve 2|3 --method 0 --time-limit 60`. A second
  view with PDLP alone (`--method 1`).
- Time: the solver's own "Time" line, which contains the presolve and the postsolve. One
  process per model, PSLP arm first, then the GPU arm, nothing else on the node.

### Results (build `e4de528b8`; the last commit changes no reduction)

Solve time in seconds, default method, two runs (r7 / r9):

| Model | PSLP | GPU presolve | Solved by (PSLP / GPU) |
|---|---|---|---|
| a2864 | 1.071 / 1.069 | 0.063 / 0.089 | dual simplex / dual simplex |
| datt256_lp | 0.317 / 0.334 | 0.254 / 0.254 | PDLP / PDLP |
| ex10 | 0.300 / 0.252 | 0.214 / 0.216 | PDLP / PDLP |
| graph40-40 | 0.122 / 0.120 | 0.075 / 0.046 | dual simplex / dual simplex |
| neos3 | 0.341 / 0.344 | 0.236 / 0.235 | PDLP / PDLP |
| ns1687037 | 2.314 / 2.267 | 1.786 / 1.732 | barrier / barrier |
| nug08-3rd | 0.073 / 0.074 | 0.076 / 0.059 | PDLP / PDLP |
| qap15 | 0.138 / 0.141 | 0.124 / 0.120 | PDLP / PDLP |
| savsched1 | 0.390 / 0.358 | 0.181 / 0.209 | PDLP / PDLP |
| scpm1 | 1.779 / 1.743 | 1.255 / 1.246 | PDLP / PDLP |
| square41 | 2.400 / 2.409 | 1.676 / 1.682 | barrier / barrier |
| woodlands09 | 0.335 / 0.331 | 0.197 / 0.139 | PDLP / PDLP |
| irish-electricity | 1.646 / 1.637 | 3.631 / 3.574 | barrier / barrier |
| neos-5052403-cygnet | 0.818 / 0.832 | 0.548 / 0.551 | PDLP / PDLP |
| physiciansched3-3 | 1.042 / 1.046 | 1.040 / 1.054 | PDLP / PDLP |
| rail02 | 2.598 / 2.549 | 3.439 / 3.491 | PDLP / PDLP |
| s100 | 2.187 / 2.211 | 2.327 / 2.315 | PDLP / PDLP |
| s250r10 | 1.058 / 1.047 | 1.343 / 1.373 | PDLP / PDLP |
| supportcase10 | 0.876 / 0.865 | 0.696 / 0.663 | PDLP / PDLP |
| Sum | 19.80 / 19.63 | 19.16 / 19.05 | |
| Geometric mean | 0.663 / 0.654 | 0.488 / 0.471 | |

- The GPU presolve is faster on 13 models, within 5% on 2 (nug08-3rd, physiciansched3-3) and
  slower on 4 (irish-electricity, rail02, s250r10, s100). Geometric mean 1.36x and 1.39x
  faster; the sum is 3% lower.
- A third run with the last commit `be7324741` (r10): geometric mean 0.650 s against 0.489 s
  (1.33x), sum 19.94 s against 19.36 s, faster on 13 of 19. physiciansched3-3 took 1.327 s
  in this run (1.04 s and 1.05 s in the other two; PSLP 1.07 s): the PDLP run on it varies.
- PDLP alone (one run, r8): faster on 14 of 19, geometric mean 0.635 s against 0.515 s
  (1.23x). On irish-electricity PDLP does not converge on the GPU presolve's problem within
  60 s (PSLP's problem: 2.03 s), so the sum is 24.99 s against 79.30 s.
- Presolve time alone (r7): PSLP 4.86 s in total, GPU 1.27 s; the GPU presolve is slower only
  on s250r10 (0.19 s against 0.24 s). Largest: a2864 1.06 s against 0.06 s, square41 0.86 s
  against 0.15 s, scpm1 0.58 s against 0.03 s.
- Reduced sizes (rows x columns x nonzeros, PSLP then GPU): a2864 123x27x809 and 122x27x806;
  neos3, qap15, square41, woodlands09 and cygnet identical; ns1687037 37748x31749 and
  36000x30875; supportcase10 109587x8962 and 105209x8955; physiciansched3-3 75288x20023 and
  83106x23742; irish-electricity 55317x30366 and 56820x28023; ex10 15487x3822 and 15781x3977;
  graph40-40 976x299 and 1056x315.

How the result changed while the rules were added (same 19 models, default method, GPU arm
against the same PSLP arm): with dual fixing and slack columns only, PSLP's problems were
about four times smaller on the symmetric models; with the fold the GPU presolve was faster
on 9 of 19; with forcing rows and the first parallel-rows pass on 11 (geometric mean 1.33x);
with implied free penalty columns and the second pass on 13 (1.36x to 1.39x).

### Checks

- Unit tests: 22 pass (device and host executor byte-equal).
- Presolve core sweep on the 240 MIPLIB relaxations with forcing rows (before the last
  commit's column case): host equals device on 240, LP objective equal on 224 (7 where the
  solver's own points differ, 8 not solved in 5 s, 1 skipped), restored primal point fine on
  235 and restored duals as good as the reduced problem's on 235 (5 skipped). 27.2% of the
  nonzeros removed (24.4% without forcing rows, 21.9% at the start of the day).
- End-to-end check of the LP path on the 19 LPfeas models (build `e4de528b8`): the undone
  primal solution has the reduced solution's objective and row miss on all 19; a bound is
  missed by at most 1.8e-5, never by more than the row miss. The restored duals miss
  `d = c - A'y` and the duality gap by the same amount as the reduced solution's on 18 models.
  On irish-electricity they do not: the duals reach 2.7e18 and the identity miss is 453
  against 7e-7. With the last commit (the solution is undone again without forcing duals when
  a chain passes the limit) the identity miss is 2e-6 against 1.6e-6, the duals reach 8e9 and
  the gap is 4.8e11 against 255: bounded, still not a usable dual solution.
- Dual simplex on irish-electricity gives 2.54625456e+06 with PSLP and with the GPU presolve,
  so both reduced problems are right. PDLP at 1e-4 reported 2.4544e6 (3.6% off) as optimal on
  an earlier GPU reduction and 2.5430e6 on PSLP's.
- End-to-end check on the 240 MIPLIB relaxations (3 s per LP): 232 ran, 8 threw
  ("c cannot be null"): on those the presolve removes every row and column and the reduced
  problem was built from empty arrays. Fixed in the last commit; `cuopt_cli` then reports
  "Presolve completely solved the problem" with PSLP's objective on 7 of them and solves the
  eighth (enlight_hard, reduced to 100 x 200) to PSLP's objective. Of the 232: 213 pass, 4
  were not solved in the time limit, 15 failed the check. 14 of the 15 miss a bound by no
  more than the reduced solution misses a row (a column that the postsolve computes from its
  row); the check now allows that. The fifteenth, CMS750_4 (identity miss 2 against 1e-4),
  was the check itself: it picked the solver's dual sign by the smaller miss, which is a coin
  toss when the reduced duals are near zero. With the sign taken only when it clearly fits
  better CMS750_4 passes. The fold applied on 119 of the 232 models, parallel rows on 44;
  53.2% of the nonzeros removed; `presolve_lp` took 6.1 s for the 232 models (set-up 1.75,
  fold 1.27, parallel rows 0.09, rules 2.90).
- The same two end-to-end checks again with the last commit `be7324741`: on the 240 MIPLIB
  relaxations 228 pass, 4 are not solved in 3 s, 8 are solved completely by the presolve
  (nothing left to solve and undo; the objectives are PSLP's, see above), none fails and none
  throws; 53.4% of the nonzeros removed, `presolve_lp` 6.38 s for the 240 models. On the 19
  LPfeas models 18 pass; irish-electricity fails on the duals only (gap 4.6e11 against 422,
  identity miss 3.1e-6 against 2.2e-6, 203 forcing rows without a dual).

### Findings

- PSLP's large reductions on LPfeas are its LP folding (on by default in cuOpt), not its
  classic rules: a2864 goes from 20 million nonzeros to 809. The fold on the device takes 2
  to 40 ms and 3 to 19 rounds on these models and reaches PSLP's sizes.
- The official script measures with eager module loading and the concurrent method. With
  lazy loading every first kernel launch adds to the presolve (15 ms of "load" that is 0.1 ms
  when warm).
- The costs of the GPU presolve that remain are the problem set-ups between the stages (5 to
  40 ms: one `problem_t` per stage that changes the problem) and the per-row and per-column
  loops of the core on long rows (s100, s250r10, square41: 0.09 to 0.18 s in the rules).
- A wrong guess, measured: switching off slack columns with a cost in equations made
  irish-electricity worse (barrier 3.7 s to 12 s), not better.
- Forcing rows that fix each other's columns form chains in the dual postsolve; each link
  multiplies the dual by a ratio of two matrix entries (up to 2e4 on irish-electricity). A
  limit on the step relative to the solver's dual scale does not repair this: with the limit
  at 100 the duals still reach 2e14, at 1 the unit test's legitimate step is refused. Leaving
  out all forcing duals once a chain passes the limit keeps the numbers bounded, at the price
  of reduced costs that point away from the bound on the fixed columns. The duals of this
  model are large also without forcing rows (up to 2.8e10 in one run).
- A presolve that solves the problem completely has to hand on an empty problem; the setters
  of `optimization_problem_t` reject empty arrays.
- PSLP's problem is easier for the solvers on irish-electricity (barrier 55 iterations
  against 106, PDLP converges) with a similar size. PSLP tightens bounds by propagation
  (`finite_bound_tightening`); the GPU presolve does not tighten bounds. Not tested whether
  this is the reason.

### Decisions (mine)

- A new presolver kind next to PSLP instead of replacing the default, so both arms run from
  one binary. Switching the default is the owner's call.
- Fold and parallel rows are stages around the core (device only), not core rules: quick to
  build and they do not touch the core's host/device equality. They cost one extra
  `problem_t` set-up each when they change the problem.
- Forcing rows stay on although their duals fail on irish-electricity: they are what brings
  physiciansched3-3 from 2.16 s to 1.04 s. The switch is `options_t::forcing_rows`.
- The fold is checked with two independent 64-bit hashes instead of an exact comparison of
  every row (one more pass instead of a sort of all nonzeros).

### Lessons

- Measure in the mode the benchmark uses before optimising: the concurrent method changes
  which solver wins and how fast PDLP iterates next to a running barrier.
- A PDLP objective is not a reference. Two reductions were suspected wrong because of a 3.6%
  objective difference that dual simplex showed to be PDLP's.
- Check the duals end to end on the target models early. The core's sweep passed on 235 of
  240 relaxations and the one LPfeas model with forcing chains was among those PDLP did not
  solve in the sweep's time limit.
- Run the end-to-end check on a wide set before the timing runs: the empty reduced problem
  (8 of 240 models) threw in the solve path and none of the 19 LPfeas models showed it.

### Open

- The duals of forcing-row chains (irish-electricity). Until fixed, the restored duals of a
  model with such chains are not usable.
- PDLP on irish-electricity with the GPU presolve; rail02 (75400 against 61200 PDLP
  iterations on the same size); PDLP iterations that are 25% slower on s250r10 for the same
  count and size.
- Bound tightening by propagation, the rule PSLP has and this presolve lacks.
- 30 of the 49 LPfeas models are not on disk; nothing is known about them.
- The second LP path in `solve.cu` is not wired; the default presolver is still PSLP.
- Long rows and columns in the core (the presolve-core session's step 5).

### State

`gpu-lp-presolve` = `be7324741697ee5b473b71613c08957dbbb27ac8` on the fork; it builds and
its 22 unit tests pass. Nothing of mine runs on slot b after the last timing run. Tokens:
this session, by me, no subagent.
